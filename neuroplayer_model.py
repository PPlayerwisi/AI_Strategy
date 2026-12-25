"""Spatial actor-critic and a from-scratch PPO implementation.

The policy is deliberately independent from Stable-Baselines3. It accepts maps
with different height/width, uses an explicit global-state vector and applies
legal-action masks both when sampling and when evaluating PPO log-probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from atomic_io import replace_with_retry


MAP_CHANNELS = 32
GLOBAL_FEATURES = 41
ACTION_COUNT = 30


@dataclass
class PPOConfig:
    learning_rate: float = 3.0e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.20
    value_coef: float = 0.50
    entropy_coef: float = 0.015
    max_grad_norm: float = 0.50
    rollout_steps: int = 2048
    minibatch_size: int = 128
    update_epochs: int = 6
    target_kl: float = 0.03
    weight_decay: float = 1.0e-5


class ChannelLayerNorm2d(nn.Module):
    """Normalize feature channels per cell, independent of padded board area."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(int(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = ChannelLayerNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = ChannelLayerNorm2d(channels)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # Clear padded cells between convolutions so they cannot leak back into
        # the real board region in a later layer of a mixed-size minibatch.
        y = self.activation(self.norm1(self.conv1(x))) * valid
        y = self.norm2(self.conv2(y)) * valid
        return self.activation(x + y) * valid


class VariableMapActorCritic(nn.Module):
    """CNN + global-state encoder; board dimensions are not fixed.

    Padded maps can be batched together. Valid-area masks are reapplied after
    every convolutional stage, making a small map's representation invariant
    to the size of the largest map in the same minibatch.
    """

    def __init__(
        self,
        map_channels: int = MAP_CHANNELS,
        global_features: int = GLOBAL_FEATURES,
        action_count: int = ACTION_COUNT,
        width: int = 48,
    ):
        super().__init__()
        self.map_channels = int(map_channels)
        self.global_features = int(global_features)
        self.action_count = int(action_count)
        self.width = int(width)

        self.stem_conv = nn.Conv2d(self.map_channels, width, kernel_size=3, padding=1, bias=False)
        self.stem_norm = ChannelLayerNorm2d(width)
        self.res1 = ResidualBlock(width)
        self.down1 = nn.Conv2d(width, width * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = ChannelLayerNorm2d(width * 2)
        self.res2 = ResidualBlock(width * 2)
        self.down2 = nn.Conv2d(width * 2, width * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm2 = ChannelLayerNorm2d(width * 2)
        self.res3 = ResidualBlock(width * 2)
        spatial_dim = width * 4  # masked mean + masked max

        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_features, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        fused_dim = spatial_dim + 64
        self.trunk = nn.Sequential(
            nn.Linear(fused_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
        )
        self.actor = nn.Linear(128, self.action_count)
        self.critic = nn.Linear(128, 1)
        self._initialize_heads()

    def _initialize_heads(self):
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    @staticmethod
    def _resize_valid(valid: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return F.interpolate(valid.float(), size=features.shape[-2:], mode="nearest").clamp_(0.0, 1.0)

    def forward(
        self,
        maps: torch.Tensor,
        globals_: torch.Tensor,
        valid_pixels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem_conv(maps)
        valid = self._resize_valid(valid_pixels, x)
        x = F.silu(self.stem_norm(x)) * valid
        x = self.res1(x, valid)

        x = self.down1(x)
        valid = self._resize_valid(valid_pixels, x)
        x = F.silu(self.norm1(x)) * valid
        x = self.res2(x, valid)

        x = self.down2(x)
        valid = self._resize_valid(valid_pixels, x)
        x = F.silu(self.norm2(x)) * valid
        features = self.res3(x, valid)

        denom = valid.sum(dim=(2, 3)).clamp_min(1.0)
        pooled_mean = (features * valid).sum(dim=(2, 3)) / denom
        masked_features = features.masked_fill(valid <= 0.0, torch.finfo(features.dtype).min)
        pooled_max = masked_features.amax(dim=(2, 3))
        pooled_max = torch.where(torch.isfinite(pooled_max), pooled_max, torch.zeros_like(pooled_max))
        spatial_features = torch.cat([pooled_mean, pooled_max], dim=-1)
        global_features = self.global_encoder(globals_)
        fused = torch.cat([spatial_features, global_features], dim=-1)
        hidden = self.trunk(fused)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

    @staticmethod
    def _masked_distribution(logits: torch.Tensor, action_masks: torch.Tensor) -> Categorical:
        masks = action_masks.bool().clone()
        empty = ~masks.any(dim=-1)
        if empty.any():
            masks[empty, 24] = True  # action 24 is the game's safe/pass action
        masked_logits = logits.masked_fill(~masks, -1.0e9)
        return Categorical(logits=masked_logits)

    @staticmethod
    def collate_maps(map_arrays: Sequence[np.ndarray], device: torch.device):
        if not map_arrays:
            raise ValueError("Cannot collate an empty map batch")
        channels = int(np.asarray(map_arrays[0]).shape[0])
        max_h = max(int(np.asarray(m).shape[1]) for m in map_arrays)
        max_w = max(int(np.asarray(m).shape[2]) for m in map_arrays)
        batch = np.zeros((len(map_arrays), channels, max_h, max_w), dtype=np.float32)
        valid = np.zeros((len(map_arrays), 1, max_h, max_w), dtype=np.float32)
        for i, raw in enumerate(map_arrays):
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim != 3 or arr.shape[0] != channels:
                raise ValueError(f"Expected [C,H,W] maps with C={channels}, got {arr.shape}")
            h, w = arr.shape[1:]
            batch[i, :, :h, :w] = arr
            valid[i, :, :h, :w] = 1.0
        return (
            torch.as_tensor(batch, dtype=torch.float32, device=device),
            torch.as_tensor(valid, dtype=torch.float32, device=device),
        )

    @torch.no_grad()
    def act(
        self,
        map_obs: np.ndarray,
        global_obs: np.ndarray,
        action_mask: np.ndarray,
        device: torch.device | str | None = None,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> tuple[int, float, float, np.ndarray]:
        device = torch.device(device or next(self.parameters()).device)
        maps, valid = self.collate_maps([map_obs], device)
        globals_t = torch.as_tensor(np.asarray(global_obs, dtype=np.float32)[None, :], device=device)
        mask_t = torch.as_tensor(np.asarray(action_mask, dtype=bool)[None, :], device=device)
        logits, value = self(maps, globals_t, valid)
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        logits = logits / float(temperature)
        dist = self._masked_distribution(logits, mask_t)
        action = torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item()), logits.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def value(self, map_obs: np.ndarray, global_obs: np.ndarray, device=None) -> float:
        device = torch.device(device or next(self.parameters()).device)
        maps, valid = self.collate_maps([map_obs], device)
        globals_t = torch.as_tensor(np.asarray(global_obs, dtype=np.float32)[None, :], device=device)
        _, val = self(maps, globals_t, valid)
        return float(val.item())


@dataclass
class RolloutItem:
    map_obs: np.ndarray
    global_obs: np.ndarray
    action_mask: np.ndarray
    action: int
    log_prob: float
    value: float
    reward: float
    done: bool


class PPORolloutBuffer:
    def __init__(self):
        self.items: list[RolloutItem] = []
        self.advantages: np.ndarray | None = None
        self.returns: np.ndarray | None = None

    def add(self, item: RolloutItem):
        self.items.append(item)

    def finish(self, last_value: float, gamma: float, gae_lambda: float):
        n = len(self.items)
        self.advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for idx in reversed(range(n)):
            item = self.items[idx]
            if idx == n - 1:
                next_value = 0.0 if item.done else float(last_value)
            else:
                next_value = 0.0 if item.done else float(self.items[idx + 1].value)
            next_nonterminal = 0.0 if item.done else 1.0
            delta = float(item.reward) + gamma * next_value * next_nonterminal - float(item.value)
            gae = delta + gamma * gae_lambda * next_nonterminal * gae
            self.advantages[idx] = gae
        self.returns = self.advantages + np.asarray([i.value for i in self.items], dtype=np.float32)

    def __len__(self):
        return len(self.items)

    def minibatch(self, indices: np.ndarray, device: torch.device):
        selected = [self.items[int(i)] for i in indices]
        maps, valid = VariableMapActorCritic.collate_maps([i.map_obs for i in selected], device)
        globals_t = torch.as_tensor(np.stack([i.global_obs for i in selected]), dtype=torch.float32, device=device)
        masks_t = torch.as_tensor(np.stack([i.action_mask for i in selected]), dtype=torch.bool, device=device)
        actions_t = torch.as_tensor([i.action for i in selected], dtype=torch.long, device=device)
        old_log_probs_t = torch.as_tensor([i.log_prob for i in selected], dtype=torch.float32, device=device)
        advantages_t = torch.as_tensor(self.advantages[indices], dtype=torch.float32, device=device)
        returns_t = torch.as_tensor(self.returns[indices], dtype=torch.float32, device=device)
        return maps, globals_t, valid, masks_t, actions_t, old_log_probs_t, advantages_t, returns_t


class CustomPPO:
    """PPO optimizer with clipped policy/value objectives and GAE."""

    def __init__(self, policy: VariableMapActorCritic, config: PPOConfig | None = None, device="cpu"):
        self.policy = policy.to(device)
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=self.config.learning_rate,
            eps=1.0e-5,
            weight_decay=self.config.weight_decay,
        )
        self.update_count = 0

    def update(self, rollout: PPORolloutBuffer) -> dict[str, float]:
        if len(rollout) == 0 or rollout.advantages is None or rollout.returns is None:
            raise ValueError("Rollout must contain transitions and computed GAE")
        cfg = self.config
        advantages = rollout.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
        rollout.advantages = advantages.astype(np.float32)

        n = len(rollout)
        batch_size = min(cfg.minibatch_size, n)
        metrics = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_fraction": []}
        stop_early = False

        for _ in range(cfg.update_epochs):
            permutation = np.random.permutation(n)
            for start in range(0, n, batch_size):
                indices = permutation[start:start + batch_size]
                batch = rollout.minibatch(indices, self.device)
                maps, globals_t, valid, masks, actions, old_log_probs, adv, returns = batch
                logits, values = self.policy(maps, globals_t, valid)
                dist = VariableMapActorCritic._masked_distribution(logits, masks)
                new_log_probs = dist.log_prob(actions)
                entropy = dist.entropy().mean()

                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)
                unclipped = ratio * adv
                clipped = torch.clamp(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range) * adv
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = 0.5 * F.mse_loss(values, returns)
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_fraction = ((torch.abs(ratio - 1.0) > cfg.clip_range).float().mean()).item()
                metrics["policy_loss"].append(float(policy_loss.item()))
                metrics["value_loss"].append(float(value_loss.item()))
                metrics["entropy"].append(float(entropy.item()))
                metrics["approx_kl"].append(float(approx_kl))
                metrics["clip_fraction"].append(float(clip_fraction))

                if cfg.target_kl > 0 and approx_kl > cfg.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        self.update_count += 1
        return {key: float(np.mean(values)) if values else 0.0 for key, values in metrics.items()}

    def save_checkpoint(self, path: str, profile_id: str, extra: dict | None = None):
        payload = {
            "format": "neuroplayer-ppo-v1",
            "profile_id": str(profile_id),
            "model_config": {
                "map_channels": self.policy.map_channels,
                "global_features": self.policy.global_features,
                "action_count": self.policy.action_count,
                "width": self.policy.width,
            },
            "ppo_config": vars(self.config),
            "policy_state": self.policy.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "extra": extra or {},
        }
        # Write to a unique temporary file, then atomically replace the target,
        # so an interrupted save can never leave a truncated checkpoint under
        # the final name (which a registry entry may already point to).
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            torch.save(payload, str(tmp))
            replace_with_retry(tmp, target, attempts=40)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    @classmethod
    def load_checkpoint(cls, path: str, device="cpu", load_optimizer: bool = True):
        payload = torch.load(path, map_location=device, weights_only=False)
        if payload.get("format") != "neuroplayer-ppo-v1":
            raise ValueError(f"Unsupported checkpoint format in {path}")
        model_cfg = payload.get("model_config", {})
        config = PPOConfig(**payload.get("ppo_config", {}))
        policy = VariableMapActorCritic(**model_cfg)
        policy.load_state_dict(payload["policy_state"])
        trainer = cls(policy, config=config, device=device)
        if load_optimizer and payload.get("optimizer_state"):
            trainer.optimizer.load_state_dict(payload["optimizer_state"])
        if load_optimizer and payload.get("rng_state"):
            rng_state = payload["rng_state"]
            try:
                random.setstate(rng_state["python"])
                np.random.set_state(rng_state["numpy"])
                torch.set_rng_state(rng_state["torch_cpu"])
                if torch.cuda.is_available() and rng_state.get("torch_cuda"):
                    torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
            except (KeyError, TypeError, ValueError, RuntimeError):
                # Older or cross-device checkpoints may not contain compatible
                # RNG state. Model and optimizer weights remain loadable.
                pass
        trainer.update_count = int(payload.get("update_count", 0))
        return trainer, payload


class NeuroplayerAgent:
    """Inference wrapper consumed by the existing strategist integration."""

    def __init__(self, policy: VariableMapActorCritic, device="cpu", profile_id: str | None = None):
        self.policy = policy.to(device).eval()
        self.device = torch.device(device)
        self.profile_id = profile_id

    @classmethod
    def from_checkpoint(cls, path: str, device="cpu", expected_num_players: int | None = None):
        trainer, payload = CustomPPO.load_checkpoint(path, device=device, load_optimizer=False)
        extra = payload.get("extra") or {}
        stored_players = extra.get("training_players")
        stored_group = extra.get("training_group")
        if expected_num_players is not None:
            expected_group = {2: "1v1", 4: "4p"}.get(int(expected_num_players))
            if expected_group is None:
                raise ValueError(f"Unsupported expected_num_players: {expected_num_players}")
            if stored_players is not None and int(stored_players) != int(expected_num_players):
                raise ValueError(
                    f"Checkpoint '{path}' is trained for {stored_players} players, "
                    f"not {expected_num_players}. Cross-mode model use is forbidden."
                )
            if stored_group is not None and stored_group != expected_group:
                raise ValueError(
                    f"Checkpoint '{path}' belongs to group {stored_group}, not {expected_group}. "
                    "Cross-mode model use is forbidden."
                )
        return cls(trainer.policy, device=device, profile_id=payload.get("profile_id"))

    def predict_action(self, map_obs, global_obs, action_mask, deterministic=False, temperature=1.0):
        action, _, _, _ = self.policy.act(
            map_obs, global_obs, action_mask, device=self.device,
            deterministic=deterministic, temperature=temperature,
        )
        return action


def role_global_features(role_id: int) -> np.ndarray:
    """Best-effort global vector for legacy telemetry that lacks full state."""
    x = np.zeros(GLOBAL_FEATURES, dtype=np.float32)
    x[0] = 1.0  # entity_kind=unit
    rid = int(np.clip(role_id, 0, 2))
    x[3 + rid] = 1.0  # unit subtype one-hot
    x[8] = 1.0  # selected unit ready (unknown legacy states assumed ready)
    x[9] = 1.0  # selected unit HP ratio (unknown legacy states assumed full HP)
    return x


def legacy_role_mask(role_id: int) -> np.ndarray:
    mask = np.zeros(ACTION_COUNT, dtype=bool)
    rid = int(role_id)
    if rid == 0:  # worker
        mask[:30] = True
    elif rid in (1, 2):
        mask[:25] = True
        mask[28] = True
    else:
        mask[24] = True
    return mask


def pretrain_from_legacy_telemetry(
    policy: VariableMapActorCritic,
    telemetry_path: str,
    device="cpu",
    epochs: int = 8,
    batch_size: int = 128,
    learning_rate: float = 1.0e-4,
) -> dict[str, float]:
    """Warm-start the policy from stored demonstrations, if available.

    This is behavior cloning only; it is not treated as PPO experience.
    """
    try:
        data = np.load(telemetry_path)
        old_maps = data["obs"]
        actions = data["acts"].astype(np.int64)
        weights = data["weights"].astype(np.float32)
        roles = data["roles"].astype(np.int64) if "roles" in data else np.zeros(len(actions), dtype=np.int64)
    except (OSError, KeyError, ValueError) as exc:
        return {"samples": 0.0, "loss": 0.0, "reason": str(exc)}
    if len(actions) == 0:
        return {"samples": 0.0, "loss": 0.0}
    if old_maps.ndim != 4 or len(old_maps) != len(actions) or len(weights) != len(actions) or len(roles) != len(actions):
        return {"samples": 0.0, "loss": 0.0, "reason": "Telemetry arrays have inconsistent shapes"}
    if np.any((actions < 0) | (actions >= ACTION_COUNT)):
        return {"samples": 0.0, "loss": 0.0, "reason": "Telemetry contains out-of-range actions"}
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.clip(weights, 0.0, 10.0)
    if not np.any(weights > 0.0):
        weights = np.ones_like(weights, dtype=np.float32)

    maps = []
    globals_ = []
    masks = []
    for obs, role, action in zip(old_maps, roles, actions):
        arr = np.asarray(obs, dtype=np.float32)
        padded = np.zeros((policy.map_channels, arr.shape[1], arr.shape[2]), dtype=np.float32)
        channels = min(arr.shape[0], policy.map_channels)
        padded[:channels] = arr[:channels]
        mask = legacy_role_mask(int(role))
        mask[int(action)] = True
        maps.append(padded)
        globals_.append(role_global_features(int(role)))
        masks.append(mask)

    device = torch.device(device)
    policy.to(device).train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=float(learning_rate), weight_decay=1.0e-5)
    all_indices = np.arange(len(actions))
    loss_history = []
    for _ in range(max(1, int(epochs))):
        np.random.shuffle(all_indices)
        for start in range(0, len(all_indices), max(1, int(batch_size))):
            idx = all_indices[start:start + batch_size]
            mb_maps, valid = policy.collate_maps([maps[i] for i in idx], device)
            mb_global = torch.as_tensor(np.stack([globals_[i] for i in idx]), device=device)
            mb_masks = torch.as_tensor(np.stack([masks[i] for i in idx]), device=device)
            mb_actions = torch.as_tensor(actions[idx], dtype=torch.long, device=device)
            mb_weights = torch.as_tensor(weights[idx], dtype=torch.float32, device=device)
            logits, _ = policy(mb_maps, mb_global, valid)
            dist = VariableMapActorCritic._masked_distribution(logits, mb_masks)
            loss_each = -dist.log_prob(mb_actions)
            loss = (loss_each * mb_weights).mean() - 0.005 * dist.entropy().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            loss_history.append(float(loss.item()))
    policy.eval()
    return {"samples": float(len(actions)), "loss": float(np.mean(loss_history)) if loss_history else 0.0}
