"""Training scheduler for a persistent population of independent neuroplayers."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import random
import time

import numpy as np
import torch

from game_config import POOL_DIR, HUMAN_TELEMETRY_FILE, MAP_REPOSITORY_DIR, NEUROPLAYER_DIR
from map_repository import MapRepository
from neuroplayer_model import (
    CustomPPO,
    NeuroplayerAgent,
    PPOConfig,
    PPORolloutBuffer,
    RolloutItem,
    VariableMapActorCritic,
    pretrain_from_legacy_telemetry,
)
from neuroplayer_registry import NeuroplayerRegistry
from atomic_io import replace_with_retry, atomic_write_json
from model_hub import GLOBAL_MODEL_HUB


DEFAULT_POPULATION = 5
PROFILE_NAMES = [
    "Atlas", "Nova", "Orion", "Vega", "Sable", "Astra", "Rook", "Nyx", "Kestrel", "Echo",
    "Aegis", "Sol", "Morrow", "Onyx", "Lyra", "Cipher", "Drift", "Helix", "Rune", "Vanta",
    "Pioneer", "Quasar", "Mosaic", "Fable", "Juno", "Titan", "Lumen", "Kairo", "Nexus", "Arbor",
    "Comet", "Zephyr", "Cobalt", "Ember", "Meridian", "Talon", "Axiom", "Delta", "Sirocco", "Iris",
    "Bastion", "Mantis", "Raven", "Solstice", "Kepler", "Monarch", "Tempest", "Aurora", "Vertex", "Cinder",
]
STARTER_ARCHETYPES = [
    {"tag": "balanced", "lr": 1.00, "entropy": 0.015, "clip": 0.20},
    {"tag": "economic", "lr": 0.88, "entropy": 0.009, "clip": 0.15},
    {"tag": "aggressive", "lr": 1.12, "entropy": 0.024, "clip": 0.25},
    {"tag": "defensive", "lr": 0.92, "entropy": 0.010, "clip": 0.15},
    {"tag": "experimental", "lr": 1.22, "entropy": 0.030, "clip": 0.25},
]


def training_group_for_players(num_players: int) -> str:
    players = int(num_players)
    if players == 2:
        return "1v1"
    if players == 4:
        return "4p"
    raise ValueError(f"Unsupported player count: {num_players}")


def validate_profile_training_mode(profile: dict, num_players: int, *, context: str = "operation") -> str:
    expected_group = training_group_for_players(num_players)
    actual_group = profile.get("training_group")
    actual_players = profile.get("training_players")
    if actual_group != expected_group:
        raise ValueError(
            f"{context}: нейрогравець {profile.get('name', profile.get('agent_id', '?'))} "
            f"призначений для режиму {actual_group or 'без призначення'}, а запитано "
            f"{expected_group} ({num_players} гравці). Використання між режимами заборонене."
        )
    if actual_players is not None and int(actual_players) != int(num_players):
        raise ValueError(
            f"{context}: некоректні метадані профілю {profile.get('name', profile.get('agent_id', '?'))}: "
            f"training_players={actual_players}, очікується {num_players}."
        )
    return expected_group


def _sha256_file(path: str | Path) -> str | None:
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _four_player_performance_key(agent: dict) -> tuple[float, int, int, str]:
    games = max(0, int(agent.get("games", 0) or 0))
    wins = max(0, int(agent.get("wins", 0) or 0))
    win_rate = wins / games if games else -1.0
    return (win_rate, games, int(agent.get("training_updates", 0) or 0), str(agent.get("agent_id", "")))


def _population_strength_key(agent: dict, num_players: int) -> tuple:
    if int(num_players) == 2:
        return (float(agent.get("rating") or 1200.0), int(agent.get("games", 0) or 0), str(agent.get("agent_id", "")))
    if int(num_players) == 4:
        return _four_player_performance_key(agent)
    raise ValueError("Population strength key supports 2 or 4 players")


def decide_promotion(candidate_wins: int, incumbent_wins: int) -> bool:
    return int(candidate_wins) > int(incumbent_wins)


class NeuroplayerTrainingManager:
    def __init__(
        self,
        registry: NeuroplayerRegistry | None = None,
        maps: MapRepository | None = None,
        device: str | None = None,
        ppo_config: PPOConfig | None = None,
        seed: int = 20261218,
    ):
        default_root = Path(NEUROPLAYER_DIR)
        self.registry = registry or NeuroplayerRegistry(str(default_root))
        self.root = Path(self.registry.root)
        self.checkpoint_dir = self.root / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.maps = maps or MapRepository(MAP_REPOSITORY_DIR)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ppo_config = ppo_config or PPOConfig()
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.seed = int(seed)

    def bootstrap_population(self, count: int = DEFAULT_POPULATION, use_telemetry: bool = True) -> list[dict]:
        existing = self.registry.list_agents(sort_by_rating=False)
        missing = max(0, int(count) - len(existing))
        if missing == 0:
            return existing

        base_policy = VariableMapActorCritic()
        warmstart = {"samples": 0.0, "loss": 0.0}
        if use_telemetry and os.path.exists(HUMAN_TELEMETRY_FILE):
            warmstart = pretrain_from_legacy_telemetry(
                base_policy,
                HUMAN_TELEMETRY_FILE,
                device=self.device,
                epochs=8,
                batch_size=128,
            )
        base_state = deepcopy(base_policy.state_dict())
        telemetry_hash = _sha256_file(HUMAN_TELEMETRY_FILE)
        base_meta_path = self.root / "initial_policy.json"
        with base_meta_path.open("w", encoding="utf-8") as fh:
            json.dump({"warmstart": warmstart, "human_telemetry_sha256": telemetry_hash, "created_at": int(time.time())}, fh, indent=2)

        new_agents = []
        for index in range(len(existing), int(count)):
            name = PROFILE_NAMES[index] if index < len(PROFILE_NAMES) else f"Neuroplayer-{index + 1:03d}"
            torch.manual_seed(self.seed + index * 9973)
            policy = VariableMapActorCritic()
            policy.load_state_dict(base_state)
            with torch.no_grad():
                policy.actor.weight.add_(torch.randn_like(policy.actor.weight) * 0.0015)
                policy.actor.bias.add_(torch.randn_like(policy.actor.bias) * 0.0020)
            individual_config = PPOConfig(**vars(self.ppo_config))
            if index < len(STARTER_ARCHETYPES):
                archetype = STARTER_ARCHETYPES[index]
                individual_config.learning_rate *= float(archetype["lr"])
                individual_config.entropy_coef = float(archetype["entropy"])
                individual_config.clip_range = float(archetype["clip"])
                style_tags = ["population", "learnable", str(archetype["tag"])]
            else:
                individual_config.learning_rate *= float(self.rng.uniform(0.75, 1.25))
                individual_config.entropy_coef = float(self.rng.uniform(0.006, 0.030))
                individual_config.clip_range = float(self.rng.choice([0.15, 0.20, 0.25]))
                style_tags = ["population", "learnable", "evolved"]
            with torch.no_grad():
                for name_param, parameter in policy.named_parameters():
                    if name_param.startswith(("stem_conv.", "res1.", "down1.", "res2.", "down2.", "res3.")):
                        parameter.add_(torch.randn_like(parameter) * 0.001)
                    elif name_param.startswith("trunk."):
                        parameter.add_(torch.randn_like(parameter) * 0.003)
                    elif name_param.startswith("actor."):
                        parameter.add_(torch.randn_like(parameter) * 0.008)
            training_group = "1v1" if index < 30 else "4p"
            training_players = 2 if training_group == "1v1" else 4
            agent = self.registry.add_agent(
                name=name,
                checkpoint="",
                rating=1200.0,
                style_tags=style_tags,
                status="active",
                training_group=training_group,
                training_players=training_players,
            )
            trainer = CustomPPO(policy, config=individual_config, device=self.device)
            checkpoint_path = self.checkpoint_dir / f"{agent['agent_id']}_v0000.pt"
            trainer.save_checkpoint(str(checkpoint_path), profile_id=agent["agent_id"], extra={
                "warmstart": warmstart,
                "training_group": training_group,
                "training_players": training_players,
            })
            agent = self.registry.update_agent(
                agent["agent_id"],
                checkpoint=str(checkpoint_path),
                checkpoint_version=0,
                candidate_version=0,
                warmstart=warmstart,
                checkpoint_history=[str(checkpoint_path)],
                ppo_hyperparameters=vars(individual_config),
                human_telemetry_sha256=telemetry_hash,
                human_telemetry_attempted_sha256=telemetry_hash,
            )
            new_agents.append(agent)
        return existing + new_agents

    def _resolve_ckpt(self, checkpoint: str | Path | None) -> Path | None:
        return self.registry.resolve_checkpoint_path(checkpoint)

    def _load_training_model(self, profile: dict, expected_num_players: int) -> CustomPPO:
        checkpoint = profile.get("checkpoint")
        resolved = self._resolve_ckpt(checkpoint)
        if resolved is None:
            raise FileNotFoundError(f"No valid checkpoint for neuroplayer {profile.get('agent_id')}: {checkpoint}")
        trainer, payload = CustomPPO.load_checkpoint(str(resolved), device=self.device, load_optimizer=True)
        extra = payload.get("extra") or {}
        stored_players = extra.get("training_players")
        stored_group = extra.get("training_group")
        expected_group = training_group_for_players(expected_num_players)
        if stored_players is not None and int(stored_players) != int(expected_num_players):
            raise ValueError(
                f"Checkpoint for {profile.get('name', profile.get('agent_id'))} belongs to "
                f"{stored_players}-player mode; requested {expected_num_players}-player mode."
            )
        if stored_group is not None and stored_group != expected_group:
            raise ValueError(
                f"Checkpoint for {profile.get('name', profile.get('agent_id'))} belongs to "
                f"group {stored_group}; requested {expected_group}."
            )
        trainer.policy.train()
        return trainer

    def _load_opponents(self, learner_id: str, num_players: int) -> tuple[dict[int, NeuroplayerAgent], list[dict]]:
        needed = int(num_players) - 1
        learner = self.registry.get_agent(learner_id)
        if learner is None:
            raise KeyError(f"Unknown neuroplayer: {learner_id}")
        expected_group = validate_profile_training_mode(learner, num_players, context="Вибір суперників")
        available = [
            a for a in self.registry.list_agents(active_only=True)
            if a.get("agent_id") != learner_id
            and a.get("training_group") == expected_group
            and self._resolve_ckpt(a.get("checkpoint")) is not None
        ]
        learner_rating = float(learner.get("rating") or 1200.0) if expected_group == "1v1" else None
        opponents: list[dict] = []
        excluded = {learner_id}
        for _ in range(needed):
            candidates = [a for a in available if a["agent_id"] not in excluded]
            if not candidates:
                break
            if expected_group == "1v1":
                candidates.sort(key=lambda a: abs(float(a.get("rating") or 1200.0) - learner_rating))
                shortlist = candidates[:min(5, len(candidates))]
            else:
                shortlist = candidates
            selected = self.rng.choice(shortlist)
            validate_profile_training_mode(selected, num_players, context="Вибір суперника")
            opponents.append(selected)
            excluded.add(selected["agent_id"])
        models = {}
        for faction, profile in enumerate(opponents, start=2):
            resolved_opp = self._resolve_ckpt(profile["checkpoint"])
            models[faction] = NeuroplayerAgent.from_checkpoint(
                str(resolved_opp or profile["checkpoint"]), device=self.device, expected_num_players=num_players
            )
        return models, opponents

    def _next_map(self, num_players: int):
        record, terrain = self.maps.sample(
            split="train",
            num_players=num_players,
            rng=self.rng,
            difficulty_focus=0.30,
            minimum_difficulty_games=8,
        )
        return record, terrain

    def _regression_gate(
        self,
        agent_id: str,
        previous_checkpoint: str,
        candidate_checkpoint: str,
        games: int = 24,
        minimum_win_rate: float | None = None,
        num_players: int = 2,
        progress_callback=None,
    ) -> dict:
        learner_profile = self.registry.get_agent(agent_id)
        if learner_profile is None:
            raise KeyError(f"Unknown neuroplayer: {agent_id}")
        learner_group = validate_profile_training_mode(learner_profile, num_players, context="Перевірка кандидата")
        evaluation_maps = self.maps.list_maps(split="evaluation", num_players=num_players)
        resolved_prev = self._resolve_ckpt(previous_checkpoint)
        resolved_cand = self._resolve_ckpt(candidate_checkpoint)
        if resolved_prev is None:
            return {
                "status": "unverified",
                "promote": True,
                "reason": "Initial checkpoint; no incumbent exists yet",
                "candidate_win_rate": None,
            }
        if not evaluation_maps:
            return {
                "status": "blocked",
                "promote": False,
                "reason": f"No pre-generated {num_players}-player evaluation map bank",
                "candidate_win_rate": None,
            }
        from neuroplayer_evaluator import NeuroplayerEvaluator
        evaluator = NeuroplayerEvaluator(self.maps, device=self.device)

        def validation_progress(event):
            if progress_callback is not None:
                try:
                    progress_callback({
                        "phase": "validation",
                        "step": 0,
                        "steps_total": 0,
                        "validation_game_completed": int(event.get("games_completed", 0)),
                        "validation_games_total": int(event.get("games_total", games)),
                        "validation_map_id": event.get("map_id"),
                        "message": f"Перевірка кандидата: {int(event.get('games_completed', 0))}/{int(event.get('games_total', games))} матчів",
                    })
                except Exception:
                    pass

        if int(num_players) == 2:
            result = evaluator.evaluate_candidate(
                num_players=2,
                candidate_checkpoint=str(resolved_cand or candidate_checkpoint),
                candidate_id=f"{agent_id}:candidate",
                incumbent_checkpoint=str(resolved_prev),
                incumbent_id=f"{agent_id}:incumbent",
                split="evaluation",
                games=max(8, int(games)),
                seed=self.seed + int(time.time()) % 100000,
                progress_callback=validation_progress,
            )
            score = float(result["win_rate_a"])
            wins = result["wins"]
            cand_wins = int(wins.get(f"{agent_id}:candidate", 0))
            inc_wins = int(wins.get(f"{agent_id}:incumbent", 0))
            diagnostics = {"map_results": result["map_results"], "incumbent_win_rate": 1.0 - score}
        elif int(num_players) == 4:
            others = [
                a for a in self.registry.list_agents(active_only=True)
                if a["agent_id"] != agent_id and self._resolve_ckpt(a.get("checkpoint")) is not None
                and a.get("training_group") == learner_group
                and (a.get("training_players") in (None, 4))
            ]
            others.sort(key=_four_player_performance_key, reverse=True)
            if len(others) < 2:
                return {"status": "blocked", "promote": False, "reason": "Need two fixed opponents for 4-player regression"}
            result = evaluator.evaluate_candidate(
                num_players=4,
                candidate_checkpoint=str(resolved_cand or candidate_checkpoint),
                candidate_id=f"{agent_id}:candidate",
                incumbent_checkpoint=str(resolved_prev),
                incumbent_id=f"{agent_id}:incumbent",
                other_checkpoints={a["agent_id"]: str(self._resolve_ckpt(a["checkpoint"])) for a in others[:2]},
                split="evaluation",
                games=max(8, int(games)),
                seed=self.seed + int(time.time()) % 100000,
                progress_callback=validation_progress,
            )
            score = float(result["candidate_score"])
            cand_wins = int(result["candidate_wins"])
            inc_wins = int(result["incumbent_wins"])
            diagnostics = {"candidate_wins": cand_wins, "incumbent_wins": inc_wins, "external_wins": result["external_wins"]}
        else:
            return {"status": "blocked", "promote": False, "reason": f"Unsupported player count: {num_players}"}
        promote = decide_promotion(cand_wins, inc_wins)
        return {
            "status": "passed" if promote else "rejected",
            "promote": promote,
            "rule": "candidate_wins > incumbent_wins",
            "candidate_win_rate": score,
            "head_to_head": {"candidate_wins": cand_wins, "incumbent_wins": inc_wins},
            "games": int(result["games"]),
            **diagnostics,
        }

    def pbt_refresh(
        self,
        target_id: str | None = None,
        donor_id: str | None = None,
        perturb_std: float = 0.003,
        learning_rate_multiplier: float = 1.15,
        num_players: int | None = None,
    ) -> dict:
        agents = [a for a in self.registry.list_agents(active_only=True) if self._resolve_ckpt(a.get("checkpoint")) is not None]
        if num_players is not None:
            selected_group = training_group_for_players(num_players)
            agents = [a for a in agents if a.get("training_group") == selected_group]
        if len(agents) < 2:
            raise RuntimeError("PBT requires at least two initialized neuroplayers in the selected mode")
        by_id = {a["agent_id"]: a for a in agents}
        if target_id is None:
            selected_players = int(num_players) if num_players is not None else int(agents[0].get("training_players") or (2 if agents[0].get("training_group") == "1v1" else 4))
            target = sorted(agents, key=lambda a: _population_strength_key(a, selected_players))[0]
            target_id = target["agent_id"]
        else:
            target = by_id.get(target_id)
            if target is None:
                raise KeyError(f"Unknown PBT target: {target_id}")
        target_players = int(num_players) if num_players is not None else int(target.get("training_players") or (2 if target.get("training_group") == "1v1" else 4 if target.get("training_group") == "4p" else 0))
        if target_players not in (2, 4):
            raise ValueError(f"PBT target {target.get('name')} has no valid training mode assignment")
        target_group = validate_profile_training_mode(target, target_players, context="PBT target")
        agents = [a for a in agents if a.get("training_group") == target_group]
        by_id = {a["agent_id"]: a for a in agents}
        if target_id not in by_id:
            raise ValueError("PBT target is not in the selected mode population")
        target = by_id[target_id]
        if len(agents) < 2:
            raise RuntimeError(f"PBT requires at least two initialized neuroplayers in group {target_group}")
        if donor_id is None:
            donors = [a for a in sorted(agents, key=lambda a: _population_strength_key(a, target_players), reverse=True) if a["agent_id"] != target_id]
            donor = donors[0]
            donor_id = donor["agent_id"]
        else:
            donor = by_id.get(donor_id)
            if donor is None or donor_id == target_id:
                raise ValueError("PBT donor must be a different initialized neuroplayer in the same mode")
        validate_profile_training_mode(donor, target_players, context="PBT donor")

        trainer, donor_payload = CustomPPO.load_checkpoint(str(self._resolve_ckpt(donor["checkpoint"]) or donor["checkpoint"]), device=self.device, load_optimizer=True)
        donor_extra = donor_payload.get("extra") or {}
        donor_mode = donor_extra.get("training_players")
        donor_group = donor_extra.get("training_group")
        if donor_mode is not None and int(donor_mode) != target_players:
            raise ValueError("PBT donor checkpoint belongs to a different training mode")
        if donor_group is not None and donor_group != target_group:
            raise ValueError("PBT donor checkpoint belongs to a different training group")
        with torch.no_grad():
            for name, parameter in trainer.policy.named_parameters():
                if name.startswith(("actor.", "trunk.")):
                    parameter.add_(torch.randn_like(parameter) * float(perturb_std))
        trainer.config.learning_rate = max(1e-6, float(trainer.config.learning_rate) * float(learning_rate_multiplier))
        for group in trainer.optimizer.param_groups:
            group["lr"] = trainer.config.learning_rate

        version = max(int(target.get("checkpoint_version", 0)), int(target.get("candidate_version", 0))) + 1
        out_path = self.checkpoint_dir / f"{target_id}_pbt_v{version:04d}.pt"
        trainer.save_checkpoint(str(out_path), profile_id=target_id, extra={
            "pbt": True,
            "donor_id": donor_id,
            "donor_checkpoint": self.registry.normalize_checkpoint_path(donor["checkpoint"]),
            "perturb_std": float(perturb_std),
            "training_group": target_group,
            "training_players": target_players,
        })
        validation = self._regression_gate(
            target_id,
            str(target.get("checkpoint", "")),
            str(out_path),
            games=24,
            minimum_win_rate=0.40,
            num_players=target_players,
        )
        promoted = bool(validation.get("promote", False))
        history = list(target.get("checkpoint_history", []))
        candidate_history = list(target.get("candidate_history", []))
        candidate_history.append({
            "checkpoint": str(out_path),
            "version": version,
            "validation": validation,
            "created_at": int(time.time()),
            "source": "pbt",
        })
        if promoted:
            history.append(str(out_path))
        lineage = list(target.get("lineage_events", []))
        event = {
            "type": "pbt_refresh",
            "donor_id": donor_id,
            "checkpoint": str(out_path),
            "created_at": int(time.time()),
            "perturb_std": float(perturb_std),
            "learning_rate": trainer.config.learning_rate,
            "promoted": promoted,
            "validation": validation,
        }
        lineage.append(event)
        updated = self.registry.update_agent(
            target_id,
            checkpoint=str(out_path) if promoted else target.get("checkpoint"),
            checkpoint_version=version if promoted else int(target.get("checkpoint_version", 0)),
            candidate_version=version,
            checkpoint_history=history[-25:],
            candidate_history=candidate_history[-50:],
            parent_id=donor_id if promoted else target.get("parent_id"),
            ppo_hyperparameters=vars(trainer.config) if promoted else target.get("ppo_hyperparameters"),
            lineage_events=lineage[-50:],
            last_pbt_at=int(time.time()),
            rating_deviation=(
                max(120.0, float(target.get("rating_deviation") or 200.0) * (1.0 if not promoted else 1.20))
                if target_group == "1v1" else None
            ),
        )

        hub_result = None
        if promoted:
            try:
                hub_result = GLOBAL_MODEL_HUB.publish_promoted_model(
                    pt_path=out_path,
                    profile=updated,
                )
            except Exception as exc:
                hub_result = {"published": False, "reason": str(exc)}

        return {"target": updated, "donor": donor, "event": event, "promoted": promoted, "hub": hub_result}

    def run_pbt_round(self, count: int = 5, num_players: int = 2) -> list[dict]:
        group = training_group_for_players(num_players)
        agents = [
            a for a in self.registry.list_agents(active_only=True)
            if self._resolve_ckpt(a.get("checkpoint")) is not None
            and a.get("training_group") == group
        ]
        for agent in agents:
            validate_profile_training_mode(agent, num_players, context="PBT population")
        if len(agents) < 2:
            return []
        ranked = sorted(agents, key=lambda a: _population_strength_key(a, num_players))
        targets = ranked[:max(1, min(int(count), len(ranked) - 1))]
        donors = sorted(agents, key=lambda a: _population_strength_key(a, num_players), reverse=True)
        output = []
        for target in targets:
            donor = next(a for a in donors if a["agent_id"] != target["agent_id"])
            output.append(self.pbt_refresh(target["agent_id"], donor["agent_id"], num_players=num_players))
        return output

    def train_agent(
        self,
        agent_id: str,
        rollout_steps: int | None = None,
        num_players: int = 2,
        validation: bool = False,
        progress_callback=None,
    ) -> dict:
        profile = self.registry.get_agent(agent_id)
        if profile is None:
            raise KeyError(f"Unknown neuroplayer: {agent_id}")
        validate_profile_training_mode(profile, num_players, context="Навчання")
        from microrts_env import MicroRTSEnv

        def report(phase: str, **details):
            if progress_callback is not None:
                try:
                    progress_callback({
                        "agent_id": agent_id,
                        "agent_name": profile.get("name", agent_id),
                        "phase": phase,
                        **details,
                    })
                except Exception:
                    pass

        report("loading", step=0, steps_total=int(rollout_steps or self.ppo_config.rollout_steps))
        trainer = self._load_training_model(profile, expected_num_players=num_players)
        human_hash = _sha256_file(HUMAN_TELEMETRY_FILE)
        human_bc_metrics = None
        if human_hash and human_hash != profile.get(
            "human_telemetry_attempted_sha256", profile.get("human_telemetry_sha256")
        ):
            human_bc_metrics = pretrain_from_legacy_telemetry(
                trainer.policy,
                HUMAN_TELEMETRY_FILE,
                device=self.device,
                epochs=1,
                batch_size=128,
                learning_rate=2.0e-5,
            )
        steps_target = int(rollout_steps or self.ppo_config.rollout_steps)
        if steps_target <= 0:
            raise ValueError("rollout_steps must be positive")

        env = MicroRTSEnv(
            mode="selfplay",
            record_telemetry=False,
            lang="en",
            num_players=num_players,
            defer_reset=True,
        )
        env.external_opponent_selection = True
        env.opponent_model = None
        buffer = PPORolloutBuffer()
        completed_matches = []
        current_opponents: list[dict] = []
        current_map: dict | None = None
        current_terrain: np.ndarray | None = None

        def reset_episode():
            nonlocal current_opponents, current_map, current_terrain
            models, current_opponents = self._load_opponents(agent_id, num_players)
            required_opponents = int(num_players) - 1
            if len(current_opponents) != required_opponents:
                raise RuntimeError(
                    f"Training a {num_players}-player match requires {required_opponents} "
                    f"other initialized neuroplayers; found {len(current_opponents)}. "
                    "Bootstrap a larger population or initialize missing checkpoints first."
                )
            env.faction_models = {1: None, 2: None, 3: None, 4: None}
            for faction, model in models.items():
                env.faction_models[faction] = model
            env.opponent_model = None
            current_map, current_terrain = self._next_map(num_players)
            env.reset(options={"map_terrain": current_terrain, "map_id": current_map["map_id"]})

        try:
            reset_episode()
            report("rollout", step=0, steps_total=steps_target, completed_matches=0)
            progress_interval = max(1, steps_target // 100)
            for step_idx in range(steps_target):
                kind, pos, mask = env.get_current_p1_entity_and_mask()
                obs = env.get_policy_observation(kind, pos, faction=1)
                action, log_prob, value, _ = trainer.policy.act(
                    obs["map"], obs["global"], mask,
                    device=self.device,
                    deterministic=False,
                )
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                buffer.add(RolloutItem(
                    map_obs=obs["map"].copy(),
                    global_obs=obs["global"].copy(),
                    action_mask=np.asarray(mask, dtype=bool).copy(),
                    action=int(action),
                    log_prob=float(log_prob),
                    value=float(value),
                    reward=float(reward),
                    done=done,
                ))

                if done:
                    winner_faction = int(info.get("winning_faction", 0))
                    winner_id = agent_id if winner_faction == 1 else None
                    loser_ids = [a["agent_id"] for a in current_opponents]
                    all_ids = [agent_id] + loser_ids
                    if winner_faction > 1:
                        winner_id = next((a["agent_id"] for idx, a in enumerate(current_opponents, start=2) if idx == winner_faction), None)
                    if winner_id and loser_ids:
                        per_agent_actions = {agent_id: env.action_counts.get(1, np.zeros(30, dtype=np.int64)).tolist()}
                        for faction, opponent in enumerate(current_opponents, start=2):
                            per_agent_actions[opponent["agent_id"]] = env.action_counts.get(faction, np.zeros(30, dtype=np.int64)).tolist()
                        self.registry.record_match(
                            all_ids,
                            winner_id,
                            map_id=current_map.get("map_id"),
                            game_length=int(info.get("turn_count", env.turn_count)),
                            action_counts=per_agent_actions,
                        )
                    else:
                        self.registry.add_game_results(
                            agent_id,
                            games=1,
                            wins=1 if winner_faction == 1 else 0,
                            losses=0 if winner_faction == 1 else 1,
                        )
                    score = 1.0 if winner_faction == 1 else 0.0
                    self.maps.record_evaluation(current_map["map_id"], score, games=1)
                    completed_matches.append({
                        "map_id": current_map["map_id"],
                        "winner_faction": winner_faction,
                        "winner_agent_id": winner_id,
                        "turn_count": int(info.get("turn_count", env.turn_count)),
                    })
                    reset_episode()

                if (step_idx + 1) % progress_interval == 0 or step_idx + 1 == steps_target:
                    report(
                        "rollout",
                        step=step_idx + 1,
                        steps_total=steps_target,
                        completed_matches=len(completed_matches),
                    )

            report("ppo_update", step=steps_target, steps_total=steps_target, completed_matches=len(completed_matches))
            if buffer.items and not buffer.items[-1].done:
                kind, pos, _ = env.get_current_p1_entity_and_mask()
                final_obs = env.get_policy_observation(kind, pos, faction=1)
                last_value = trainer.policy.value(final_obs["map"], final_obs["global"], device=self.device)
            else:
                last_value = 0.0
            buffer.finish(last_value, trainer.config.gamma, trainer.config.gae_lambda)
            metrics = trainer.update(buffer)
            report("saving_candidate", step=steps_target, steps_total=steps_target, metrics=metrics)

            next_version = max(int(profile.get("checkpoint_version", 0)), int(profile.get("candidate_version", 0))) + 1
            new_path = self.checkpoint_dir / f"{agent_id}_candidate_v{next_version:04d}.pt"
            tmp_path = new_path.with_name(f".{new_path.stem}.{os.getpid()}.{time.time_ns()}.tmp")
            trainer.save_checkpoint(str(tmp_path), profile_id=agent_id, extra={
                "training_group": profile.get("training_group"),
                "training_players": int(num_players),
                "training_steps": steps_target,
                "completed_matches": completed_matches,
                "ppo_metrics": metrics,
                "human_bc_metrics": human_bc_metrics,
            })
            replace_with_retry(tmp_path, new_path, attempts=40)
            current = self.registry.get_agent(agent_id) or profile
            previous_checkpoint = current.get("checkpoint")
            report(
                "validation",
                step=0,
                steps_total=0,
                validation_game_completed=0,
                validation_games_total=24,
                message="Перевірка кандидата: 0/24 матчів",
            )
            validation_result = self._regression_gate(
                agent_id,
                previous_checkpoint,
                str(new_path),
                games=24,
                minimum_win_rate=0.40,
                num_players=num_players,
                progress_callback=progress_callback,
            )
            history = list(current.get("checkpoint_history", []))
            if previous_checkpoint and previous_checkpoint not in history:
                history.append(previous_checkpoint)
            candidate_history = list(current.get("candidate_history", []))
            candidate_history.append({
                "checkpoint": str(new_path),
                "version": next_version,
                "validation": validation_result,
                "created_at": int(time.time()),
            })
            promoted = bool(validation_result.get("promote", False))
            if promoted:
                history.append(str(new_path))
            updated = self.registry.update_agent(
                agent_id,
                checkpoint=str(new_path) if promoted else previous_checkpoint,
                checkpoint_version=next_version if promoted else int(current.get("checkpoint_version", 0)),
                candidate_version=next_version,
                checkpoint_history=history[-25:],
                candidate_history=candidate_history[-50:],
                training_updates=int(current.get("training_updates", 0)) + 1,
                last_trained_at=int(time.time()),
                last_ppo_metrics=metrics,
                ppo_hyperparameters=vars(trainer.config),
                last_training_steps=steps_target,
                last_validation=validation_result,
                human_telemetry_sha256=(human_hash if promoted and human_hash else current.get("human_telemetry_sha256")),
                human_telemetry_attempted_sha256=(human_hash if human_hash else current.get("human_telemetry_attempted_sha256")),
                last_human_bc_metrics=human_bc_metrics,
                rejected_candidates=int(current.get("rejected_candidates", 0)) + (0 if promoted else 1),
            )

            hub_result = None
            if promoted:
                try:
                    hub_result = GLOBAL_MODEL_HUB.publish_promoted_model(
                        pt_path=new_path,
                        profile=updated,
                    )
                except Exception as exc:
                    hub_result = {"published": False, "reason": str(exc)}

            report(
                "completed",
                step=steps_target,
                steps_total=steps_target,
                completed_matches=len(completed_matches),
                promoted=promoted,
                validation=validation_result,
                metrics=metrics,
                rating=updated.get("rating"),
                hub=hub_result,
            )
            return {
                "agent": updated,
                "steps": steps_target,
                "completed_matches": len(completed_matches),
                "metrics": metrics,
                "validation": validation_result,
                "human_bc_metrics": human_bc_metrics,
                "promoted": promoted,
                "candidate_checkpoint": str(new_path),
                "match_samples": completed_matches[-10:],
                "hub": hub_result,
            }
        finally:
            env.close()

    def run_ai_vs_ai(self, games: int = 20, num_players: int = 2, agent_ids: list[str] | None = None) -> dict:
        from neuroplayer_evaluator import NeuroplayerEvaluator

        expected_group = training_group_for_players(num_players)
        all_agents = [a for a in self.registry.list_agents(active_only=True) if self._resolve_ckpt(a.get("checkpoint")) is not None]
        if agent_ids:
            if len(set(agent_ids)) != len(agent_ids):
                raise ValueError("AI-vs-AI agent_ids contain duplicates")
            wanted = set(agent_ids)
            all_by_id = {a["agent_id"]: a for a in all_agents}
            missing = sorted(wanted - set(all_by_id))
            if missing:
                raise RuntimeError(f"Unknown or uninitialized neuroplayers: {missing}")
            agents = [all_by_id[agent_id] for agent_id in agent_ids]
            wrong_mode = [a.get("name", a["agent_id"]) for a in agents if a.get("training_group") != expected_group]
            if wrong_mode:
                raise ValueError(f"AI-vs-AI {num_players}p cannot use profiles from another mode: {wrong_mode}")
        else:
            agents = [a for a in all_agents if a.get("training_group") == expected_group]
        for agent in agents:
            validate_profile_training_mode(agent, num_players, context="AI-vs-AI")
        agents.sort(key=lambda a: _population_strength_key(a, num_players), reverse=True)
        evaluator = NeuroplayerEvaluator(self.maps, device=self.device)
        if int(num_players) == 4:
            if agent_ids:
                if len(agents) != 4:
                    raise RuntimeError("Targeted 4-player AI-vs-AI requires exactly four valid --agent-ids")
                selected = agents
            elif len(agents) <= 4:
                selected = agents
            else:
                indices = np.linspace(0, len(agents) - 1, 4).round().astype(int).tolist()
                selected = [agents[index] for index in indices]
            if len(selected) != 4:
                raise RuntimeError("4-player AI-vs-AI requires four initialized neuroplayers")
            checkpoints = {a["agent_id"]: str(self._resolve_ckpt(a["checkpoint"]) or a["checkpoint"]) for a in selected}
            result = evaluator.evaluate_four_player_group(checkpoints, split="evaluation", games=games, seed=self.seed)
            for match in result["matches"]:
                self.registry.record_match(
                    agent_ids=list(match["faction_agents"].values()),
                    winner_id=match["winner"],
                    map_id=match["map_id"],
                    game_length=match["game_length"],
                    action_counts=match.get("action_counts"),
                )
            return result

        if len(agents) < 2:
            raise RuntimeError("AI-vs-AI requires at least two initialized neuroplayers")
        pairs = []
        if agent_ids or len(agents) <= 8:
            selected = agents
        else:
            indices = np.linspace(0, len(agents) - 1, 8).round().astype(int).tolist()
            selected = [agents[index] for index in indices]
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                a, b = selected[i], selected[j]
                pair_result = evaluator.evaluate_pair(
                    str(self._resolve_ckpt(a["checkpoint"]) or a["checkpoint"]), a["agent_id"],
                    str(self._resolve_ckpt(b["checkpoint"]) or b["agent_id"]), b["agent_id"],
                    split="evaluation", games=games, num_players=2,
                    seed=self.seed + len(pairs) * 101,
                )
                for match in pair_result["matches"]:
                    self.registry.record_match(
                        [a["agent_id"], b["agent_id"]],
                        match["winner"],
                        map_id=match["map_id"],
                        game_length=match["game_length"],
                        action_counts=match.get("action_counts"),
                    )
                pairs.append({"agent_a": a["agent_id"], "agent_b": b["agent_id"], **pair_result})
        return {"num_players": 2, "pairs": pairs}

    def train_population_round(self, agent_ids: list[str] | None = None, **kwargs) -> list[dict]:
        num_players = int(kwargs.get("num_players", 2))
        expected_group = training_group_for_players(num_players)
        agents = [
            a for a in self.registry.list_agents(active_only=True)
            if a.get("training_group") == expected_group
        ]
        if agent_ids is not None:
            wanted = set(agent_ids)
            by_id = {a["agent_id"]: a for a in self.registry.list_agents(active_only=True)}
            missing = sorted(wanted - set(by_id))
            wrong_mode = [
                by_id[x].get("name", x) for x in wanted & set(by_id)
                if by_id[x].get("training_group") != expected_group
            ]
            if missing or wrong_mode:
                raise ValueError(f"Training population mode mismatch; missing={missing}, wrong_mode={wrong_mode}")
            agents = [by_id[x] for x in agent_ids]
        if num_players == 2:
            agents.sort(key=lambda a: (
                int(a.get("training_updates", 0)), int(a.get("games", 0)),
                float(a.get("rating") or 1200.0), str(a.get("agent_id", "")),
            ))
        else:
            agents.sort(key=lambda a: (
                int(a.get("training_updates", 0)), int(a.get("games", 0)),
                str(a.get("agent_id", "")),
            ))
        results = []
        for profile in agents:
            results.append(self.train_agent(profile["agent_id"], **kwargs))
        return results


def select_profiles_for_update(
    registry: NeuroplayerRegistry,
    num_players: int,
    selected_ids: list[str] | None,
    population_limit: int | None = None,
) -> list[dict]:
    group = training_group_for_players(num_players)
    if selected_ids is not None:
        chosen = [registry.get_agent(agent_id) for agent_id in selected_ids]
        chosen = [a for a in chosen if a and a.get("status", "active") == "active"]
        for profile in chosen:
            validate_profile_training_mode(profile, num_players, context="Вибір профілів")
        return chosen
    chosen = [
        a for a in registry.list_agents(active_only=True, sort_by_rating=False)
        if a.get("training_group") == group
    ]
    if int(num_players) == 2:
        chosen.sort(key=lambda a: (
            int(a.get("training_updates", 0)), int(a.get("games", 0)),
            float(a.get("rating") or 1200.0), str(a.get("agent_id", "")),
        ))
    else:
        chosen.sort(key=lambda a: (
            int(a.get("training_updates", 0)), int(a.get("games", 0)),
            str(a.get("agent_id", "")),
        ))
    if population_limit:
        chosen = chosen[:population_limit]
    return chosen


def _write_dashboard_status(path: str | None, payload: dict):
    if not path:
        return
    status_path = Path(path)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    data = {"updated_at": int(time.time()), **payload}
    atomic_write_json(status_path, data, ensure_ascii=False, indent=2, attempts=40)


def _stop_requested(path: str | None) -> bool:
    return bool(path and Path(path).exists())


def _resume_file_path(status_path: str | None) -> Path | None:
    if not status_path:
        return None
    return Path(status_path).with_name("dashboard_resume.json")


def _load_resume_state(resume_path: Path | None, *, players: int, updates: int, steps: int, selected_ids: list[str] | None) -> dict:
    empty = {
        "update_idx": 0,
        "completed_agent_ids": [],
        "trained_count": 0,
    }
    if not resume_path or not resume_path.is_file():
        return empty
    try:
        data = json.loads(resume_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return empty
        if (
            int(data.get("players", -1)) != int(players)
            or int(data.get("updates_total", -1)) != int(updates)
            or int(data.get("steps_total", -1)) != int(steps)
            or (data.get("selected_ids") or None) != (selected_ids or None)
        ):
            return empty
        update_idx = max(0, int(data.get("update_idx", 0)))
        if update_idx >= int(updates):
            return empty
        completed_ids = [str(x) for x in data.get("completed_agent_ids", []) if isinstance(x, str)]
        trained_count = max(0, int(data.get("trained_count", 0)))
        return {
            "update_idx": update_idx,
            "completed_agent_ids": completed_ids,
            "trained_count": trained_count,
        }
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return empty


def _save_resume_state(
    resume_path: Path | None,
    *,
    players: int,
    updates: int,
    steps: int,
    selected_ids: list[str] | None,
    update_idx: int,
    completed_agent_ids: list[str],
    trained_count: int,
) -> None:
    if not resume_path:
        return
    resume_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        resume_path,
        {
            "players": int(players),
            "updates_total": int(updates),
            "steps_total": int(steps),
            "selected_ids": list(selected_ids) if selected_ids else None,
            "update_idx": int(update_idx),
            "completed_agent_ids": list(completed_agent_ids),
            "trained_count": int(trained_count),
            "updated_at": int(time.time()),
        },
        ensure_ascii=False,
        indent=2,
        attempts=40,
    )


def _clear_resume_state(resume_path: Path | None) -> None:
    if resume_path and resume_path.is_file():
        try:
            resume_path.unlink()
        except OSError:
            pass


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train persistent neuroplayers with custom PPO")
    parser.add_argument("--bootstrap", action="store_true", help="Create missing population profiles")
    parser.add_argument("--population", type=int, default=DEFAULT_POPULATION)
    parser.add_argument("--agent-id", default=None, help="Train one neuroplayer (also implies --train)")
    parser.add_argument("--train", action="store_true", help="Run PPO training after optional bootstrap")
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--players", type=int, choices=(2, 4), default=2)
    parser.add_argument("--pbt", action="store_true", help="Run one population-based training refresh round")
    parser.add_argument("--pbt-count", type=int, default=5)
    parser.add_argument("--ai-vs-ai", action="store_true", help="Run population matches on the evaluation map bank")
    parser.add_argument("--games", type=int, default=20, help="Games per AI-vs-AI pairing")
    parser.add_argument("--agent-ids", default=None, help="Comma-separated profile IDs for targeted training/evaluation")
    parser.add_argument("--no-telemetry-warmstart", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dashboard-status", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--dashboard-stop", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.population < 1 or args.population > len(PROFILE_NAMES):
        parser.error(f"--population must be between 1 and {len(PROFILE_NAMES)}")
    if args.updates < 1 or args.steps < 1:
        parser.error("--updates and --steps must be positive")

    status_path = args.dashboard_status
    stop_path = args.dashboard_stop
    resume_path = _resume_file_path(status_path)
    _write_dashboard_status(status_path, {
        "status": "starting", "phase": "starting", "message": "Підготовка тренувального процесу",
        "population_target": args.population, "updates_total": args.updates,
        "steps_total": args.steps, "players": args.players,
    })
    manager = NeuroplayerTrainingManager(device=args.device, ppo_config=PPOConfig(rollout_steps=args.steps))
    if args.bootstrap:
        _write_dashboard_status(status_path, {"status": "running", "phase": "bootstrap", "message": "Перевірка та створення популяції"})
        agents = manager.bootstrap_population(args.population, use_telemetry=not args.no_telemetry_warmstart)
        print(f"Population ready: {len(agents)} neuroplayers", flush=True)
        _write_dashboard_status(status_path, {"status": "running", "phase": "bootstrap_complete", "message": f"Популяція готова: {len(agents)} нейрогравців", "population_ready": len(agents)})
    if args.pbt:
        events = manager.run_pbt_round(count=args.pbt_count, num_players=args.players)
        print(f"PBT refreshed: {len(events)} neuroplayers", flush=True)
    if args.ai_vs_ai:
        chosen_ids = [x.strip() for x in args.agent_ids.split(",") if x.strip()] if args.agent_ids else None
        result = manager.run_ai_vs_ai(games=args.games, num_players=args.players, agent_ids=chosen_ids)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not (args.train or args.agent_id):
        if not args.bootstrap and not args.pbt and not args.ai_vs_ai:
            parser.print_help()
        _write_dashboard_status(status_path, {"status": "completed", "phase": "completed", "message": "Команда завершена"})
        return
    if not manager.maps.list_maps(split="train", num_players=args.players):
        raise SystemExit(
            f"No pre-generated training maps for {args.players} players. "
            f"Run: python map_repository.py --split train --players {args.players} --count 500"
        )
    selected_ids = (
        [args.agent_id] if args.agent_id else
        [x.strip() for x in args.agent_ids.split(",") if x.strip()] if args.agent_ids else None
    )
    if selected_ids:
        selected = [manager.registry.get_agent(agent_id) for agent_id in selected_ids]
    else:
        expected_group = training_group_for_players(args.players)
        selected = [
            x for x in manager.registry.list_agents(active_only=True, sort_by_rating=False)
            if x.get("training_group") == expected_group
        ]
    selected = [x for x in selected if x and x.get("status", "active") == "active"]
    if not selected:
        raise SystemExit("No active selected agents found. Prepare the population first.")
    if len(selected) != len(selected_ids or selected):
        raise SystemExit("One or more selected agent IDs are missing or inactive.")
    expected_group = training_group_for_players(args.players)
    wrong_mode = [
        x.get("name", x.get("agent_id")) for x in selected
        if x.get("training_group") != expected_group
        or x.get("training_players") not in (None, args.players)
    ]
    if wrong_mode:
        raise SystemExit(
            f"Refusing cross-mode training: --players {args.players} requires group "
            f"{expected_group}. Wrong profiles: {', '.join(wrong_mode[:10])}"
        )

    if status_path and selected_ids is None:
        selected = selected[:args.population]
    total_profiles = len(selected)

    resume_state = _load_resume_state(
        resume_path,
        players=args.players,
        updates=args.updates,
        steps=args.steps,
        selected_ids=selected_ids,
    )
    start_update_idx = int(resume_state["update_idx"])
    completed_in_current_update = set(resume_state["completed_agent_ids"])
    trained_count = int(resume_state["trained_count"])

    if start_update_idx > 0 or completed_in_current_update:
        print(
            f"Resuming training from update {start_update_idx + 1}/{args.updates} "
            f"(already completed profiles: {trained_count})",
            flush=True,
        )

    _write_dashboard_status(status_path, {
        "status": "running", "phase": "training",
        "message": (
            f"Продовження навчання з циклу {start_update_idx + 1}/{args.updates}"
            if (start_update_idx > 0 or completed_in_current_update)
            else "Навчання популяції розпочалося"
        ),
        "population_ready": len(manager.registry.list_agents(active_only=True)),
        "profiles_total": total_profiles, "updates_total": args.updates,
        "steps_total": args.steps, "players": args.players,
        "completed_profiles": trained_count,
    })

    stopped = False
    for update_idx in range(start_update_idx, args.updates):
        selected = select_profiles_for_update(
            manager.registry, args.players, selected_ids,
            population_limit=(args.population if (status_path and selected_ids is None) else None),
        )
        current_completed_ids = list(completed_in_current_update) if update_idx == start_update_idx else []
        completed_set = set(current_completed_ids)

        for profile_idx, profile in enumerate(selected):
            if profile["agent_id"] in completed_set:
                continue
            if _stop_requested(stop_path):
                _save_resume_state(
                    resume_path,
                    players=args.players,
                    updates=args.updates,
                    steps=args.steps,
                    selected_ids=selected_ids,
                    update_idx=update_idx,
                    completed_agent_ids=current_completed_ids,
                    trained_count=trained_count,
                )
                stopped = True
                break

            def on_progress(event, _profile=profile, _profile_idx=profile_idx, _update_idx=update_idx):
                payload = {
                    "status": "running",
                    "phase": event.get("phase", "training"),
                    "message": event.get("phase", "training"),
                    "update": _update_idx + 1,
                    "updates_total": args.updates,
                    "profile_index": _profile_idx + 1,
                    "profiles_total": len(selected),
                    "completed_profiles": trained_count,
                    "population_ready": len(manager.registry.list_agents(active_only=True)),
                    "players": args.players,
                    "steps_total": args.steps,
                    **event,
                }
                if event.get("phase") == "rollout":
                    payload["message"] = f"{event.get('agent_name', _profile.get('name'))}: rollout"
                elif event.get("phase") == "validation":
                    payload["message"] = f"{event.get('agent_name', _profile.get('name'))}: перевірка кандидата"
                elif event.get("phase") == "completed":
                    payload["message"] = f"{event.get('agent_name', _profile.get('name'))}: профіль завершено"
                _write_dashboard_status(status_path, payload)

            result = manager.train_agent(
                profile["agent_id"],
                rollout_steps=args.steps,
                num_players=args.players,
                progress_callback=on_progress if status_path else None,
            )
            trained_count += 1
            current_completed_ids.append(profile["agent_id"])
            completed_set.add(profile["agent_id"])

            _save_resume_state(
                resume_path,
                players=args.players,
                updates=args.updates,
                steps=args.steps,
                selected_ids=selected_ids,
                update_idx=update_idx,
                completed_agent_ids=current_completed_ids,
                trained_count=trained_count,
            )

            rating_value = result["agent"].get("rating")
            rating_label = f"rating={float(rating_value):.1f}" if args.players == 2 and rating_value is not None else "rating=не застосовується (4p)"
            hub_info = result.get("hub") or {}
            hub_label = f"hub={hub_info.get('published')}" if result["promoted"] else "hub=skip"
            print(
                f"[{update_idx + 1}/{args.updates}] {result['agent']['name']} "
                f"{rating_label} steps={result['steps']} "
                f"matches={result['completed_matches']} promoted={result['promoted']} "
                f"{hub_label} policy_loss={result['metrics']['policy_loss']:.4f}",
                flush=True,
            )
            if _stop_requested(stop_path):
                stopped = True
                break

        if stopped:
            break

        completed_in_current_update.clear()
        _save_resume_state(
            resume_path,
            players=args.players,
            updates=args.updates,
            steps=args.steps,
            selected_ids=selected_ids,
            update_idx=update_idx + 1,
            completed_agent_ids=[],
            trained_count=trained_count,
        )

    if not stopped:
        _clear_resume_state(resume_path)

    final_status = "stopped" if stopped else "completed"
    _write_dashboard_status(status_path, {
        "status": final_status,
        "phase": final_status,
        "message": (
            "Безпечна зупинка після завершення поточного нейрогравця (прогрес збережено для продовження)"
            if stopped else "Усі заплановані цикли навчання завершено"
        ),
        "completed_profiles": trained_count,
        "profiles_total": total_profiles,
        "updates_total": args.updates,
        "steps_total": args.steps,
        "players": args.players,
    })


if __name__ == "__main__":
    main()