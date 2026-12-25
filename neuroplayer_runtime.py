from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
from typing import Any

import numpy as np

from game_config import (
    CASTLE_MAX_HP,
    MAX_GOLD,
    MAX_STEPS,
    MODELS_CACHE_DIR,
    NEUROPLAYER_DIR,
    PROJECT_ROOT,
    RELATIVE_OFFSETS,
)
from neuroplayer_registry import NeuroplayerRegistry, choose_dda_opponent


MAP_CHANNELS = 32
GLOBAL_FEATURES = 41
ACTION_COUNT = 30


def transform_offset_for_faction(dr: int, dc: int, faction: int) -> tuple[int, int]:
    f = int(faction)
    if f == 2:
        return (-int(dr), -int(dc))
    if f == 3:
        return (-int(dr), int(dc))
    if f == 4:
        return (int(dr), -int(dc))
    return (int(dr), int(dc))


def transform_action_for_faction(action: int, faction: int) -> int:
    act = int(action)
    f = int(faction)
    if f == 1:
        return act
    if 0 <= act <= 11:
        dr, dc = RELATIVE_OFFSETS[act]
        tdr, tdc = transform_offset_for_faction(dr, dc, f)
        if (tdr, tdc) in RELATIVE_OFFSETS:
            return int(RELATIVE_OFFSETS.index((tdr, tdc)))
    elif 12 <= act <= 23:
        dr, dc = RELATIVE_OFFSETS[act - 12]
        tdr, tdc = transform_offset_for_faction(dr, dc, f)
        if (tdr, tdc) in RELATIVE_OFFSETS:
            return int(12 + RELATIVE_OFFSETS.index((tdr, tdc)))
    return act


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _layer_norm_chw(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=0, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=0, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w[:, None, None] + b[:, None, None]


def _layer_norm_1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean()
    var = ((x - mean) ** 2).mean()
    return (x - mean) / np.sqrt(var + eps) * w + b


def _conv2d_3x3(x: np.ndarray, w_mat: np.ndarray, out_c: int, stride: int = 1, padding: int = 1) -> np.ndarray:
    c_in, h, w = x.shape
    if padding > 0:
        xp = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        xp = x
    out_h = (h + 2 * padding - 3) // stride + 1
    out_w = (w + 2 * padding - 3) // stride + 1
    s0, s1, s2 = xp.strides
    cols = np.lib.stride_tricks.as_strided(
        xp,
        shape=(c_in, 3, 3, out_h, out_w),
        strides=(s0, s1, s2, s1 * stride, s2 * stride),
    ).reshape(c_in * 9, out_h * out_w)
    return (w_mat @ cols).reshape(out_c, out_h, out_w)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class NumpyNeuroplayerAgent:
    def __init__(self, weights: dict[str, np.ndarray], meta: dict[str, Any] | None = None):
        self.meta = dict(meta or {})
        self.profile_id = self.meta.get("profile_id")
        self.w: dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self._conv_mats: dict[str, tuple[np.ndarray, int]] = {}
        for key in (
            "stem_conv.weight",
            "res1.conv1.weight",
            "res1.conv2.weight",
            "down1.weight",
            "res2.conv1.weight",
            "res2.conv2.weight",
            "down2.weight",
            "res3.conv1.weight",
            "res3.conv2.weight",
        ):
            arr = self.w[key]
            out_c = int(arr.shape[0])
            self._conv_mats[key] = (arr.reshape(out_c, -1).copy(), out_c)
        self._lin_t: dict[str, np.ndarray] = {}
        for key in (
            "global_encoder.0.weight",
            "global_encoder.3.weight",
            "trunk.0.weight",
            "trunk.3.weight",
            "actor.weight",
            "critic.weight",
        ):
            self._lin_t[key] = self.w[key].T.copy()

    @classmethod
    def from_npz(cls, path: str | Path, expected_num_players: int | None = None) -> "NumpyNeuroplayerAgent":
        file_path = Path(path)
        with np.load(file_path, allow_pickle=False) as archive:
            meta: dict[str, Any] = {}
            if "__meta_json__" in archive.files:
                raw_meta = bytes(archive["__meta_json__"].tobytes()).decode("utf-8")
                meta = json.loads(raw_meta)
            if expected_num_players is not None:
                expected_group = {2: "1v1", 4: "4p"}.get(int(expected_num_players))
                if expected_group is None:
                    raise ValueError(f"Unsupported expected_num_players: {expected_num_players}")
                stored_players = meta.get("training_players")
                stored_group = meta.get("training_group")
                if stored_players is not None and int(stored_players) != int(expected_num_players):
                    raise ValueError(
                        f"Runtime weights '{file_path}' belong to {stored_players}p, not {expected_num_players}p."
                    )
                if stored_group is not None and stored_group != expected_group:
                    raise ValueError(
                        f"Runtime weights '{file_path}' belong to group {stored_group}, not {expected_group}."
                    )
            weights = {
                k: np.asarray(archive[k], dtype=np.float32)
                for k in archive.files
                if k != "__meta_json__"
            }
        return cls(weights, meta=meta)

    def _res_block(self, x: np.ndarray, prefix: str) -> np.ndarray:
        w1, oc1 = self._conv_mats[f"{prefix}.conv1.weight"]
        y = _conv2d_3x3(x, w1, oc1, stride=1, padding=1)
        y = _silu(_layer_norm_chw(y, self.w[f"{prefix}.norm1.norm.weight"], self.w[f"{prefix}.norm1.norm.bias"]))
        w2, oc2 = self._conv_mats[f"{prefix}.conv2.weight"]
        y = _conv2d_3x3(y, w2, oc2, stride=1, padding=1)
        y = _layer_norm_chw(y, self.w[f"{prefix}.norm2.norm.weight"], self.w[f"{prefix}.norm2.norm.bias"])
        return _silu(x + y)

    def forward_logits_and_value(self, map_obs: np.ndarray, global_obs: np.ndarray) -> tuple[np.ndarray, float]:
        x = np.asarray(map_obs, dtype=np.float32)
        g = np.asarray(global_obs, dtype=np.float32)

        w_stem, oc_stem = self._conv_mats["stem_conv.weight"]
        x = _conv2d_3x3(x, w_stem, oc_stem, stride=1, padding=1)
        x = _silu(_layer_norm_chw(x, self.w["stem_norm.norm.weight"], self.w["stem_norm.norm.bias"]))
        x = self._res_block(x, "res1")

        w_d1, oc_d1 = self._conv_mats["down1.weight"]
        x = _conv2d_3x3(x, w_d1, oc_d1, stride=2, padding=1)
        x = _silu(_layer_norm_chw(x, self.w["norm1.norm.weight"], self.w["norm1.norm.bias"]))
        x = self._res_block(x, "res2")

        w_d2, oc_d2 = self._conv_mats["down2.weight"]
        x = _conv2d_3x3(x, w_d2, oc_d2, stride=2, padding=1)
        x = _silu(_layer_norm_chw(x, self.w["norm2.norm.weight"], self.w["norm2.norm.bias"]))
        x = self._res_block(x, "res3")

        pooled_mean = x.mean(axis=(1, 2))
        pooled_max = x.max(axis=(1, 2))
        spatial = np.concatenate([pooled_mean, pooled_max], axis=0)

        g = g @ self._lin_t["global_encoder.0.weight"] + self.w["global_encoder.0.bias"]
        g = _silu(_layer_norm_1d(g, self.w["global_encoder.1.weight"], self.w["global_encoder.1.bias"]))
        g = _silu(g @ self._lin_t["global_encoder.3.weight"] + self.w["global_encoder.3.bias"])

        fused = np.concatenate([spatial, g], axis=0)
        h = fused @ self._lin_t["trunk.0.weight"] + self.w["trunk.0.bias"]
        h = _silu(_layer_norm_1d(h, self.w["trunk.1.weight"], self.w["trunk.1.bias"]))
        h = _silu(h @ self._lin_t["trunk.3.weight"] + self.w["trunk.3.bias"])

        logits = h @ self._lin_t["actor.weight"] + self.w["actor.bias"]
        value = float((h @ self._lin_t["critic.weight"] + self.w["critic.bias"])[0])
        return logits, value

    def predict_action(
        self,
        map_obs: np.ndarray,
        global_obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> int:
        mask = np.asarray(action_mask, dtype=bool).copy()
        if not np.any(mask):
            mask[24] = True
        logits, _ = self.forward_logits_and_value(map_obs, global_obs)
        temp = float(temperature)
        if temp <= 0.0:
            raise ValueError("temperature must be > 0")
        masked = np.where(mask, logits / temp, -1.0e9)
        if deterministic or temp <= 0.12:
            return int(np.argmax(masked))
        shifted = masked - float(np.max(masked))
        probs = np.exp(shifted)
        probs = np.where(mask, probs, 0.0)
        total = float(np.sum(probs))
        if not np.isfinite(total) or total <= 0.0:
            valid = np.flatnonzero(mask)
            return int(valid[0]) if len(valid) else 24
        probs /= total
        return int(np.random.choice(len(probs), p=probs))


def export_checkpoint_to_npz(
    pt_path: str | Path,
    npz_path: str | Path,
    *,
    profile_id: str,
    name: str,
    training_group: str,
    training_players: int,
    rating: float | None = None,
    rating_deviation: float | None = None,
    checkpoint_version: int = 0,
    dtype: str = "float16",
) -> dict[str, Any]:
    import torch

    payload = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    if payload.get("format") != "neuroplayer-ppo-v1":
        raise ValueError(f"Unsupported checkpoint format in {pt_path}")
    state_dict = payload["policy_state"]
    np_dtype = np.float16 if str(dtype).lower() == "float16" else np.float32

    meta = {
        "format": "neuroplayer-runtime-npz-v1",
        "profile_id": str(profile_id),
        "name": str(name),
        "training_group": str(training_group),
        "training_players": int(training_players),
        "checkpoint_version": int(checkpoint_version),
        "rating": (float(rating) if training_group == "1v1" and rating is not None else None),
        "rating_deviation": (float(rating_deviation) if training_group == "1v1" and rating_deviation is not None else None),
        "model_config": payload.get("model_config", {}),
    }
    arrays: dict[str, np.ndarray] = {
        "__meta_json__": np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
    }
    for key, tensor in state_dict.items():
        arr = tensor.detach().cpu().numpy()
        arrays[key] = arr.astype(np_dtype if arr.ndim >= 2 else np.float32)

    out_path = Path(npz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return {
        "agent_id": str(profile_id),
        "name": str(name),
        "training_group": str(training_group),
        "training_players": int(training_players),
        "checkpoint_version": int(checkpoint_version),
        "rating": meta["rating"],
        "rating_deviation": meta["rating_deviation"],
        "filename": out_path.name,
        "sha256": _sha256_file(out_path),
        "size_bytes": int(out_path.stat().st_size),
    }


def resolve_checkpoint_path(path: str, search_roots: list[Path]) -> Path | None:
    if not path:
        return None
    direct = Path(path)
    if direct.is_file():
        return direct
    normalized = str(path).replace("\\", "/")
    marker = "selfplay_pool/"
    rel_after_marker = (marker + normalized.split(marker, 1)[1]) if marker in normalized else normalized
    basename = Path(normalized).name
    for root in search_roots:
        for cand in (
            root / rel_after_marker,
            root / normalized,
            root / "checkpoints" / basename,
            root / basename,
        ):
            if cand.is_file():
                return cand
    return None


def _default_app_root() -> Path:
    if getattr(sys, "_MEIPASS", None):
        return Path(sys._MEIPASS).resolve()
    return PROJECT_ROOT


def encode_session_policy_observation(session, entity_kind: str, pos: tuple[int, int], faction: int) -> dict[str, np.ndarray]:
    f = int(faction)
    h = int(session.terrain.shape[0])
    spatial = np.zeros((MAP_CHANNELS, h, h), dtype=np.float32)

    pr, pc = int(pos[0]), int(pos[1])
    if 0 <= pr < h and 0 <= pc < h:
        spatial[0, pr, pc] = 1.0

    terrain = np.asarray(session.terrain, dtype=np.int32)
    territory = np.asarray(session.territory, dtype=np.int32)
    spatial[1] = (terrain == 0).astype(np.float32)

    for r in range(h):
        for c in range(h):
            spatial[2, r, c] = float(session._effective_tile_yield(r, c))
            if terrain[r, c] != 0:
                passable = 0
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < h and terrain[nr, nc] != 0:
                        passable += 1
                if passable <= 2:
                    spatial[3, r, c] = 1.0
                elif passable == 3:
                    spatial[3, r, c] = 0.4

    spatial[4] = (territory == f).astype(np.float32)
    spatial[5] = ((territory != 0) & (territory != f)).astype(np.float32)
    spatial[6] = (territory == 0).astype(np.float32)

    for fk, fd in session.factions.items():
        if not fd.get("alive"):
            continue
        cr, cc = fd["castle_pos"]
        c_norm = float(fd["castle_hp"]) / max(1.0, float(CASTLE_MAX_HP))
        if int(fk) == f:
            spatial[7, cr, cc] = c_norm
        else:
            spatial[8, cr, cc] = c_norm

    ally_fp = np.zeros((h, h), dtype=np.float32)
    enemy_fp = np.zeros((h, h), dtype=np.float32)
    own_structures = 0

    for st in session.structs.values():
        s_norm = float(st.hp) / 10.0
        if st.owner == f:
            own_structures += 1
            spatial[7, st.r, st.c] = s_norm
            if st.s_type == 1:
                spatial[18, st.r, st.c] = 1.0
            elif st.s_type == 2:
                spatial[19, st.r, st.c] = 1.0
        else:
            spatial[8, st.r, st.c] = s_norm
            if st.s_type == 1:
                spatial[20, st.r, st.c] = 1.0
            elif st.s_type == 2:
                spatial[21, st.r, st.c] = 1.0

        if st.s_type == 1:
            t_map = ally_fp if st.owner == f else enemy_fp
            for dr, dc in RELATIVE_OFFSETS:
                if abs(dr) + abs(dc) <= 2:
                    nr, nc = st.r + dr, st.c + dc
                    if 0 <= nr < h and 0 <= nc < h:
                        t_map[nr, nc] += float(st.dmg)

    type_to_ch = {"worker": 0, "warrior": 1, "archer": 2}
    for u in session.units.values():
        ch_off = type_to_ch.get(u.u_type, 1)
        u_norm = float(u.hp) / max(0.01, float(u.max_hp))
        if u.faction == f:
            spatial[9 + ch_off, u.r, u.c] = u_norm
        else:
            spatial[12 + ch_off, u.r, u.c] = u_norm
        t_map = ally_fp if u.faction == f else enemy_fp
        for dr, dc in RELATIVE_OFFSETS:
            if abs(dr) + abs(dc) <= u.atk_range:
                nr, nc = u.r + dr, u.c + dc
                if 0 <= nr < h and 0 <= nc < h:
                    t_map[nr, nc] += float(u.dmg)

    spatial[15] = np.clip(ally_fp / 10.0, 0.0, 1.0)
    spatial[16] = np.clip(enemy_fp / 10.0, 0.0, 1.0)

    my_fd = session.factions.get(f, {})
    my_gold = float(my_fd.get("gold", 0.0))
    spatial[17, :, :] = min(1.0, my_gold / max(1.0, float(MAX_GOLD)))

    def canonical_pos(world_pos: tuple[int, int]) -> tuple[int, int]:
        rr, cc = int(world_pos[0]), int(world_pos[1])
        if f == 2:
            return h - 1 - rr, h - 1 - cc
        if f == 3:
            return h - 1 - rr, cc
        if f == 4:
            return rr, h - 1 - cc
        return rr, cc

    enemy_factions = [int(fk) for fk in sorted(session.factions.keys()) if int(fk) != f]
    enemy_factions.sort(key=lambda ef: canonical_pos(session.factions[ef]["castle_pos"]))
    for slot, ef in enumerate(enemy_factions[:3]):
        spatial[22 + slot] = (territory == ef).astype(np.float32)
        efd = session.factions[ef]
        ecr, ecc = efd["castle_pos"]
        e_hp = float(efd["castle_hp"]) if efd.get("alive") else 0.0
        spatial[25 + slot, ecr, ecc] = e_hp / max(1.0, float(CASTLE_MAX_HP))
        enemy_units = np.zeros((h, h), dtype=np.float32)
        for u in session.units.values():
            if u.faction == ef:
                enemy_units[u.r, u.c] = float(u.hp) / max(0.01, float(u.max_hp))
        spatial[28 + slot] = enemy_units

    if f == 2:
        spatial = spatial[:, ::-1, ::-1].copy()
    elif f == 3:
        spatial = spatial[:, ::-1, :].copy()
    elif f == 4:
        spatial = spatial[:, :, ::-1].copy()

    global_obs = np.zeros(GLOBAL_FEATURES, dtype=np.float32)
    kind_to_idx = {"unit": 0, "tower": 1, "spawn": 2}
    global_obs[kind_to_idx.get(str(entity_kind), 2)] = 1.0

    u_sel = session.units.get((pr, pc)) if entity_kind == "unit" else None
    st_sel = session.structs.get((pr, pc)) if entity_kind == "tower" else None
    if u_sel is not None:
        global_obs[3 + type_to_ch.get(u_sel.u_type, 0)] = 1.0
        global_obs[6] = float(bool(u_sel.moved))
        global_obs[7] = float(bool(u_sel.attacked))
        global_obs[8] = float(bool(u_sel.ready))
        global_obs[9] = float(np.clip(float(u_sel.hp) / max(1.0, float(u_sel.max_hp)), 0.0, 1.0))
    elif st_sel is not None:
        global_obs[8] = float(bool(st_sel.ready))
        global_obs[9] = float(np.clip(float(st_sel.hp) / 10.0, 0.0, 1.0))
    else:
        global_obs[8] = 1.0

    tiles, gross_inc, units_count, upkeep, net_inc = session._compute_economy_for_faction(f)
    my_castle_hp = float(my_fd.get("castle_hp", 0.0)) if my_fd.get("alive") else 0.0
    alive_count = sum(1 for fd in session.factions.values() if fd.get("alive"))
    step_est = int(getattr(session, "decision_steps", session.turn * 6))

    global_obs[10] = float(np.clip(my_gold / max(1.0, float(MAX_GOLD)), 0.0, 1.0))
    global_obs[11] = float(np.clip(gross_inc / 20.0, -1.0, 1.0))
    global_obs[12] = float(np.clip(net_inc / 20.0, -1.0, 1.0))
    global_obs[13] = float(np.clip(upkeep / 20.0, 0.0, 1.0))
    global_obs[14] = float(np.clip(my_castle_hp / max(1.0, float(CASTLE_MAX_HP)), 0.0, 1.0))
    global_obs[15] = float(tiles / max(1, h * h))
    global_obs[16] = float(np.clip(units_count / 30.0, 0.0, 1.0))
    global_obs[17] = float(np.clip(own_structures / 20.0, 0.0, 1.0))
    global_obs[18] = float(np.clip(session.turn / max(1.0, float(MAX_STEPS)), 0.0, 1.0))
    global_obs[19] = float(np.clip(step_est / max(1.0, float(MAX_STEPS) * 20.0), 0.0, 1.0))
    global_obs[20] = float(session.max_players / 4.0)
    global_obs[21] = float(alive_count / 4.0)
    global_obs[22] = float(h / 64.0)
    global_obs[23] = float(h / 64.0)

    for slot, ef in enumerate(enemy_factions[:3]):
        offset = 24 + slot * 5
        e_tiles, e_inc, e_units, _, _ = session._compute_economy_for_faction(ef)
        efd = session.factions[ef]
        e_hp = float(efd["castle_hp"]) if efd.get("alive") else 0.0
        e_gold = float(efd.get("gold", 0.0)) if efd.get("alive") else 0.0
        global_obs[offset + 0] = float(np.clip(e_hp / max(1.0, float(CASTLE_MAX_HP)), 0.0, 1.0))
        global_obs[offset + 1] = float(np.clip(e_gold / max(1.0, float(MAX_GOLD)), 0.0, 1.0))
        global_obs[offset + 2] = float(np.clip(e_inc / 20.0, -1.0, 1.0))
        global_obs[offset + 3] = float(e_tiles / max(1, h * h))
        global_obs[offset + 4] = float(np.clip(e_units / 30.0, 0.0, 1.0))

    cr_can, cc_can = canonical_pos((pr, pc))
    global_obs[39] = float(np.clip(cr_can / max(1, h - 1), 0.0, 1.0))
    global_obs[40] = float(np.clip(cc_can / max(1, h - 1), 0.0, 1.0))
    return {"map": spatial, "global": global_obs}


def map_player_rating_to_elo(player_rating: float) -> float:
    val = float(player_rating)
    if val >= 400.0:
        return val
    return round(1000.0 + (val - 10.0) * 5.0, 2)


class NeuroplayerPoolRuntime:
    def __init__(
        self,
        registry_dir: str | Path | None = None,
        bundled_dir: str | Path | None = None,
        hub_cache_dir: str | Path | None = None,
        max_cache_size: int = 8,
    ):
        app_root = _default_app_root()
        self.project_root = app_root
        self.registry_dir = Path(registry_dir) if registry_dir is not None else Path(NEUROPLAYER_DIR)
        self.bundled_dir = Path(bundled_dir) if bundled_dir is not None else (app_root / "bundled_neuroplayers")
        self.hub_cache_dir = Path(hub_cache_dir) if hub_cache_dir is not None else Path(MODELS_CACHE_DIR)
        self.max_cache_size = max(2, int(max_cache_size))
        self._cache: "OrderedDict[tuple[str, int, int, int], Any]" = OrderedDict()
        self._lock = threading.RLock()
        self._torch_available: bool | None = None

    def clear_cache(self):
        with self._lock:
            self._cache.clear()

    def has_torch(self) -> bool:
        if self._torch_available is None:
            try:
                import torch  # noqa: F401
                self._torch_available = True
            except Exception:
                self._torch_available = False
        return bool(self._torch_available)

    def _load_manifest_dir_entries(self, directory: Path, group: str, source_name: str) -> list[dict[str, Any]]:
        manifest_path = directory / "runtime_manifest.json"
        if not manifest_path.is_file():
            return []
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        entries = []
        for item in data.get("agents", []):
            if item.get("training_group") != group:
                continue
            fname = Path(str(item.get("filename", ""))).name
            weight_path = directory / fname
            if not fname or not weight_path.is_file():
                continue
            entries.append({
                "agent_id": str(item["agent_id"]),
                "name": str(item.get("name", item["agent_id"])),
                "label": f"NP: {item.get('name', item['agent_id'])}",
                "training_group": group,
                "training_players": 2 if group == "1v1" else 4,
                "rating": (float(item["rating"]) if group == "1v1" and item.get("rating") is not None else None),
                "rating_deviation": (float(item["rating_deviation"]) if group == "1v1" and item.get("rating_deviation") is not None else None),
                "weight_path": str(weight_path),
                "weight_format": "npz",
                "origin": "neuroplayer",
                "source": source_name,
                "checkpoint_version": int(item.get("checkpoint_version", 0)),
            })
        return entries

    def _load_registry_entries(self, group: str) -> list[dict[str, Any]]:
        reg_file = self.registry_dir / "registry.json"
        if not reg_file.is_file():
            return []
        try:
            registry = NeuroplayerRegistry(str(self.registry_dir))
            agents = registry.list_agents(active_only=True, sort_by_rating=True)
        except Exception:
            return []

        search_roots = [
            self.project_root,
            Path.cwd(),
            self.registry_dir,
            self.registry_dir.parent.parent,
        ]
        entries = []
        for prof in agents:
            if prof.get("training_group") != group:
                continue
            agent_id = str(prof["agent_id"])
            npz_candidate = self.registry_dir / "runtime_weights" / f"{agent_id}.npz"
            if npz_candidate.is_file():
                entries.append({
                    "agent_id": agent_id,
                    "name": str(prof.get("name", agent_id)),
                    "label": f"NP: {prof.get('name', agent_id)}",
                    "training_group": group,
                    "training_players": 2 if group == "1v1" else 4,
                    "rating": (float(prof.get("rating") or 1200.0) if group == "1v1" else None),
                    "rating_deviation": (float(prof.get("rating_deviation") or 350.0) if group == "1v1" else None),
                    "weight_path": str(npz_candidate),
                    "weight_format": "npz",
                    "origin": "neuroplayer",
                    "source": "registry",
                    "checkpoint_version": int(prof.get("checkpoint_version", 0)),
                })
                continue

            if not self.has_torch():
                continue
            ckpt = registry.resolve_checkpoint_path(prof.get("checkpoint")) or resolve_checkpoint_path(str(prof.get("checkpoint", "")), search_roots)
            if ckpt is None:
                continue
            entries.append({
                "agent_id": agent_id,
                "name": str(prof.get("name", agent_id)),
                "label": f"NP: {prof.get('name', agent_id)}",
                "training_group": group,
                "training_players": 2 if group == "1v1" else 4,
                "rating": (float(prof.get("rating") or 1200.0) if group == "1v1" else None),
                "rating_deviation": (float(prof.get("rating_deviation") or 350.0) if group == "1v1" else None),
                "weight_path": str(ckpt),
                "weight_format": "pt",
                "origin": "neuroplayer",
                "source": "registry",
                "checkpoint_version": int(prof.get("checkpoint_version", 0)),
            })
        return entries

    def list_profiles(self, num_players: int) -> list[dict[str, Any]]:
        players = 4 if int(num_players) == 4 else 2
        group = "4p" if players == 4 else "1v1"
        by_id: dict[str, dict[str, Any]] = {}

        def _merge(items: list[dict[str, Any]]):
            for item in items:
                aid = item["agent_id"]
                prev = by_id.get(aid)
                if prev is None or int(item.get("checkpoint_version", 0)) >= int(prev.get("checkpoint_version", 0)):
                    by_id[aid] = item

        _merge(self._load_manifest_dir_entries(self.bundled_dir, group, "bundled"))
        _merge(self._load_registry_entries(group))
        _merge(self._load_manifest_dir_entries(self.hub_cache_dir, group, "hub_cache"))

        profiles = list(by_id.values())
        if group == "1v1":
            profiles.sort(key=lambda x: (-float(x.get("rating") or 1200.0), x["name"]))
        else:
            profiles.sort(key=lambda x: (-int(x.get("checkpoint_version", 0)), x["name"]))
        return profiles

    def get_summary(self) -> dict[str, Any]:
        p2 = self.list_profiles(2)
        p4 = self.list_profiles(4)
        formats = sorted({p["weight_format"] for p in (p2 + p4)})
        sources = sorted({p["source"] for p in (p2 + p4)})
        return {
            "count_1v1": len(p2),
            "count_4p": len(p4),
            "available_1v1": len(p2) > 0,
            "available_4p": len(p4) > 0,
            "formats": formats,
            "sources": sources,
            "torch_available": self.has_torch(),
            "profiles_1v1": [{"agent_id": p["agent_id"], "name": p["name"], "rating": p["rating"], "version": p["checkpoint_version"]} for p in p2[:30]],
            "profiles_4p": [{"agent_id": p["agent_id"], "name": p["name"], "version": p["checkpoint_version"]} for p in p4[:20]],
        }

    def select_opponent(
        self,
        num_players: int,
        player_rating: float = 10.0,
        exclude_ids: set[str] | None = None,
        preferred_agent_id: str | None = None,
        rng: random.Random | None = None,
    ) -> dict[str, Any] | None:
        players = 4 if int(num_players) == 4 else 2
        excluded = set(exclude_ids or set())
        profiles = [p for p in self.list_profiles(players) if p["agent_id"] not in excluded]
        if not profiles:
            return None
        if preferred_agent_id:
            for p in profiles:
                if p["agent_id"] == preferred_agent_id:
                    return dict(p)
        gen = rng or random.Random()
        if players == 2:
            elo = map_player_rating_to_elo(player_rating)
            chosen = choose_dda_opponent(profiles, human_rating=elo, human_rd=180.0)
            return dict(chosen) if chosen else dict(gen.choice(profiles))
        return dict(gen.choice(profiles))

    def get_agent(self, entry: dict[str, Any], num_players: int):
        if not entry or entry.get("origin") != "neuroplayer":
            return None
        weight_path = entry.get("weight_path")
        if not weight_path:
            return None
        path_obj = Path(weight_path)
        if not path_obj.is_file():
            return None
        players = 4 if int(num_players) == 4 else 2
        stat = path_obj.stat()
        key = (str(path_obj.resolve()), players, stat.st_mtime_ns, stat.st_size)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            fmt = str(entry.get("weight_format") or path_obj.suffix.lstrip(".")).lower()
            if fmt == "npz":
                agent = NumpyNeuroplayerAgent.from_npz(path_obj, expected_num_players=players)
            else:
                from neuroplayer_model import NeuroplayerAgent
                agent = NeuroplayerAgent.from_checkpoint(str(path_obj), device="cpu", expected_num_players=players)
            self._cache[key] = agent
            while len(self._cache) > self.max_cache_size:
                self._cache.popitem(last=False)
            return agent

    def record_1v1_match_if_writable(
        self,
        agent_ids: list[str],
        winner_id: str,
        game_length: int,
        action_counts: dict[str, list[int]] | None = None,
    ) -> dict[str, Any] | None:
        if len(agent_ids) != 2:
            return None
        reg_file = self.registry_dir / "registry.json"
        if not reg_file.is_file():
            return None
        try:
            registry = NeuroplayerRegistry(str(self.registry_dir))
            if any(registry.get_agent(aid) is None for aid in agent_ids):
                return None
            return registry.record_match(
                agent_ids=agent_ids,
                winner_id=winner_id,
                game_length=int(game_length),
                action_counts=action_counts,
            )
        except Exception:
            return None


GLOBAL_NEUROPLAYER_RUNTIME = NeuroplayerPoolRuntime()
