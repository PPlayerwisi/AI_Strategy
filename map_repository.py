"""Immutable, pre-generated map bank used by training and evaluation.

Seeds are generation-time provenance only. They are never included in the
policy observation and are not available to the agent at decision time.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import random
import time
import uuid
from typing import Any

import numpy as np

from atomic_io import atomic_write_json, replace_with_retry
from file_lock import interprocess_lock
from game_config import MAP_REPOSITORY_DIR
from map_passability import validate_map_passability


class DuplicateTerrainError(ValueError):
    """The same terrain already exists in a different split (train/eval leakage)."""


class MapRepository:
    SPLITS = {"train", "validation", "evaluation", "challenge"}

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root if root is not None else MAP_REPOSITORY_DIR)
        self.manifest_path = self.root / "manifest.json"
        self.lock_path = self.root / ".manifest.lock"
        self._records: list[dict[str, Any]] | None = None
        self._cache_sig = None
        self._cache_records: list[dict[str, Any]] = []
        self._cache_index: dict[str, dict[str, Any]] = {}
        self.root.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if not self.manifest_path.exists():
                self._save_manifest({"format_version": 1, "maps": []})

    def _locked(self):
        """Cross-process lock for manifest read-modify-write cycles."""
        return interprocess_lock(self.lock_path, 60.0)

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"format_version": 1, "maps": []}
        try:
            with self.manifest_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot safely read map manifest '{self.manifest_path}': {exc}") from exc
        data.setdefault("maps", [])
        return data

    def _save_manifest(self, data: dict[str, Any]):
        self.root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.manifest_path, data, ensure_ascii=False, indent=2, attempts=60)
        self._records = None

    @staticmethod
    def _validate_terrain(terrain: np.ndarray) -> np.ndarray:
        arr = np.asarray(terrain, dtype=np.int8)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("Maps must be square 2D terrain arrays")
        if arr.shape[0] < 10 or arr.shape[0] > 64:
            raise ValueError("Supported board size is 10..64")
        if np.any((arr < 0) | (arr > 3)):
            raise ValueError("Terrain codes must be in range 0..3")
        return arr

    @staticmethod
    def validate_passability(terrain: np.ndarray, num_players: int) -> tuple[bool, str]:
        players = int(num_players)
        if players not in (2, 4):
            return False, f"num_players must be 2 or 4, got {num_players}"
        active = (1, 2, 3, 4) if players == 4 else (1, 2)
        return validate_map_passability(terrain, active_factions=active)

    def audit_passability(self, split: str | None = None, num_players: int | None = None) -> dict[str, Any]:
        checked = 0
        failed: list[dict[str, Any]] = []
        for rec in self.list_maps(split=split, num_players=num_players):
            _, terrain = self.load_map(rec["map_id"])
            checked += 1
            ok, reason = self.validate_passability(terrain, int(rec.get("num_players", 2)))
            if not ok:
                failed.append({"map_id": rec["map_id"], "split": rec.get("split"), "num_players": rec.get("num_players"), "reason": reason})
        return {"checked": checked, "passed": checked - len(failed), "failed": failed}

    def add_map(
        self,
        terrain: np.ndarray,
        split: str,
        num_players: int,
        source_seed: int | None = None,
        tags: list[str] | None = None,
        map_id: str | None = None,
        require_passable: bool = False,
    ) -> dict[str, Any]:
        if split not in self.SPLITS:
            raise ValueError(f"split must be one of {sorted(self.SPLITS)}")
        if int(num_players) not in (2, 4):
            raise ValueError(f"num_players must be 2 or 4, got {num_players}")
        arr = self._validate_terrain(terrain)
        players = int(num_players)
        if require_passable:
            ok, reason = self.validate_passability(arr, players)
            if not ok:
                raise ValueError(f"Map failed passability check: {reason}")
        map_id = map_id or f"map_{uuid.uuid4().hex[:12]}"
        digest = hashlib.sha256(arr.tobytes()).hexdigest()
        with self._locked():
            data = self._load_manifest()
            existing_record = next((m for m in data.get("maps", []) if m.get("map_id") == map_id), None)
            if existing_record is not None:
                if existing_record.get("sha256") != digest or existing_record.get("split") != split:
                    raise ValueError(f"Map assets are immutable; map_id already exists with different content: {map_id}")
                # Idempotent import of an identical map; do not reset its statistics.
                return dict(existing_record)
            leaked = next(
                (m for m in data.get("maps", [])
                 if m.get("sha256") == digest and m.get("split") != split
                 and int(m.get("num_players", 2)) == players),
                None,
            )
            if leaked is not None:
                raise DuplicateTerrainError(
                    f"Terrain already exists in split '{leaked.get('split')}' as {leaked.get('map_id')}; "
                    f"refusing to add it to '{split}' (would leak between train/evaluation banks)."
                )
            folder = self.root / split
            folder.mkdir(parents=True, exist_ok=True)
            filename = f"{map_id}.npz"
            path = folder / filename
            tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.npz.tmp")
            try:
                with tmp_path.open("wb") as fh:
                    np.savez_compressed(fh, terrain=arr)
                    fh.flush()
                    os.fsync(fh.fileno())
                replace_with_retry(tmp_path, path, attempts=40)
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            record = {
                "map_id": map_id,
                "split": split,
                "filename": str(Path(split) / filename),
                "height": int(arr.shape[0]),
                "width": int(arr.shape[1]),
                "num_players": players,
                "source_seed": int(source_seed) if source_seed is not None else None,
                "sha256": digest,
                "tags": list(tags or []),
                "difficulty_rating": 1500.0,
                "games": 0,
                "agent_win_rate": None,
                "created_at": int(time.time()),
            }
            data["maps"] = [m for m in data["maps"] if m.get("map_id") != map_id] + [record]
            self._save_manifest(data)
            return dict(record)

    def _cached_records(self) -> list[dict[str, Any]]:
        """Read-only view of the manifest, re-parsed only when the file changed.

        Training calls list_maps/load_map on every episode; re-reading and
        re-parsing the whole manifest each time was pure overhead. Writers
        (add_map, record_evaluation) always use _load_manifest() directly.
        """
        try:
            st = self.manifest_path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        if sig is None or sig != self._cache_sig:
            records = self._load_manifest().get("maps", [])
            self._cache_records = records
            self._cache_index = {str(r.get("map_id")): r for r in records}
            self._cache_sig = sig
        return self._cache_records

    def list_maps(self, split: str | None = None, num_players: int | None = None) -> list[dict[str, Any]]:
        result = []
        for rec in self._cached_records():
            if split and rec.get("split") != split:
                continue
            if num_players and int(rec.get("num_players", 2)) != int(num_players):
                continue
            relative = Path(str(rec.get("filename", "")).replace("\\", "/"))
            if not (self.root / relative).is_file():
                continue
            result.append(dict(rec))
        return result

    def load_map(self, map_id: str) -> tuple[dict[str, Any], np.ndarray]:
        self._cached_records()
        rec = self._cache_index.get(str(map_id))
        if rec is not None:
            relative = Path(str(rec["filename"]).replace("\\", "/"))
            if (self.root / relative).is_file():
                with np.load(self.root / relative) as data:
                    terrain = self._validate_terrain(data["terrain"])
                digest = hashlib.sha256(terrain.tobytes()).hexdigest()
                if digest != rec.get("sha256"):
                    raise ValueError(f"Map integrity check failed: {map_id}")
                return dict(rec), terrain.copy()
        raise KeyError(f"Unknown or missing map: {map_id}")

    def sample(
        self,
        split: str = "train",
        num_players: int = 2,
        rng: random.Random | None = None,
        difficulty_focus: float = 0.0,
        minimum_difficulty_games: int = 8,
    ):
        rng = rng or random.Random()
        records = self.list_maps(split=split, num_players=num_players)
        if not records:
            raise RuntimeError(
                f"No pre-generated {split} maps for {num_players} players in {self.root}. "
                "Generate the map bank before starting training."
            )
        # First balance board sizes so a heavily populated size bucket does not
        # dominate the distribution. Then optionally apply a *mild* curriculum
        # bias toward maps the current population has found difficult.
        groups: dict[int, list[dict[str, Any]]] = {}
        for rec in records:
            groups.setdefault(int(rec["height"]), []).append(rec)
        size = rng.choice(sorted(groups))
        candidates = groups[size]
        focus = max(0.0, min(1.0, float(difficulty_focus)))
        if focus > 0.0:
            weights = []
            for rec in candidates:
                games = int(rec.get("games", 0))
                rating = float(rec.get("difficulty_rating", 1500.0))
                # Shrink uncertain map scores toward neutral until enough
                # outcomes have accumulated. This rating describes difficulty
                # for the current population, not an intrinsic property.
                confidence = min(1.0, games / max(1, int(minimum_difficulty_games)))
                adjusted = 1500.0 + (rating - 1500.0) * confidence
                exponent = max(-1.0, min(1.0, (adjusted - 1500.0) / 350.0))
                weights.append(float(np.exp(focus * exponent)))
            rec = rng.choices(candidates, weights=weights, k=1)[0]
        else:
            rec = rng.choice(candidates)
        full_record, terrain = self.load_map(rec["map_id"])
        return full_record, terrain

    def record_evaluation(self, map_id: str, score: float, games: int = 1):
        """Maintain a bounded map-difficulty signal from evaluation outcomes.

        score is the evaluated side's result in [0, 1]. Difficulty is not used
        as an observation; it is only used to balance test-map sampling.
        """
        with self._locked():
            data = self._load_manifest()
            for rec in data["maps"]:
                if rec.get("map_id") != map_id:
                    continue
                old_games = int(rec.get("games", 0))
                old_score = rec.get("agent_win_rate")
                prior = 0.5 if old_score is None else float(old_score)
                new_games = old_games + max(1, int(games))
                new_score = (prior * old_games + float(np.clip(score, 0.0, 1.0)) * max(1, int(games))) / new_games
                rec["games"] = new_games
                rec["agent_win_rate"] = round(new_score, 4)
                # Higher difficulty means the reference agent performs worse.
                # This is a descriptive map statistic, never an agent observation.
                rec["difficulty_rating"] = round(1500.0 + (0.5 - new_score) * 400.0, 2)
                self._save_manifest(data)
                break

    def generate_from_environment(
        self,
        env_factory,
        count: int,
        split: str,
        num_players: int = 2,
        board_sizes: tuple[int, ...] = (14, 18, 22, 26),
        start_seed: int = 10000,
    ) -> list[dict[str, Any]]:
        """Generate and persist map assets offline before training starts."""
        if split not in self.SPLITS:
            raise ValueError(f"split must be one of {sorted(self.SPLITS)}")
        output = []
        sizes = tuple(int(x) for x in board_sizes)
        if not sizes or any(x < 10 or x > 64 for x in sizes):
            raise ValueError("board_sizes must contain values between 10 and 64")
        for idx in range(int(count)):
            size = sizes[idx % len(sizes)]
            seed = int(start_seed) + idx
            env = env_factory(grid_size=size, num_players=num_players)
            try:
                env.reset(seed=seed)
                terrain = np.asarray(env.terrain, dtype=np.int8).copy()
            finally:
                close = getattr(env, "close", None)
                if callable(close):
                    close()
            try:
                record = self.add_map(
                    terrain=terrain,
                    split=split,
                    num_players=num_players,
                    source_seed=seed,
                    tags=[f"size:{size}", f"players:{num_players}"],
                    map_id=f"{split}_{num_players}p_{size}_{seed}",
                    require_passable=True,
                )
            except DuplicateTerrainError as exc:
                print(f"Skipped seed {seed}: {exc}", flush=True)
                continue
            output.append(record)
        return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Offline pre-generation of reusable maps")
    parser.add_argument("--split", choices=sorted(MapRepository.SPLITS), default="train")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--players", type=int, choices=(2, 4), default=2)
    parser.add_argument("--sizes", type=int, nargs="+", default=[14, 18, 22, 26])
    parser.add_argument("--start-seed", type=int, default=10000)
    parser.add_argument("--root", default=MAP_REPOSITORY_DIR)
    args = parser.parse_args()

    from microrts_env import MicroRTSEnv
    repo = MapRepository(args.root)
    records = repo.generate_from_environment(
        lambda **kwargs: MicroRTSEnv(mode="manual_p2", record_telemetry=False, lang="en", **kwargs),
        count=args.count,
        split=args.split,
        num_players=args.players,
        board_sizes=tuple(args.sizes),
        start_seed=args.start_seed,
    )
    print(f"Generated {len(records)} maps in split '{args.split}' at {repo.root}")
