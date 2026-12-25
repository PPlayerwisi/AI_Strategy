from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import json
import os
import random
import threading
import time
import uuid
from typing import Any

from atomic_io import atomic_write_json
from file_lock import interprocess_lock, thread_lock_for
from game_config import NEUROPLAYER_DIR, PROJECT_ROOT


class NeuroplayerRegistry:
    FORMAT_VERSION = 1
    _path_locks_guard = threading.Lock()
    _path_locks: dict[str, threading.RLock] = {}

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root if root is not None else NEUROPLAYER_DIR)
        self.checkpoint_dir = self.root / "checkpoints"
        self.registry_path = self.root / "registry.json"
        self.lock_path = self.root / ".registry.lock"
        self._thread_lock = thread_lock_for(self.lock_path)
        self.lock_timeout_seconds = 60.0
        self.root.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if not self.registry_path.exists():
                self._save({"format_version": self.FORMAT_VERSION, "agents": [], "matches": []})
            else:
                data = self._load()
                changed = False
                for agent in data.get("agents", []):
                    if agent.get("training_group") == "4p":
                        if agent.get("rating") is not None or agent.get("rating_deviation") is not None:
                            agent["rating"] = None
                            agent["rating_deviation"] = None
                            changed = True
                    elif agent.get("training_group") == "1v1":
                        if agent.get("rating") is None:
                            agent["rating"] = 1200.0
                            changed = True
                        if agent.get("rating_deviation") is None:
                            agent["rating_deviation"] = 350.0
                            changed = True
                    if self._normalize_agent_paths_inplace(agent):
                        changed = True
                if changed:
                    self._save(data)

    @staticmethod
    def is_absolute_path_str(path: str | Path | None) -> bool:
        raw = str(path or "").strip()
        if not raw:
            return False
        if raw.startswith(("/", "\\")):
            return True
        return len(raw) >= 3 and raw[1] == ":" and raw[2] in ("/", "\\")

    def normalize_checkpoint_path(self, path: str | Path | None) -> str:
        raw = str(path or "").strip()
        if not raw:
            return ""
        posix = raw.replace("\\", "/")
        marker = "selfplay_pool/"
        if marker in posix:
            return marker + posix.split(marker, 1)[1].lstrip("/")
        try:
            resolved_path = Path(raw).resolve()
            resolved_project = PROJECT_ROOT.resolve()
            if resolved_path.is_relative_to(resolved_project):
                return resolved_path.relative_to(resolved_project).as_posix()
        except (OSError, ValueError):
            pass
        return posix

    def resolve_checkpoint_path(self, path: str | Path | None) -> Path | None:
        raw = str(path or "").strip()
        if not raw:
            return None
        posix = raw.replace("\\", "/")
        for direct in (Path(raw), Path(posix)):
            if direct.is_file():
                return direct
        marker = "selfplay_pool/"
        rel_candidates = [posix]
        if marker in posix:
            rel_candidates.insert(0, marker + posix.split(marker, 1)[1].lstrip("/"))
        basename = Path(posix).name
        for base in (self.root.resolve().parent.parent, self.root.resolve(), PROJECT_ROOT.resolve(), Path.cwd()):
            for rel in rel_candidates:
                if self.is_absolute_path_str(rel):
                    continue
                cand = base / rel
                if cand.is_file():
                    return cand
        local_ckpt = self.checkpoint_dir / basename
        if basename and local_ckpt.is_file():
            return local_ckpt
        return None

    def _normalize_agent_paths_inplace(self, agent: dict[str, Any]) -> bool:
        changed = False
        if agent.get("checkpoint"):
            norm = self.normalize_checkpoint_path(agent["checkpoint"])
            if norm != agent["checkpoint"]:
                agent["checkpoint"] = norm
                changed = True
        if isinstance(agent.get("checkpoint_history"), list):
            new_hist = [self.normalize_checkpoint_path(p) for p in agent["checkpoint_history"]]
            if new_hist != agent["checkpoint_history"]:
                agent["checkpoint_history"] = new_hist
                changed = True
        if isinstance(agent.get("candidate_history"), list):
            for entry in agent["candidate_history"]:
                if isinstance(entry, dict) and entry.get("checkpoint"):
                    norm = self.normalize_checkpoint_path(entry["checkpoint"])
                    if norm != entry["checkpoint"]:
                        entry["checkpoint"] = norm
                        changed = True
        if isinstance(agent.get("lineage_events"), list):
            for event in agent["lineage_events"]:
                if not isinstance(event, dict):
                    continue
                for key in ("checkpoint", "donor_checkpoint"):
                    if event.get(key):
                        norm = self.normalize_checkpoint_path(event[key])
                        if norm != event[key]:
                            event[key] = norm
                            changed = True
        return changed

    @contextmanager
    def _locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with interprocess_lock(self.lock_path, self.lock_timeout_seconds):
            yield

    def _load(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"format_version": self.FORMAT_VERSION, "agents": [], "matches": []}
        try:
            with self.registry_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Cannot safely read neuroplayer registry '{self.registry_path}': {exc}. "
                "Close duplicate trainer/dashboard processes and make a backup before repair."
            ) from exc
        if not isinstance(data, dict) or not isinstance(data.get("agents", []), list):
            raise RuntimeError(f"Registry has an invalid structure: {self.registry_path}")
        data.setdefault("format_version", self.FORMAT_VERSION)
        data.setdefault("agents", [])
        data.setdefault("matches", [])
        return data

    def _save(self, data: dict[str, Any]):
        self.root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.registry_path, data, ensure_ascii=False, indent=2, attempts=60)

    def list_agents(self, active_only: bool = False, sort_by_rating: bool = True) -> list[dict[str, Any]]:
        data = self._load()
        agents = [dict(a) for a in data["agents"]]
        if active_only:
            agents = [a for a in agents if a.get("status", "active") == "active"]
        if sort_by_rating:
            def _order(agent):
                created = int(agent.get("created_at", 0) or 0)
                if agent.get("training_group") == "1v1":
                    return (0, -float(agent.get("rating") or 1200.0), -created)
                if agent.get("training_group") == "4p":
                    games = max(0, int(agent.get("games", 0) or 0))
                    wins = max(0, int(agent.get("wins", 0) or 0))
                    win_rate = wins / games if games else -1.0
                    return (1, -win_rate, -games,
                            -int(agent.get("training_updates", 0) or 0), -created)
                return (2, 0.0, 0, 0, -created)
            agents.sort(key=_order)
        return agents

    def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        for agent in self.list_agents(sort_by_rating=False):
            if agent.get("agent_id") == agent_id:
                return agent
        return None

    def add_agent(
        self,
        name: str,
        checkpoint: str,
        rating: float = 1200.0,
        parent_id: str | None = None,
        style_tags: list[str] | None = None,
        status: str = "active",
        training_group: str | None = None,
        training_players: int | None = None,
    ) -> dict[str, Any]:
        if training_group not in {None, "1v1", "4p"}:
            raise ValueError("training_group must be '1v1', '4p', or None")
        expected_players = {"1v1": 2, "4p": 4}.get(training_group)
        if training_players is not None and int(training_players) != expected_players:
            raise ValueError("training_players does not match training_group")
        if training_players is None:
            training_players = expected_players
        now = int(time.time())
        agent = {
            "agent_id": f"np_{uuid.uuid4().hex[:12]}",
            "name": str(name),
            "checkpoint": self.normalize_checkpoint_path(checkpoint),
            "rating": float(rating) if training_group in {None, "1v1"} else None,
            "rating_deviation": 350.0 if training_group in {None, "1v1"} else None,
            "games": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "status": status,
            "parent_id": parent_id,
            "style_tags": list(style_tags or []),
            "training_group": training_group,
            "training_players": training_players,
            "created_at": now,
            "updated_at": now,
            "checkpoint_version": 0,
            "training_updates": 0,
            "last_trained_at": None,
            "map_stats": {},
            "opponent_stats": {},
            "strategy_metrics": {
                "action_histogram": [0] * 30,
                "action_entropy": 0.0,
                "unique_actions_observed": 0,
                "normalized_action_entropy": 0.0,
                "mean_game_length": 0.0,
            },
        }
        with self._locked():
            data = self._load()
            if any(a.get("agent_id") == agent["agent_id"] for a in data["agents"]):
                raise RuntimeError("Unexpected duplicate neuroplayer id")
            data["agents"].append(agent)
            self._save(data)
        return dict(agent)

    def upsert_synced_agent(
        self,
        *,
        agent_id: str,
        name: str,
        checkpoint: str,
        training_group: str,
        training_players: int | None = None,
        checkpoint_version: int = 0,
        rating: float | None = None,
        rating_deviation: float | None = None,
        hub_sha256: str | None = None,
    ) -> dict[str, Any]:
        if training_group not in {"1v1", "4p"}:
            raise ValueError("training_group must be '1v1' or '4p'")
        expected_players = {"1v1": 2, "4p": 4}[training_group]
        if training_players is not None and int(training_players) != expected_players:
            raise ValueError("training_players does not match training_group")
        now = int(time.time())
        norm_ckpt = self.normalize_checkpoint_path(checkpoint)
        with self._locked():
            data = self._load()
            for agent in data["agents"]:
                if agent.get("agent_id") == agent_id:
                    agent["name"] = str(name)
                    agent["checkpoint"] = norm_ckpt
                    agent["checkpoint_version"] = max(
                        int(agent.get("checkpoint_version", 0) or 0),
                        int(checkpoint_version),
                    )
                    if not agent.get("training_group"):
                        agent["training_group"] = training_group
                        agent["training_players"] = expected_players
                    if agent.get("training_group") == "4p":
                        agent["rating"] = None
                        agent["rating_deviation"] = None
                    elif agent.get("training_group") == "1v1":
                        if rating is not None:
                            agent["rating"] = float(rating)
                        elif agent.get("rating") is None:
                            agent["rating"] = 1200.0
                        if rating_deviation is not None:
                            agent["rating_deviation"] = float(rating_deviation)
                        elif agent.get("rating_deviation") is None:
                            agent["rating_deviation"] = 350.0
                    if hub_sha256:
                        agent["hub_sha256"] = str(hub_sha256)
                    if not agent.get("status"):
                        agent["status"] = "active"
                    self._normalize_agent_paths_inplace(agent)
                    agent["updated_at"] = now
                    self._save(data)
                    return dict(agent)

            agent = {
                "agent_id": str(agent_id),
                "name": str(name),
                "checkpoint": norm_ckpt,
                "rating": (float(rating) if rating is not None else 1200.0) if training_group == "1v1" else None,
                "rating_deviation": (float(rating_deviation) if rating_deviation is not None else 350.0) if training_group == "1v1" else None,
                "games": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "status": "active",
                "parent_id": None,
                "style_tags": [],
                "training_group": training_group,
                "training_players": expected_players,
                "created_at": now,
                "updated_at": now,
                "checkpoint_version": int(checkpoint_version),
                "training_updates": 0,
                "last_trained_at": None,
                "map_stats": {},
                "opponent_stats": {},
                "strategy_metrics": {
                    "action_histogram": [0] * 30,
                    "action_entropy": 0.0,
                    "unique_actions_observed": 0,
                    "normalized_action_entropy": 0.0,
                    "mean_game_length": 0.0,
                },
            }
            if hub_sha256:
                agent["hub_sha256"] = str(hub_sha256)
            data["agents"].append(agent)
            self._save(data)
            return dict(agent)

    def update_agent(self, agent_id: str, **changes) -> dict[str, Any]:
        with self._locked():
            data = self._load()
            for agent in data["agents"]:
                if agent.get("agent_id") == agent_id:
                    if "training_group" in changes or "training_players" in changes:
                        current_group = agent.get("training_group")
                        requested_group = changes.get("training_group", current_group)
                        requested_players = changes.get("training_players", {"1v1": 2, "4p": 4, None: None}.get(requested_group))
                        if requested_players is None and requested_group in {"1v1", "4p"}:
                            requested_players = {"1v1": 2, "4p": 4}[requested_group]
                            changes["training_players"] = requested_players
                        if requested_group not in {None, "1v1", "4p"}:
                            raise ValueError("training_group must be '1v1', '4p', or None")
                        expected_players = {"1v1": 2, "4p": 4}.get(requested_group)
                        if requested_players is not None and int(requested_players) != expected_players:
                            raise ValueError("training_players does not match training_group")
                        has_training_history = (
                            int(agent.get("training_updates", 0) or 0) > 0
                            or int(agent.get("games", 0) or 0) > 0
                            or int(agent.get("checkpoint_version", 0) or 0) > 0
                            or int(agent.get("candidate_version", 0) or 0) > 0
                        )
                        if has_training_history and current_group and requested_group != current_group:
                            raise ValueError(
                                f"Training mode is locked for {agent.get('name', agent_id)}: "
                                f"{current_group} cannot be changed to {requested_group}."
                            )
                    agent.update(changes)
                    self._normalize_agent_paths_inplace(agent)
                    if agent.get("training_group") == "4p":
                        agent["rating"] = None
                        agent["rating_deviation"] = None
                    elif agent.get("training_group") == "1v1":
                        if agent.get("rating") is None:
                            agent["rating"] = 1200.0
                        if agent.get("rating_deviation") is None:
                            agent["rating_deviation"] = 350.0
                    agent["updated_at"] = int(time.time())
                    self._save(data)
                    return dict(agent)
        raise KeyError(f"Unknown neuroplayer: {agent_id}")

    @staticmethod
    def expected_score(rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((float(rating_b) - float(rating_a)) / 400.0))

    @staticmethod
    def _update_pair(a: dict, b: dict, score_a: float, k_scale: float = 1.0):
        if a.get("training_group") != "1v1" or b.get("training_group") != "1v1":
            raise ValueError("Research Elo updates are restricted to 1v1 neuroplayers.")
        ra = float(a.get("rating") or 1200.0)
        rb = float(b.get("rating") or 1200.0)
        rda = float(a.get("rating_deviation") or 350.0)
        rdb = float(b.get("rating_deviation") or 350.0)
        expected = NeuroplayerRegistry.expected_score(ra, rb)
        k_a = max(8.0, min(40.0, rda / 9.0)) * float(k_scale)
        k_b = max(8.0, min(40.0, rdb / 9.0)) * float(k_scale)
        delta = score_a - expected
        a["rating"] = round(ra + k_a * delta, 2)
        b["rating"] = round(rb - k_b * delta, 2)
        a["rating_deviation"] = max(60.0, rda * 0.985)
        b["rating_deviation"] = max(60.0, rdb * 0.985)

    def record_match(
        self,
        agent_ids: list[str],
        winner_id: str | None,
        map_id: str | None = None,
        game_length: int | None = None,
        action_counts: dict[str, list[int]] | None = None,
        match_id: str | None = None,
    ) -> dict[str, Any]:
        ids = list(dict.fromkeys(str(x) for x in agent_ids if x))
        if len(ids) < 2:
            return {"updated": False, "reason": "Need at least two rated agents"}
        if winner_id not in ids:
            raise ValueError(
                "winner_id must be one of agent_ids. The game engine always produces a winner "
                "(a castle is the only way to lose and turns alternate), so draws are not rated."
            )
        with self._locked():
            data = self._load()
            by_id = {a["agent_id"]: a for a in data["agents"]}
            if any(agent_id not in by_id for agent_id in ids):
                missing = [x for x in ids if x not in by_id]
                raise KeyError(f"Unknown neuroplayers in match: {missing}")
            expected_group = {2: "1v1", 4: "4p"}.get(len(ids))
            if expected_group is None:
                raise ValueError(
                    f"Rated neuroplayer matches support exactly 2 (1v1) or 4 (4-player) profiles; got {len(ids)}."
                )
            wrong_mode = [
                by_id[agent_id].get("name", agent_id)
                for agent_id in ids
                if by_id[agent_id].get("training_group") != expected_group
                or by_id[agent_id].get("training_players") not in (None, len(ids))
            ]
            if wrong_mode:
                raise ValueError(
                    f"Cross-mode match rejected: a {expected_group} match can only rate profiles "
                    f"assigned to {expected_group}. Invalid profiles: {', '.join(wrong_mode)}"
                )
            winner = by_id[winner_id]
            losers = [by_id[x] for x in ids if x != winner_id]
            rating_updated = expected_group == "1v1"
            if rating_updated:
                winner_rating = float(winner.get("rating") or 1200.0)
                winner_rd = float(winner.get("rating_deviation") or 350.0)
                winner_k = max(8.0, min(40.0, winner_rd / 9.0))
                loser = losers[0]
                loser_rating = float(loser.get("rating") or 1200.0)
                loser_rd = float(loser.get("rating_deviation") or 350.0)
                loser_k = max(8.0, min(40.0, loser_rd / 9.0))
                expected_winner = self.expected_score(winner_rating, loser_rating)
                delta = 1.0 - expected_winner
                winner["rating"] = round(winner_rating + winner_k * delta, 2)
                loser["rating"] = round(loser_rating - loser_k * delta, 2)
                winner["rating_deviation"] = max(60.0, winner_rd * 0.985)
                loser["rating_deviation"] = max(60.0, loser_rd * 0.985)
            else:
                for profile in [winner, *losers]:
                    profile["rating"] = None
                    profile["rating_deviation"] = None
            winner["wins"] = int(winner.get("wins", 0)) + 1
            for loser in losers:
                loser["losses"] = int(loser.get("losses", 0)) + 1
                winner_vs = winner.setdefault("opponent_stats", {}).setdefault(loser["agent_id"], {"games": 0, "wins": 0})
                loser_vs = loser.setdefault("opponent_stats", {}).setdefault(winner["agent_id"], {"games": 0, "wins": 0})
                winner_vs["games"] += 1
                winner_vs["wins"] += 1
                loser_vs["games"] += 1
            for agent_id in ids:
                agent = by_id[agent_id]
                agent["games"] = int(agent.get("games", 0)) + 1
                agent["updated_at"] = int(time.time())
                if map_id:
                    stats = agent.setdefault("map_stats", {}).setdefault(str(map_id), {"games": 0, "wins": 0})
                    stats["games"] += 1
                    if agent_id == winner_id:
                        stats["wins"] += 1
                if action_counts and agent_id in action_counts:
                    hist = agent.setdefault("strategy_metrics", {}).setdefault("action_histogram", [0] * 30)
                    src = action_counts[agent_id]
                    if len(src) == 30:
                        for idx, count in enumerate(src):
                            hist[idx] += int(count)
                    total = sum(hist)
                    if total > 0:
                        import math
                        probs = [x / total for x in hist if x > 0]
                        entropy = -sum(p * math.log(p + 1e-12) for p in probs)
                        agent["strategy_metrics"]["action_entropy"] = round(entropy, 4)
                        agent["strategy_metrics"]["normalized_action_entropy"] = round(entropy / max(1e-9, math.log(len(hist))), 4)
                        agent["strategy_metrics"]["unique_actions_observed"] = sum(1 for x in hist if x > 0)
                if game_length is not None:
                    m = agent.setdefault("strategy_metrics", {})
                    prev_n = max(0, int(agent["games"]) - 1)
                    old_mean = float(m.get("mean_game_length", 0.0))
                    m["mean_game_length"] = round((old_mean * prev_n + int(game_length)) / (prev_n + 1), 2)
            match = {
                "match_id": match_id or f"match_{uuid.uuid4().hex[:12]}",
                "agent_ids": ids,
                "winner_id": winner_id,
                "map_id": map_id,
                "game_length": game_length,
                "rating_updated": rating_updated,
                "rating_scope": "1v1" if rating_updated else None,
                "created_at": int(time.time()),
            }
            data["matches"].append(match)
            data["matches"] = data["matches"][-10000:]
            self._save(data)
            return {
                "updated": True,
                "rating_updated": rating_updated,
                "match": match,
                "ratings": ({x: by_id[x]["rating"] for x in ids} if rating_updated else {}),
            }

    def select_opponent(
        self,
        agent_id: str,
        exploration_probability: float = 0.20,
        max_rating_gap: float = 220.0,
        rng: random.Random | None = None,
    ) -> dict[str, Any] | None:
        rng = rng or random.Random()
        me = self.get_agent(agent_id)
        if me is None or me.get("training_group") not in ("1v1", "4p"):
            return None
        group = me["training_group"]
        agents = [
            a for a in self.list_agents(active_only=True)
            if a["agent_id"] != agent_id and a.get("training_group") == group
        ]
        if not agents:
            return None
        if group == "4p":
            return dict(rng.choice(agents))
        my_rating = float(me.get("rating") or 1200.0)
        if rng.random() < float(exploration_probability):
            return dict(rng.choice(agents))
        nearby = [a for a in agents if abs(float(a.get("rating") or 1200.0) - my_rating) <= max_rating_gap]
        candidates = nearby or agents
        candidates.sort(key=lambda a: abs(float(a.get("rating") or 1200.0) - my_rating))
        shortlist = candidates[: min(5, len(candidates))]
        data = self._load()
        recent = set()
        for match in reversed(data["matches"][-30:]):
            if agent_id in match.get("agent_ids", []):
                recent.update(x for x in match.get("agent_ids", []) if x != agent_id)
        fresh = [a for a in shortlist if a["agent_id"] not in recent]
        return dict(rng.choice(fresh or shortlist))

    def add_game_results(self, agent_id: str, games: int = 0, wins: int = 0, losses: int = 0) -> dict[str, Any]:
        with self._locked():
            data = self._load()
            for agent in data["agents"]:
                if agent.get("agent_id") == agent_id:
                    agent["games"] = int(agent.get("games", 0)) + int(games)
                    agent["wins"] = int(agent.get("wins", 0)) + int(wins)
                    agent["losses"] = int(agent.get("losses", 0)) + int(losses)
                    agent["updated_at"] = int(time.time())
                    self._save(data)
                    return dict(agent)
        raise KeyError(f"Unknown neuroplayer: {agent_id}")

    def recent_matches(self, agent_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        matches = self._load().get("matches", [])
        if agent_id:
            matches = [m for m in matches if agent_id in m.get("agent_ids", [])]
        return [dict(x) for x in matches[-max(1, int(limit)):]]


def expected_human_win_probability(human_rating: float, opponent_rating: float) -> float:
    return NeuroplayerRegistry.expected_score(human_rating, opponent_rating)


def choose_dda_opponent(agents: list[dict[str, Any]], human_rating: float, human_rd: float = 200.0) -> dict[str, Any] | None:
    if not agents:
        return None
    agents = [a for a in agents if a.get("training_group") in (None, "1v1") and a.get("rating") is not None]
    if not agents:
        return None
    conservative_rating = float(human_rating) - 0.25 * max(0.0, float(human_rd) - 60.0)
    scored = []
    for agent in agents:
        ai_rating = float(agent.get("rating", 1200.0))
        human_expected = expected_human_win_probability(conservative_rating, ai_rating)
        scored.append((agent, human_expected, abs(human_expected - 0.5), abs(ai_rating - conservative_rating)))
    in_band = [item for item in scored if 0.40 <= item[1] <= 0.60]
    candidates = in_band or scored
    candidates.sort(key=lambda item: (item[2], item[3], float(item[0].get("rating_deviation", 350.0))))
    return dict(candidates[0][0])