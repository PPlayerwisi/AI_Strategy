"""Deterministic, map-bank-based evaluation for neuroplayer checkpoints."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

from map_repository import MapRepository
from neuroplayer_model import NeuroplayerAgent


class ScriptedArchetypeAgent:
    """Deterministic probe opponent used to expose policy blind spots."""

    def __init__(self, style: str):
        if style not in {"aggressive", "economic", "defensive"}:
            raise ValueError(f"Unknown archetype: {style}")
        self.style = style

    def predict_action(self, map_obs, global_obs, action_mask, deterministic=True, temperature=1.0):
        from game_config import RELATIVE_OFFSETS

        mask = np.asarray(action_mask, dtype=bool)
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            return 24
        attacks = [int(a) for a in valid if 12 <= int(a) <= 23]
        moves = [int(a) for a in valid if 0 <= int(a) <= 11]
        entity_kind = int(np.argmax(np.asarray(global_obs[:3])))
        unit_subtype = int(np.argmax(np.asarray(global_obs[3:6])))

        if self.style == "aggressive":
            if attacks:
                selected = np.argwhere(np.asarray(map_obs)[0] > 0.5)
                if len(selected) == 0:
                    return attacks[0]
                r, c = selected[0]
                def attack_score(action):
                    dr, dc = RELATIVE_OFFSETS[action - 12]
                    rr, cc = int(r + dr), int(c + dc)
                    if not (0 <= rr < map_obs.shape[1] and 0 <= cc < map_obs.shape[2]):
                        return -1.0e9  # offset leaves the board in this frame: never preferred
                    score = float(map_obs[8, rr, cc]) * 8.0
                    score += float(np.sum(map_obs[12:15, rr, cc])) * 5.0
                    score += float(map_obs[16, rr, cc]) * 1.5
                    return score
                return max(attacks, key=attack_score)
            if entity_kind == 2:  # spawn
                for action in (28, 29, 27):
                    if mask[action]:
                        return action
            if moves:
                return self._move_by_map(moves, map_obs, "enemy")

        elif self.style == "economic":
            if entity_kind == 0 and unit_subtype == 0 and mask[25]:
                return 25
            if entity_kind == 2:
                # Maintain workers early, then convert surplus income into army.
                for action in ((27, 28, 29) if global_obs[16] < 0.10 else (28, 29, 27)):
                    if mask[action]:
                        return action
            if entity_kind == 0 and unit_subtype == 0:
                if mask[27] and float(global_obs[12]) > 0.02 and float(np.sum(map_obs[19])) < 0.01:
                    return 27  # first barracks
                if mask[26] and float(global_obs[14]) < 0.75:
                    return 26  # defensive tower when castle is damaged
            if moves:
                return self._move_by_map(moves, map_obs, "resources")

        else:  # defensive
            if entity_kind == 0 and unit_subtype == 0 and mask[26]:
                return 26
            if attacks:
                return attacks[0]
            if entity_kind == 2:
                for action in (27, 28, 29):
                    if mask[action]:
                        return action
            if moves:
                return self._move_by_map(moves, map_obs, "home")

        # Preserve a valid action even for unusual state/action combinations.
        return 24 if mask[24] else int(valid[0])

    @staticmethod
    def _move_by_map(moves, map_obs, objective: str) -> int:
        from game_config import RELATIVE_OFFSETS

        pos = np.argwhere(np.asarray(map_obs)[0] > 0.5)
        if len(pos) == 0:
            return int(moves[0])
        r, c = int(pos[0][0]), int(pos[0][1])
        h, w = map_obs.shape[1:]
        enemy = np.maximum(map_obs[8], np.max(map_obs[12:15], axis=0))
        enemy_targets = np.argwhere(enemy > 0.05)
        home_targets = np.argwhere(map_obs[7] > 0.05)
        current_enemy_dist = (np.min(np.abs(enemy_targets - np.asarray([r, c])).sum(axis=1)) if len(enemy_targets) else h + w)
        current_home_dist = (np.min(np.abs(home_targets - np.asarray([r, c])).sum(axis=1)) if len(home_targets) else h + w)
        best_action, best_score = int(moves[0]), -1.0e9
        for action in moves:
            dr, dc = RELATIVE_OFFSETS[action]
            rr, cc = r + dr, c + dc
            if not (0 <= rr < h and 0 <= cc < w):
                continue
            if objective == "resources":
                score = float(map_obs[2, rr, cc]) - float(map_obs[16, rr, cc]) * 0.5
            elif objective == "home":
                new_dist = (np.min(np.abs(home_targets - np.asarray([rr, cc])).sum(axis=1)) if len(home_targets) else current_home_dist)
                score = float(current_home_dist - new_dist) - float(map_obs[16, rr, cc]) * 0.75
            else:
                new_dist = (np.min(np.abs(enemy_targets - np.asarray([rr, cc])).sum(axis=1)) if len(enemy_targets) else current_enemy_dist)
                score = float(current_enemy_dist - new_dist) - float(map_obs[16, rr, cc]) * 0.35 + float(map_obs[2, rr, cc]) * 0.05
            if score > best_score:
                best_score, best_action = score, int(action)
        return best_action


@dataclass
class MatchResult:
    map_id: str
    winner_faction: int
    winner_agent_id: str
    game_length: int
    faction_agents: dict[int, str]
    castle_hp: dict[int, float]
    territory: dict[int, int]
    economy: dict[int, float]
    action_counts: dict[int, list[int]]


class NeuroplayerEvaluator:
    def __init__(self, map_repository: MapRepository, device: str = "cpu"):
        self.maps = map_repository
        self.device = device
        self._agent_cache: "OrderedDict[tuple, Any]" = OrderedDict()
        self._agent_cache_limit = 8

    def _get_agent(self, path: str, num_players: int):
        """Load each checkpoint once instead of on every match.

        Inference is stateless, so one agent can serve many matches. The key
        contains mtime and size, so a rewritten checkpoint is never served stale.
        The mode check inside from_checkpoint still runs on every first load.
        """
        resolved = Path(path)
        stat = resolved.stat()
        key = (str(resolved.resolve()), int(num_players), stat.st_mtime_ns, stat.st_size)
        agent = self._agent_cache.get(key)
        if agent is not None:
            self._agent_cache.move_to_end(key)
            return agent
        agent = NeuroplayerAgent.from_checkpoint(str(path), device=self.device, expected_num_players=num_players)
        self._agent_cache[key] = agent
        while len(self._agent_cache) > self._agent_cache_limit:
            self._agent_cache.popitem(last=False)
        return agent

    def play_match(
        self,
        agent_checkpoints: dict[int, str],
        agent_ids: dict[int, str],
        map_record: dict[str, Any],
        terrain: np.ndarray,
        deterministic: bool = True,
        baseline_profiles: dict[int, dict[str, float]] | None = None,
        baseline_agents: dict[int, Any] | None = None,
    ) -> MatchResult:
        from microrts_env import MicroRTSEnv
        from game_config import MAX_STEPS

        num_players = int(map_record.get("num_players", len(agent_checkpoints)))
        env = MicroRTSEnv(
            mode="selfplay",
            record_telemetry=False,
            lang="en",
            num_players=num_players,
            grid_size=int(terrain.shape[0]),
            defer_reset=True,
        )
        env.external_opponent_selection = True
        agents = {f: self._get_agent(path, num_players) for f, path in agent_checkpoints.items()}
        env.faction_models = {1: None, 2: None, 3: None, 4: None}
        for faction, agent in agents.items():
            env.faction_models[int(faction)] = agent
        for faction, agent in (baseline_agents or {}).items():
            env.faction_models[int(faction)] = agent
        env.opponent_model = None
        for faction, profile in (baseline_profiles or {}).items():
            env.set_curriculum_tier(int(profile.get("tier", 5)), faction=int(faction))
            env.set_faction_competence(int(faction), float(profile.get("competence", 0.65)))
        env.reset(options={"map_terrain": terrain, "map_id": map_record["map_id"]})

        winner = None
        safety_rounds = 0
        try:
            while winner is None and safety_rounds <= MAX_STEPS + 1:
                # All agents are driven through the same game-engine turn
                # routine. The engine itself decides the winner, including its
                # official turn-limit tie-break.
                for faction in env.active_factions:
                    if not env.is_faction_alive(faction):
                        continue
                    model = agents.get(faction)
                    env.execute_full_ai_turn(faction=faction, model=model, deterministic=deterministic)
                    winner = env.get_match_winner()
                    if winner is not None:
                        break
                if winner is not None:
                    break
                env.turn_count += 1
                env.collect_global_round_economy()
                winner = env.get_match_winner()
                safety_rounds += 1
                # MAX_STEPS is enforced by get_match_winner; this guard only
                # catches a broken game loop instead of inventing an outcome.
                if env.turn_count > MAX_STEPS + 2 and winner is None:
                    raise RuntimeError("Game engine failed to produce a result")

            if winner is None:
                winner = env.get_match_winner()
            if winner is None:
                raise RuntimeError("Evaluation match ended without an official winner")

            territory = {f: int(np.sum(env.territory == f)) for f in env.active_factions}
            economy = {f: float(env.get_faction_economy_stats(f)[2]) for f in env.active_factions}
            return MatchResult(
                map_id=str(map_record["map_id"]),
                winner_faction=int(winner),
                winner_agent_id=str(agent_ids.get(int(winner), f"baseline:faction-{int(winner)}")),
                game_length=int(env.turn_count),
                faction_agents={int(k): str(v) for k, v in agent_ids.items()},
                castle_hp={f: float(env.get_castle_hp(f)) for f in env.active_factions},
                territory=territory,
                economy=economy,
                action_counts={f: env.action_counts.get(f, np.zeros(30, dtype=np.int64)).tolist() for f in env.active_factions},
            )
        finally:
            env.close()

    def evaluate_vs_baselines(
        self,
        checkpoint: str,
        agent_id: str,
        split: str = "evaluation",
        games_per_style: int = 20,
        seed: int = 4321,
    ) -> dict[str, Any]:
        """Probe a policy against fixed scripted styles from the shared engine.

        These are controlled scripted probes, not claims about human play.
        Each strategic archetype is fixed for the entire match.
        """
        records = self.maps.list_maps(split=split, num_players=2)
        if not records:
            raise RuntimeError(f"No {split} maps for 2 players")
        styles = ("aggressive", "economic", "defensive")
        rng = random.Random(seed)
        results = {}
        for style_name in styles:
            wins = 0
            lengths = []
            for idx in range(int(games_per_style)):
                rec = records[(idx + rng.randrange(len(records))) % len(records)]
                full, terrain = self.maps.load_map(rec["map_id"])
                focal_faction = 1 if idx % 2 == 0 else 2
                baseline_faction = 2 if focal_faction == 1 else 1
                match = self.play_match(
                    {focal_faction: checkpoint},
                    {focal_faction: agent_id},
                    full,
                    terrain,
                    deterministic=True,
                    baseline_agents={baseline_faction: ScriptedArchetypeAgent(style_name)},
                )
                focal_won = match.winner_agent_id == agent_id
                wins += int(focal_won)
                lengths.append(match.game_length)
                self.maps.record_evaluation(rec["map_id"], 1.0 if focal_won else 0.0, games=1)
            results[style_name] = {
                "games": int(games_per_style),
                "wins": wins,
                "win_rate": wins / max(1, int(games_per_style)),
                "mean_game_length": float(np.mean(lengths)) if lengths else 0.0,
            }
        return {"agent_id": agent_id, "split": split, "styles": results}

    def evaluate_four_player_group(
        self,
        agent_checkpoints: dict[str, str],
        split: str = "evaluation",
        games: int = 40,
        seed: int = 1234,
    ) -> dict[str, Any]:
        """Run 4-agent AI-vs-AI matches with rotating faction assignments."""
        if len(agent_checkpoints) != 4:
            raise ValueError("Exactly four neuroplayers are required for a 4-player match")
        records = self.maps.list_maps(split=split, num_players=4)
        if not records:
            raise RuntimeError(f"No {split} maps for 4 players")
        agent_ids = list(agent_checkpoints)
        rng = random.Random(seed)
        wins = {agent_id: 0 for agent_id in agent_ids}
        matches = []
        for idx in range(int(games)):
            rec = records[(idx + rng.randrange(len(records))) % len(records)]
            full, terrain = self.maps.load_map(rec["map_id"])
            offset = idx % 4
            rotated = agent_ids[offset:] + agent_ids[:offset]
            faction_ids = {faction: rotated[faction - 1] for faction in range(1, 5)}
            faction_checkpoints = {faction: agent_checkpoints[agent_id] for faction, agent_id in faction_ids.items()}
            result = self.play_match(faction_checkpoints, faction_ids, full, terrain, deterministic=True)
            wins[result.winner_agent_id] += 1
            matches.append({
                "map_id": result.map_id,
                "winner": result.winner_agent_id,
                "game_length": result.game_length,
                "faction_agents": faction_ids,
                "action_counts": {
                    faction_ids[faction]: result.action_counts.get(faction, [0] * 30)
                    for faction in faction_ids
                },
            })
        return {
            "games": int(games),
            "wins": wins,
            "win_rates": {agent_id: wins[agent_id] / max(1, int(games)) for agent_id in agent_ids},
            "matches": matches,
            "split": split,
            "num_players": 4,
        }

    def evaluate_candidate(
        self,
        *,
        num_players: int,
        candidate_checkpoint: str,
        candidate_id: str,
        incumbent_checkpoint: str,
        incumbent_id: str,
        other_checkpoints: dict[str, str] | None = None,
        split: str = "evaluation",
        games: int = 24,
        seed: int = 1234,
        progress_callback=None,
    ) -> dict[str, Any]:
        players = int(num_players)
        if players == 2:
            return self.evaluate_pair(
                candidate_checkpoint,
                candidate_id,
                incumbent_checkpoint,
                incumbent_id,
                split=split,
                games=games,
                num_players=2,
                seed=seed,
                progress_callback=progress_callback,
            )
        elif players == 4:
            return self.evaluate_four_player_candidate(
                candidate_checkpoint,
                candidate_id,
                incumbent_checkpoint,
                incumbent_id,
                other_checkpoints or {},
                split=split,
                games=games,
                seed=seed,
                progress_callback=progress_callback,
            )
        else:
            raise ValueError(f"Unsupported player count for candidate evaluation: {num_players}")

    def evaluate_four_player_candidate(
        self,
        candidate_checkpoint: str,
        candidate_id: str,
        incumbent_checkpoint: str,
        incumbent_id: str,
        other_checkpoints: dict[str, str],
        split: str = "evaluation",
        games: int = 24,
        seed: int = 1234,
        progress_callback=None,
    ) -> dict[str, Any]:
        if len(other_checkpoints) != 2:
            raise ValueError("Exactly two fixed opponents are required")
        records = self.maps.list_maps(split=split, num_players=4)
        if not records:
            raise RuntimeError(f"No {split} maps for 4 players")
        ids = [candidate_id, incumbent_id] + list(other_checkpoints)
        checkpoints = {
            candidate_id: candidate_checkpoint,
            incumbent_id: incumbent_checkpoint,
            **other_checkpoints,
        }
        rng = random.Random(seed)
        scores = {candidate_id: 0.0, incumbent_id: 0.0}
        candidate_wins = incumbent_wins = external_wins = 0
        matches = []
        for idx in range(int(games)):
            rec = records[(idx + rng.randrange(len(records))) % len(records)]
            full, terrain = self.maps.load_map(rec["map_id"])
            rotated = ids[idx % 4:] + ids[:idx % 4]
            faction_ids = {faction: rotated[faction - 1] for faction in range(1, 5)}
            result = self.play_match(
                {faction: checkpoints[agent_id] for faction, agent_id in faction_ids.items()},
                faction_ids,
                full,
                terrain,
                deterministic=True,
            )
            if result.winner_agent_id == candidate_id:
                scores[candidate_id] += 1.0
                candidate_wins += 1
            elif result.winner_agent_id == incumbent_id:
                scores[incumbent_id] += 1.0
                incumbent_wins += 1
            else:
                scores[candidate_id] += 0.5
                scores[incumbent_id] += 0.5
                external_wins += 1
            matches.append({"map_id": result.map_id, "winner": result.winner_agent_id, "game_length": result.game_length})
            if progress_callback is not None:
                progress_callback({"games_completed": idx + 1, "games_total": int(games), "map_id": result.map_id})
        return {
            "games": int(games),
            "candidate_score": scores[candidate_id] / max(1, int(games)),
            "candidate_wins": candidate_wins,
            "incumbent_wins": incumbent_wins,
            "external_wins": external_wins,
            "matches": matches,
            "split": split,
            "num_players": 4,
        }

    def evaluate_pair(
        self,
        checkpoint_a: str,
        agent_a_id: str,
        checkpoint_b: str,
        agent_b_id: str,
        split: str = "evaluation",
        games: int = 100,
        num_players: int = 2,
        seed: int = 1234,
        progress_callback=None,
    ) -> dict[str, Any]:
        if int(num_players) != 2:
            raise ValueError("evaluate_pair currently evaluates 1v1 matches; use a 4-agent bracket for 4-player maps")
        records = self.maps.list_maps(split=split, num_players=2)
        if not records:
            raise RuntimeError(f"No {split} maps for 2 players")
        wins = {agent_a_id: 0, agent_b_id: 0}
        map_results: dict[str, dict[str, int]] = {}
        game_lengths = []
        matches = []

        jobs = []
        for idx in range(int(games)):
            rec = records[idx % len(records)]
            a_faction = 1 if idx % 2 == 0 else 2
            jobs.append((idx, rec["map_id"], a_faction))

        def _ids(a_faction):
            b_faction = 2 if a_faction == 1 else 1
            return (
                {a_faction: checkpoint_a, b_faction: checkpoint_b},
                {a_faction: agent_a_id, b_faction: agent_b_id},
            )

        results: dict[int, "MatchResult"] = {}
        done_count = 0

        def _report(result):
            nonlocal done_count
            done_count += 1
            if progress_callback is not None:
                progress_callback({"games_completed": done_count, "games_total": int(games), "map_id": result.map_id})

        workers = resolve_worker_count(len(jobs))
        if workers > 1:
            try:
                from concurrent.futures import ProcessPoolExecutor, as_completed
                payloads = []
                for idx, map_id, a_faction in jobs:
                    ckpts, ids = _ids(a_faction)
                    payloads.append((idx, str(self.maps.root), self.device, map_id, ckpts, ids))
                with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
                    futures = [pool.submit(_pair_game_worker, p) for p in payloads]
                    for fut in as_completed(futures):
                        idx, result = fut.result()
                        results[idx] = result
                        _report(result)
            except (OSError, RuntimeError, ImportError) as exc:
                if results:
                    raise
                print(f"Parallel evaluation unavailable ({exc}); falling back to one process.", flush=True)
                workers = 1
        if workers <= 1:
            for idx, map_id, a_faction in jobs:
                full, terrain = self.maps.load_map(map_id)
                ckpts, ids = _ids(a_faction)
                result = self.play_match(ckpts, ids, full, terrain, deterministic=True)
                results[idx] = result
                _report(result)

        for idx, map_id, a_faction in jobs:
            result = results[idx]
            b_faction = 2 if a_faction == 1 else 1
            wins[result.winner_agent_id] += 1
            map_results.setdefault(map_id, {agent_a_id: 0, agent_b_id: 0})
            map_results[map_id][result.winner_agent_id] += 1
            game_lengths.append(result.game_length)
            matches.append({
                "map_id": result.map_id,
                "winner": result.winner_agent_id,
                "game_length": result.game_length,
                "side_a": a_faction,
                "action_counts": {
                    agent_a_id: result.action_counts.get(a_faction, [0] * 30),
                    agent_b_id: result.action_counts.get(b_faction, [0] * 30),
                },
            })

        return {
            "games": int(games),
            "wins": wins,
            "win_rate_a": wins[agent_a_id] / max(1, int(games)),
            "average_game_length": float(np.mean(game_lengths)) if game_lengths else 0.0,
            "map_results": map_results,
            "matches": matches,
            "split": split,
            "num_players": 2,
        }


def resolve_worker_count(job_count: int) -> int:
    """Processes for parallel evaluation. NP_EVAL_WORKERS=1 forces sequential.

    Default: half of the logical CPUs (capped at 6), and never more than the
    number of games. Tiny jobs stay sequential: process start-up costs seconds.
    """
    raw = os.environ.get("NP_EVAL_WORKERS", "").strip()
    if raw:
        try:
            return max(1, min(int(raw), int(job_count)))
        except ValueError:
            pass
    if int(job_count) < 8:
        return 1
    return max(1, min(6, (os.cpu_count() or 2) // 2, int(job_count)))


_worker_state: dict[str, Any] = {}


def _worker_init() -> None:
    """One CPU thread per worker: many small CNN calls scale better across
    processes than across intra-op threads."""
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _pair_game_worker(payload):
    idx, maps_root, device, map_id, checkpoints, ids = payload
    evaluator = _worker_state.get("evaluator")
    if evaluator is None or str(evaluator.maps.root) != maps_root or evaluator.device != device:
        evaluator = NeuroplayerEvaluator(MapRepository(maps_root), device=device)
        _worker_state["evaluator"] = evaluator
    full, terrain = evaluator.maps.load_map(map_id)
    return idx, evaluator.play_match(checkpoints, ids, full, terrain, deterministic=True)
