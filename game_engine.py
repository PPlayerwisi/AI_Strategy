"""Unified core game engine for AI Strategy (desktop, web, simulation, future mobile).

Zero dependency on FastAPI, PyTorch, Gymnasium, or Stable-Baselines3.
Enforces identical map passability and game rules (including round-end bankruptcy)
for human players, PPO neuroplayers, and heuristic bots.
"""
from __future__ import annotations

import random
from typing import Any, Callable, Optional
import numpy as np

import game_config as cfg
from map_passability import (
    castle_positions_for_size,
    generate_passable_symmetric_terrain,
    validate_map_passability,
)

GRID_SIZE = int(getattr(cfg, "GRID_SIZE", 18))
MAX_STEPS = int(getattr(cfg, "MAX_STEPS", 300))
MAX_GOLD = float(getattr(cfg, "MAX_GOLD", 100.00))
INITIAL_GOLD = float(getattr(cfg, "INITIAL_GOLD", 12.00))
HEAL_PCT = float(getattr(cfg, "HEAL_PCT", 0.25))
CASTLE_MAX_HP = float(getattr(cfg, "CASTLE_MAX_HP", 25.00))
TILE_VALUES = dict(getattr(cfg, "TILE_VALUES", {0: 0.00, 1: 0.05, 2: 0.15, 3: 0.35}))
UNIT_STATS = dict(getattr(cfg, "UNIT_STATS", {}))
STRUCT_STATS = dict(getattr(cfg, "STRUCT_STATS", {}))
SUPPLY_LIMIT = int(getattr(cfg, "SUPPLY_LIMIT", 8))
SUPPLY_TAX_PER_UNIT = float(getattr(cfg, "SUPPLY_TAX_PER_UNIT", 0.15))
DISBAND_REFUND_RATIO = float(getattr(cfg, "DISBAND_REFUND_RATIO", 0.40))
DEMOLISH_REFUND_RATIO = float(getattr(cfg, "DEMOLISH_REFUND_RATIO", 0.50))
MIN_TRAINING_EFFICIENCY = float(getattr(cfg, "MIN_TRAINING_EFFICIENCY", 100.00))
MIN_COMBAT_TRAINING_EFFICIENCY = float(getattr(cfg, "MIN_COMBAT_TRAINING_EFFICIENCY", 45.00))
MIN_WORKERS_PER_FACTION = int(getattr(cfg, "MIN_WORKERS_PER_FACTION", 1))
MAX_WORKERS_PER_FACTION = int(getattr(cfg, "MAX_WORKERS_PER_FACTION", 4))
MIN_BARRACKS_CASTLE_DIST = int(getattr(cfg, "MIN_BARRACKS_CASTLE_DIST", 4))
AI_BUILD_LOCK_TURNS = int(getattr(cfg, "AI_BUILD_LOCK_TURNS", 10))
AUTO_SPAWN_NET_INCOME_THRESHOLD = float(getattr(cfg, "AUTO_SPAWN_NET_INCOME_THRESHOLD", 3.00))
MIN_GOLD_RESERVE_FOR_DEFICIT_SPAWN = float(getattr(cfg, "MIN_GOLD_RESERVE_FOR_DEFICIT_SPAWN", 20.00))
DEFICIT_RUNWAY_TURNS = int(getattr(cfg, "DEFICIT_RUNWAY_TURNS", 5))
EFFICIENCY_REWARDS = dict(getattr(cfg, "EFFICIENCY_REWARDS", {
    "neutral_capture_base": 3.50,
    "neutral_capture_yield_mult": 12.00,
    "enemy_capture_base": 5.50,
    "enemy_capture_yield_mult": 14.00,
    "combat_capture_scale": 0.12,
    "damage_dealt_mult": 4.50,
    "unit_kill_bonus": 14.00,
    "struct_kill_bonus": 11.00,
    "castle_hit_bonus": 8.50,
    "harvest_bonus_mult": 6.50,
    "build_struct_bonus": 8.00,
    "heal_mult": 0.80,
    "retreat_penalty": 8.00,
    "early_death_penalty": 5.00,
}))
ROLE_IDS = dict(getattr(cfg, "ROLE_IDS", {"worker": 0, "warrior": 1, "archer": 2, "tower": 3, "spawn": 4}))
RELATIVE_OFFSETS = list(getattr(cfg, "RELATIVE_OFFSETS", [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-2, 0), (2, 0), (0, -2), (0, 2),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
]))

TERRAIN_MOUNTAIN = 0
TERRAIN_PLAIN = 1
TERRAIN_FERTILE = 2
TERRAIN_GOLD = 3


def compute_unit_efficiency(
    u_type: str,
    dmg_dealt: float,
    tiles_captured: int,
    gold_harvested: float,
    builds_done: int,
    turns_alive: int,
) -> float:
    role_mult = 1.85 if str(u_type) != "worker" else 0.20
    cap_scale = 1.00 if str(u_type) == "worker" else float(EFFICIENCY_REWARDS.get("combat_capture_scale", 0.12))
    dmg_score = float(dmg_dealt) * float(EFFICIENCY_REWARDS.get("damage_dealt_mult", 4.50)) * role_mult
    cap_score = float(tiles_captured) * 5.30 * cap_scale
    harv_score = float(gold_harvested) * float(EFFICIENCY_REWARDS.get("harvest_bonus_mult", 6.50))
    build_score = float(builds_done) * float(EFFICIENCY_REWARDS.get("build_struct_bonus", 8.00))
    alive_score = float(turns_alive) * 0.50
    return round(max(0.00, dmg_score + cap_score + harv_score + build_score + alive_score), 2)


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


class Unit:
    def __init__(self, r: int, c: int, faction: int, u_type: str, ready: bool = True):
        self.r = int(r)
        self.c = int(c)
        self.faction = int(faction)
        self.u_type = str(u_type)
        stats = UNIT_STATS.get(
            self.u_type,
            {"max_hp": 4.0, "move_range": 2, "atk_range": 1, "dmg": 1.0, "cost": 3.0, "upkeep": 0.4},
        )
        self.max_hp = float(stats["max_hp"])
        self.hp = float(self.max_hp)
        self.move_range = int(stats["move_range"])
        self.atk_range = int(stats["atk_range"])
        self.dmg = float(stats["dmg"])
        self.cost = float(stats["cost"])
        self.upkeep = float(stats["upkeep"])
        self.moved = not ready
        self.attacked = not ready
        self.ready = bool(ready)
        self.dmg_dealt = 0.0
        self.tiles_captured = 0
        self.gold_harvested = 0.0
        self.builds_done = 0
        self.turns_alive = 0

    @property
    def efficiency(self) -> float:
        return float(compute_unit_efficiency(
            self.u_type,
            self.dmg_dealt,
            self.tiles_captured,
            self.gold_harvested,
            self.builds_done,
            self.turns_alive,
        ))


class Structure:
    def __init__(self, r: int, c: int, owner: int, s_type: int, ready: bool = False):
        self.r = int(r)
        self.c = int(c)
        self.owner = int(owner)
        self.s_type = int(s_type)
        stats = STRUCT_STATS.get(self.s_type, {"max_hp": 8.0, "atk_range": 2, "dmg": 2.0, "cost": 4.0})
        self.max_hp = float(stats["max_hp"])
        self.hp = float(self.max_hp)
        self.atk_range = int(stats["atk_range"])
        self.dmg = float(stats["dmg"])
        self.cost = float(stats["cost"])
        self.ready = bool(ready)


class CoreGameEngine:
    """Authoritative turn-based RTS engine shared by UI gameplay and AI simulations."""

    def __init__(
        self,
        room_id: str,
        max_players: int,
        slots_config: list[dict[str, Any]],
        *,
        grid_size: int = GRID_SIZE,
        map_terrain: np.ndarray | None = None,
        auto_run_ai: bool = True,
        translate_fn: Callable[..., str] | None = None,
        agent_resolver: Callable[[dict[str, Any], int], Any] | None = None,
        on_match_finished: Callable[["CoreGameEngine", int], None] | None = None,
        seed: int | None = None,
    ):
        self.room_id = str(room_id)
        self.max_players = 4 if int(max_players) == 4 else 2
        self.grid_size = int(grid_size)
        if self.grid_size < 10 or self.grid_size > 64:
            raise ValueError("grid_size must be between 10 and 64")
        self.slots_config = list(slots_config)
        self.auto_run_ai = bool(auto_run_ai)
        self._tr = translate_fn or (lambda lang, cat, key, **kw: key)
        self._agent_resolver = agent_resolver
        self._on_match_finished = on_match_finished
        self._rng = np.random.default_rng(seed)

        self.turn = 1
        self.decision_steps = 0
        self.max_turns = int(MAX_STEPS)
        self.match_finished = False
        self.winner_faction: Optional[int] = None
        self.winner_name = ""
        self.event_log: list[str] = []
        self.ai_traces: list[dict[str, Any]] = []
        self.selected_by_faction: dict[int, dict[str, Any]] = {}
        self.factions: dict[int, dict[str, Any]] = {}
        self.terrain = np.ones((self.grid_size, self.grid_size), dtype=np.int32)
        self.territory = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.units: dict[tuple[int, int], Unit] = {}
        self.structs: dict[tuple[int, int], Structure] = {}
        self.action_counts: dict[int, list[int]] = {f: [0] * 30 for f in range(1, 5)}
        self.stats_turns = [1]
        self.stats_factions_eff: dict[str, list[float]] = {}
        self.active_gen_label = "Tactical Bot"
        self.active_rating = 10.00
        self.is_training_new_gen = False
        self.last_evolution_report = None
        self.turn_order: list[int] = []
        self.turn_idx = 0

        self._init_board(supplied_terrain=map_terrain)

    def _log(self, msg: str):
        self.event_log.append(str(msg))
        if len(self.event_log) > 30:
            self.event_log = self.event_log[-30:]

    def _init_board(self, supplied_terrain: np.ndarray | None = None):
        active_factions = [int(s["faction"]) for s in self.slots_config if s.get("kind") != "empty"]
        if not active_factions:
            active_factions = [1, 2, 3, 4] if self.max_players == 4 else [1, 2]

        if supplied_terrain is not None:
            arr = np.asarray(supplied_terrain, dtype=np.int8)
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError("map_terrain must be a square 2D array")
            self.grid_size = int(arr.shape[0])
            castles = castle_positions_for_size(self.grid_size)
            ok_pass, reason = validate_map_passability(
                arr,
                active_factions=active_factions,
                castle_positions={f: castles[f] for f in active_factions},
            )
            if not ok_pass:
                raise ValueError(f"Supplied map failed passability check: {reason}")
            self.terrain = arr.astype(np.int32).copy()
        else:
            self.terrain = generate_passable_symmetric_terrain(
                grid_size=self.grid_size,
                num_players=self.max_players,
                rng=self._rng,
                max_attempts=60,
                mountain_prob=0.14,
                fertile_prob=0.22,
                gold_prob=0.10,
            ).astype(np.int32)

        self.territory = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        castles = castle_positions_for_size(self.grid_size)

        for s in self.slots_config:
            if s.get("kind") == "empty":
                continue
            f = int(s["faction"])
            cr, cc = castles[f]
            self.factions[f] = {
                "faction": f,
                "controller": s["username"],
                "kind": s["kind"],
                "ai_entry": s.get("ai_entry"),
                "gold": float(INITIAL_GOLD),
                "castle_hp": float(CASTLE_MAX_HP),
                "castle_pos": (cr, cc),
                "alive": True,
            }
            if s["kind"] == "ai" and s.get("ai_entry"):
                self.active_gen_label = str(s["ai_entry"].get("label", "Tactical Bot"))
                if self.max_players == 2 and s["ai_entry"].get("rating") is not None:
                    self.active_rating = float(s["ai_entry"]["rating"])
                else:
                    self.active_rating = 0.0

            self.stats_factions_eff[str(f)] = [0.0]

            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                        if self.terrain[nr, nc] == TERRAIN_MOUNTAIN:
                            self.terrain[nr, nc] = TERRAIN_PLAIN
                        if abs(dr) + abs(dc) <= 2:
                            self.territory[nr, nc] = f

            spawn_offsets = {
                1: [(0, 1, "worker"), (-1, 0, "warrior"), (-1, 1, "archer")],
                2: [(0, -1, "worker"), (1, 0, "warrior"), (1, -1, "archer")],
                3: [(0, 1, "worker"), (1, 0, "warrior"), (1, 1, "archer")],
                4: [(0, -1, "worker"), (-1, 0, "warrior"), (-1, -1, "archer")],
            }
            for dr, dc, ut in spawn_offsets.get(f, []):
                ur, uc = cr + dr, cc + dc
                if 0 <= ur < self.grid_size and 0 <= uc < self.grid_size:
                    self.units[(ur, uc)] = Unit(ur, uc, f, ut, ready=True)
                    self.territory[ur, uc] = f

        active_castles = {f: self.factions[f]["castle_pos"] for f in self.factions}
        ok_pass, _ = validate_map_passability(
            self.terrain,
            active_factions=list(self.factions.keys()),
            castle_positions=active_castles,
        )
        if not ok_pass:
            self.terrain = np.full((self.grid_size, self.grid_size), TERRAIN_PLAIN, dtype=np.int32)

        self.turn_order = sorted(self.factions.keys())
        self.turn_idx = 0
        self._log(self._tr("en", "messages", "match_started"))
        if self.auto_run_ai:
            self._check_and_run_ai_turns()

    @property
    def current_turn_faction(self) -> int:
        if not self.turn_order:
            return 1
        return self.turn_order[self.turn_idx % len(self.turn_order)]

    def _effective_tile_yield(self, r: int, c: int) -> float:
        t_type = int(self.terrain[r, c])
        if t_type == TERRAIN_MOUNTAIN:
            return 0.0
        if (r, c) in self.structs:
            return 0.0
        for fd in self.factions.values():
            if fd["alive"] and fd["castle_pos"] == (r, c):
                return 0.0
        return float(TILE_VALUES.get(t_type, 0.05))

    def _compute_economy_for_faction(self, faction: int) -> tuple[int, float, int, float, float]:
        if faction not in self.factions or not self.factions[faction]["alive"]:
            return 0, 0.0, 0, 0.0, 0.0
        tiles_cnt = 0
        inc = 0.0
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if self.territory[r, c] == faction:
                    tiles_cnt += 1
                    inc += self._effective_tile_yield(r, c)
        f_units = [u for u in self.units.values() if u.faction == faction]
        army_cnt = len(f_units)
        upk = sum(u.upkeep for u in f_units)
        if army_cnt > SUPPLY_LIMIT:
            upk += (army_cnt - SUPPLY_LIMIT) * SUPPLY_TAX_PER_UNIT
        net = inc - upk
        return tiles_cnt, round(inc, 4), army_cnt, round(upk, 4), round(net, 4)

    def _compute_faction_total_efficiency(self, faction: int) -> float:
        if faction not in self.factions or not self.factions[faction]["alive"]:
            return 0.0
        f_units = [u for u in self.units.values() if u.faction == faction]
        u_eff = sum(u.efficiency for u in f_units)
        tiles_cnt, _, _, _, net = self._compute_economy_for_faction(faction)
        return round(u_eff + tiles_cnt * 1.5 + max(0.0, net) * 8.0, 2)

    def _can_build_at(self, faction: int, r: int, c: int, b_type: int) -> bool:
        if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
            return False
        if self.terrain[r, c] == TERRAIN_MOUNTAIN:
            return False
        if (r, c) in self.structs:
            return False
        for fd in self.factions.values():
            if fd["alive"] and fd["castle_pos"] == (r, c):
                return False
        u_on_tile = self.units.get((r, c))
        if u_on_tile and u_on_tile.faction != faction:
            return False
        terr_owner = int(self.territory[r, c])
        if terr_owner != 0 and terr_owner != faction:
            return False
        if b_type == 2:
            for fd in self.factions.values():
                if fd["alive"]:
                    cr, cc = fd["castle_pos"]
                    if abs(r - cr) + abs(c - cc) < MIN_BARRACKS_CASTLE_DIST:
                        return False
        return True

    def _get_valid_build_tiles(self, u: Unit, b_type: int) -> list[list[int]]:
        if not u or u.u_type != "worker" or not u.ready or u.moved or u.attacked:
            return []
        cost = float(STRUCT_STATS.get(b_type, {"cost": 4.0})["cost"])
        if self.factions[u.faction]["gold"] + 1e-9 < cost:
            return []
        valid = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)):
            br, bc = u.r + dr, u.c + dc
            if self._can_build_at(u.faction, br, bc, b_type):
                valid.append([br, bc])
        return valid

    def _find_demolishable_struct(self, u: Unit) -> Optional[Structure]:
        if not u or u.u_type != "worker" or not u.ready or u.moved or u.attacked:
            return None
        for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = u.r + dr, u.c + dc
            st = self.structs.get((nr, nc))
            if st and st.owner == u.faction:
                return st
        return None

    def _path_capture_score(self, faction: int, path: list[tuple[int, int]]) -> float:
        score = 0.0
        for pr, pc in path:
            if self.territory[pr, pc] != faction:
                score += 1.0 + self._effective_tile_yield(pr, pc)
        return score

    def _get_valid_move_paths(self, u: Unit) -> dict[tuple[int, int], list[tuple[int, int]]]:
        if not u or not u.ready or u.moved:
            return {}
        best_dist = {(u.r, u.c): 0}
        best_path: dict[tuple[int, int], list[tuple[int, int]]] = {(u.r, u.c): []}
        queue: list[tuple[int, int, int, list[tuple[int, int]]]] = [(u.r, u.c, 0, [])]
        valid_paths: dict[tuple[int, int], list[tuple[int, int]]] = {}

        while queue:
            cr, cc, dist, path = queue.pop(0)
            if dist >= u.move_range:
                continue
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
                    continue
                if self.terrain[nr, nc] == TERRAIN_MOUNTAIN:
                    continue
                st = self.structs.get((nr, nc))
                if st and st.owner != u.faction:
                    continue
                if st and st.owner == u.faction and st.s_type == 1:
                    continue
                enemy_castle = any(
                    fd["alive"] and fk != u.faction and fd["castle_pos"] == (nr, nc)
                    for fk, fd in self.factions.items()
                )
                if enemy_castle:
                    continue
                other_u = self.units.get((nr, nc))
                if other_u and other_u.faction != u.faction:
                    continue

                ndist = dist + 1
                npath = path + [(nr, nc)]
                prev_d = best_dist.get((nr, nc))

                if prev_d is None or ndist < prev_d:
                    best_dist[(nr, nc)] = ndist
                    best_path[(nr, nc)] = npath
                    queue.append((nr, nc, ndist, npath))
                    if other_u is None:
                        valid_paths[(nr, nc)] = npath
                elif ndist == prev_d:
                    if self._path_capture_score(u.faction, npath) > self._path_capture_score(u.faction, best_path[(nr, nc)]):
                        best_path[(nr, nc)] = npath
                        queue.append((nr, nc, ndist, npath))
                        if other_u is None:
                            valid_paths[(nr, nc)] = npath
        return valid_paths

    def _get_valid_moves(self, u: Unit) -> list[list[int]]:
        paths = self._get_valid_move_paths(u)
        return [[pos[0], pos[1]] for pos in paths.keys()]

    def _capture_along_path(self, u: Unit, start_pos: tuple[int, int], path: list[tuple[int, int]]):
        for sr, sc in [start_pos] + list(path):
            if self.territory[sr, sc] != u.faction:
                self.territory[sr, sc] = u.faction
                u.tiles_captured += 1

    def _get_valid_attacks_for_unit(self, u: Unit) -> list[list[int]]:
        if not u or not u.ready or u.attacked:
            return []
        targets: list[list[int]] = []
        for r in range(max(0, u.r - u.atk_range), min(self.grid_size, u.r + u.atk_range + 1)):
            for c in range(max(0, u.c - u.atk_range), min(self.grid_size, u.c + u.atk_range + 1)):
                dist = abs(r - u.r) + abs(c - u.c)
                if 1 <= dist <= u.atk_range:
                    for fk, fd in self.factions.items():
                        if fd["alive"] and fk != u.faction and fd["castle_pos"] == (r, c):
                            targets.insert(0, [r, c])
                            break
                    other_u = self.units.get((r, c))
                    if other_u and other_u.faction != u.faction and [r, c] not in targets:
                        targets.append([r, c])
                        continue
                    st = self.structs.get((r, c))
                    if st and st.owner != u.faction and [r, c] not in targets:
                        targets.append([r, c])
                        continue
        return targets

    def _get_valid_attacks_for_tower(self, st: Structure) -> list[list[int]]:
        if not st or st.s_type != 1 or not st.ready:
            return []
        targets: list[list[int]] = []
        for r in range(max(0, st.r - st.atk_range), min(self.grid_size, st.r + st.atk_range + 1)):
            for c in range(max(0, st.c - st.atk_range), min(self.grid_size, st.c + st.atk_range + 1)):
                dist = abs(r - st.r) + abs(c - st.c)
                if 1 <= dist <= st.atk_range:
                    other_u = self.units.get((r, c))
                    if other_u and other_u.faction != st.owner:
                        targets.append([r, c])
                        continue
                    other_st = self.structs.get((r, c))
                    if other_st and other_st.owner != st.owner:
                        targets.append([r, c])
                        continue
        return targets

    def _recompute_selection(self, faction: int):
        sel = self.selected_by_faction.get(faction)
        if not sel:
            return
        sr, sc = sel["pos"]
        u = self.units.get((sr, sc))
        st = self.structs.get((sr, sc))
        is_my_turn = (self.current_turn_faction == faction and not self.match_finished)
        if u and u.faction == faction and is_my_turn:
            sel["valid_moves"] = self._get_valid_moves(u)
            sel["valid_attacks"] = self._get_valid_attacks_for_unit(u)
        elif st and st.owner == faction and st.s_type == 1 and is_my_turn:
            sel["valid_moves"] = []
            sel["valid_attacks"] = self._get_valid_attacks_for_tower(st)
        else:
            sel["valid_moves"] = []
            sel["valid_attacks"] = []

    def _apply_damage_at(
        self,
        attacker_faction: int,
        tr_pos: int,
        tc_pos: int,
        dmg: float,
        u_attacker: Optional[Unit] = None,
    ) -> float:
        for fk, fd in self.factions.items():
            if fd["alive"] and fk != attacker_faction and fd["castle_pos"] == (tr_pos, tc_pos):
                dealt = min(fd["castle_hp"], float(dmg))
                fd["castle_hp"] = round(fd["castle_hp"] - dealt, 4)
                if u_attacker:
                    u_attacker.dmg_dealt += dealt * 1.5
                if fd["castle_hp"] <= 1e-5:
                    fd["castle_hp"] = 0.0
                    self._eliminate_faction(fk)
                return dealt

        target_u = self.units.get((tr_pos, tc_pos))
        if target_u and target_u.faction != attacker_faction:
            dealt = min(target_u.hp, float(dmg))
            target_u.hp = round(target_u.hp - dealt, 4)
            if u_attacker:
                u_attacker.dmg_dealt += dealt
            if target_u.hp <= 1e-5:
                del self.units[(tr_pos, tc_pos)]
            return dealt

        target_st = self.structs.get((tr_pos, tc_pos))
        if target_st and target_st.owner != attacker_faction:
            dealt = min(target_st.hp, float(dmg))
            target_st.hp = round(target_st.hp - dealt, 4)
            if u_attacker:
                u_attacker.dmg_dealt += dealt
            if target_st.hp <= 1e-5:
                del self.structs[(tr_pos, tc_pos)]
            return dealt
        return 0.0

    def _eliminate_faction(self, faction: int):
        if faction not in self.factions or not self.factions[faction]["alive"]:
            return
        self.factions[faction]["alive"] = False
        self.factions[faction]["castle_hp"] = 0.0
        self.factions[faction]["gold"] = 0.0

        for pos in [p for p, u in self.units.items() if u.faction == faction]:
            del self.units[pos]
        for pos in [p for p, st in self.structs.items() if st.owner == faction]:
            del self.structs[pos]
        self.territory[self.territory == faction] = 0

        alive_factions = [fk for fk, fd in self.factions.items() if fd["alive"]]
        if len(alive_factions) <= 1 and not self.match_finished:
            winner = alive_factions[0] if alive_factions else 1
            self._finalize_match(winner)

    def get_match_winner(self) -> Optional[int]:
        alive = [fk for fk, fd in self.factions.items() if fd["alive"]]
        if len(alive) == 1:
            return alive[0]
        if len(alive) == 0:
            return 1
        if self.turn >= self.max_turns:
            return max(
                alive,
                key=lambda fk: (
                    float(self.factions[fk]["castle_hp"]),
                    self._compute_faction_total_efficiency(fk),
                ),
            )
        return None

    def _finalize_match(self, winner_faction: int):
        if self.match_finished:
            return
        self.match_finished = True
        self.winner_faction = int(winner_faction)
        w_fd = self.factions.get(self.winner_faction)
        self.winner_name = w_fd["controller"] if w_fd else f"Faction #{self.winner_faction}"
        if self._on_match_finished is not None:
            self._on_match_finished(self, self.winner_faction)

    def surrender_faction(self, faction: int, lang: str = "en", is_disconnect: bool = False):
        if self.match_finished or faction not in self.factions or not self.factions[faction]["alive"]:
            return
        p_name = self.factions[faction]["controller"]
        if is_disconnect:
            self._log(self._tr(lang, "messages", "player_disconnected_surrender", player=p_name, faction=faction))
        else:
            self._log(self._tr(lang, "messages", "player_surrendered", player=p_name, faction=faction))

        was_current = (self.current_turn_faction == faction)
        self._eliminate_faction(faction)
        if not self.match_finished and was_current:
            self._advance_turn_and_round(lang)

    def _advance_turn_and_round(self, lang: str = "en"):
        if self.match_finished:
            return
        alive_order = [f for f in self.turn_order if self.factions.get(f, {}).get("alive")]
        if len(alive_order) <= 1:
            winner = alive_order[0] if alive_order else 1
            self._finalize_match(winner)
            return

        curr_f = self.current_turn_faction
        if curr_f in alive_order:
            idx = alive_order.index(curr_f)
            next_idx = (idx + 1) % len(alive_order)
            wrapped_round = (next_idx == 0)
            next_f = alive_order[next_idx]
        else:
            next_f = alive_order[0]
            wrapped_round = False

        self.turn_idx = self.turn_order.index(next_f)
        if wrapped_round:
            self._process_global_round_end(lang)
            if self.match_finished:
                return

        self._prepare_faction_turn(self.current_turn_faction)
        self._check_and_run_ai_turns(lang)

    def _prepare_faction_turn(self, faction: int):
        for u in self.units.values():
            if u.faction == faction:
                u.moved = False
                u.attacked = False
                u.ready = True
                u.turns_alive += 1
        for st in self.structs.values():
            if st.owner == faction:
                st.ready = True

    def _process_global_round_end(self, lang: str = "en"):
        """Global round economy: identical bankruptcy rule for every faction.

        If a faction cannot pay army upkeep (gold + net < 0), its treasury drops
        to 0 and its entire army is disbanded. No hidden auto-save or cheat exists
        for any side at round end.
        """
        self.turn += 1
        for f, fd in self.factions.items():
            if not fd["alive"]:
                continue
            _, _, _, _, net = self._compute_economy_for_faction(f)
            fd["gold"] = round(min(MAX_GOLD, fd["gold"] + net), 4)
            if fd["gold"] < -1e-5:
                fd["gold"] = 0.0
                for pos in [p for p, u in self.units.items() if u.faction == f]:
                    del self.units[pos]
                msg_key = "bankruptcy_ai" if fd["kind"] == "ai" else "bankruptcy_player"
                self._log(self._tr(lang, "messages", msg_key))

        self.stats_turns.append(int(self.turn))
        for fk in self.stats_factions_eff.keys():
            self.stats_factions_eff[fk].append(self._compute_faction_total_efficiency(int(fk)))

        winner = self.get_match_winner()
        if winner is not None and not self.match_finished:
            self._finalize_match(winner)

    def _check_and_run_ai_turns(self, lang: str = "en"):
        if not self.auto_run_ai:
            return
        safety = 0
        while not self.match_finished and safety < 8:
            safety += 1
            curr_f = self.current_turn_faction
            fd = self.factions.get(curr_f)
            if not fd or not fd["alive"]:
                self._advance_turn_and_round(lang)
                break
            if fd["kind"] != "ai":
                break
            self._prepare_faction_turn(curr_f)
            self._execute_ai_turn(curr_f, lang)
            if self.match_finished:
                break
            self._advance_turn_and_round(lang)
            break

    def execute_single_simulation_turn(self, lang: str = "en"):
        if self.match_finished:
            return
        curr_f = self.current_turn_faction
        fd = self.factions.get(curr_f)
        if not fd or not fd["alive"]:
            self._advance_turn_and_round(lang)
            return
        self._prepare_faction_turn(curr_f)
        self._execute_ai_turn(curr_f, lang)
        if not self.match_finished:
            self._advance_turn_and_round(lang)

    def encode_policy_observation(self, entity_kind: str, pos: tuple[int, int], faction: int) -> dict[str, np.ndarray]:
        from neuroplayer_runtime import encode_session_policy_observation
        return encode_session_policy_observation(self, entity_kind, pos, faction)

    def _predict_neuroplayer_action(
        self,
        agent: Any,
        entity_kind: str,
        pos: tuple[int, int],
        faction: int,
        world_mask: np.ndarray,
    ) -> int:
        obs = self.encode_policy_observation(entity_kind, pos, faction)
        c_mask = np.zeros(30, dtype=bool)
        for w_act in range(30):
            if world_mask[w_act]:
                c_mask[transform_action_for_faction(w_act, faction)] = True
        if not np.any(c_mask):
            c_mask[24] = True
        c_chosen = int(agent.predict_action(obs["map"], obs["global"], c_mask, deterministic=False, temperature=0.85))
        w_chosen = int(transform_action_for_faction(c_chosen, faction))
        if not world_mask[w_chosen]:
            valid = np.flatnonzero(world_mask)
            w_chosen = int(valid[0]) if len(valid) else 24
        self.decision_steps += 1
        self.action_counts[faction][w_chosen] += 1
        return w_chosen

    def _execute_neuroplayer_turn(self, ai_faction: int, agent: Any, lang: str = "en"):
        self.ai_traces = []
        moves_cnt = 0
        atks_cnt = 0

        for pos, st in list(self.structs.items()):
            if self.match_finished:
                return
            if st.owner == ai_faction and st.s_type == 1 and st.ready:
                targets = self._get_valid_attacks_for_tower(st)
                if not targets:
                    continue
                mask = np.zeros(30, dtype=bool)
                mask[24] = True
                act_to_target = {}
                for tr_pos, tc_pos in targets:
                    off = (tr_pos - st.r, tc_pos - st.c)
                    if off in RELATIVE_OFFSETS:
                        a_idx = 12 + RELATIVE_OFFSETS.index(off)
                        mask[a_idx] = True
                        act_to_target[a_idx] = (tr_pos, tc_pos)
                chosen = self._predict_neuroplayer_action(agent, "tower", (st.r, st.c), ai_faction, mask)
                if chosen in act_to_target:
                    tr_pos, tc_pos = act_to_target[chosen]
                    dealt = self._apply_damage_at(ai_faction, tr_pos, tc_pos, st.dmg)
                    st.ready = False
                    atks_cnt += 1
                    self.ai_traces.append({"from": [st.r, st.c], "to": [tr_pos, tc_pos], "kind": "attack"})
                    self._log(self._tr(lang, "messages", "ai_tower_shot", r=tr_pos, c=tc_pos, dmg=dealt))

        ai_units = [u for u in self.units.values() if u.faction == ai_faction and u.ready]
        for u in ai_units:
            for _ in range(2):
                if self.match_finished:
                    return
                if (u.r, u.c) not in self.units or not u.ready:
                    break
                mask = np.zeros(30, dtype=bool)
                mask[24] = True
                mask[28] = True
                move_paths = self._get_valid_move_paths(u) if not u.moved else {}
                move_map = {}
                for mr, mc in move_paths.keys():
                    off = (mr - u.r, mc - u.c)
                    if off in RELATIVE_OFFSETS:
                        idx = RELATIVE_OFFSETS.index(off)
                        mask[idx] = True
                        move_map[idx] = (mr, mc)
                atks = self._get_valid_attacks_for_unit(u) if not u.attacked else []
                atk_map = {}
                for tr_pos, tc_pos in atks:
                    off = (tr_pos - u.r, tc_pos - u.c)
                    if off in RELATIVE_OFFSETS:
                        idx = 12 + RELATIVE_OFFSETS.index(off)
                        mask[idx] = True
                        atk_map[idx] = (tr_pos, tc_pos)
                if u.u_type == "worker" and not u.moved and not u.attacked:
                    if self._effective_tile_yield(u.r, u.c) > 0.0:
                        mask[25] = True
                    if self._get_valid_build_tiles(u, 1):
                        mask[26] = True
                    if self._get_valid_build_tiles(u, 2):
                        mask[27] = True
                    if self._find_demolishable_struct(u) is not None:
                        mask[29] = True

                chosen = self._predict_neuroplayer_action(agent, "unit", (u.r, u.c), ai_faction, mask)
                if chosen in move_map:
                    old_r, old_c = u.r, u.c
                    nr, nc = move_map[chosen]
                    chosen_path = move_paths.get((nr, nc), [(nr, nc)])
                    del self.units[(old_r, old_c)]
                    self._capture_along_path(u, (old_r, old_c), chosen_path)
                    u.r, u.c = nr, nc
                    u.moved = True
                    self.units[(nr, nc)] = u
                    moves_cnt += 1
                    self.ai_traces.append({"from": [old_r, old_c], "to": [nr, nc], "kind": "move"})
                    if not self._get_valid_attacks_for_unit(u):
                        u.ready = False
                elif chosen in atk_map:
                    tr_pos, tc_pos = atk_map[chosen]
                    self._apply_damage_at(ai_faction, tr_pos, tc_pos, u.dmg, u_attacker=u)
                    u.attacked = True
                    atks_cnt += 1
                    self.ai_traces.append({"from": [u.r, u.c], "to": [tr_pos, tc_pos], "kind": "attack"})
                    if u.moved or not self._get_valid_moves(u):
                        u.ready = False
                elif chosen == 25 and u.u_type == "worker":
                    tile_y = self._effective_tile_yield(u.r, u.c)
                    bonus = round(tile_y * 1.5, 4)
                    self.factions[ai_faction]["gold"] = round(min(MAX_GOLD, self.factions[ai_faction]["gold"] + bonus), 4)
                    u.gold_harvested += bonus
                    u.moved = True
                    u.attacked = True
                    u.ready = False
                elif chosen in (26, 27) and u.u_type == "worker":
                    b_type = 1 if chosen == 26 else 2
                    b_tiles = self._get_valid_build_tiles(u, b_type)
                    if b_tiles:
                        br, bc = b_tiles[0]
                        cost = float(STRUCT_STATS[b_type]["cost"])
                        self.factions[ai_faction]["gold"] = round(self.factions[ai_faction]["gold"] - cost, 4)
                        self.structs[(br, bc)] = Structure(br, bc, ai_faction, b_type, ready=False)
                        self.territory[br, bc] = ai_faction
                        u.builds_done += 1
                    u.moved = True
                    u.attacked = True
                    u.ready = False
                elif chosen == 28:
                    refund = round(u.cost * DISBAND_REFUND_RATIO, 4)
                    del self.units[(u.r, u.c)]
                    self.factions[ai_faction]["gold"] = round(min(MAX_GOLD, self.factions[ai_faction]["gold"] + refund), 4)
                    break
                elif chosen == 29 and u.u_type == "worker":
                    dem_st = self._find_demolishable_struct(u)
                    if dem_st:
                        refund = round(dem_st.cost * DEMOLISH_REFUND_RATIO, 4)
                        del self.structs[(dem_st.r, dem_st.c)]
                        self.factions[ai_faction]["gold"] = round(min(MAX_GOLD, self.factions[ai_faction]["gold"] + refund), 4)
                    u.moved = True
                    u.attacked = True
                    u.ready = False
                else:
                    if not u.moved and not u.attacked and u.hp < u.max_hp:
                        gain = min(u.max_hp - u.hp, u.max_hp * HEAL_PCT)
                        u.hp = round(u.hp + gain, 4)
                    u.ready = False
                    break

        spawners = [self.factions[ai_faction]["castle_pos"]] + [
            (st.r, st.c) for st in self.structs.values() if st.owner == ai_faction and st.s_type == 2
        ]
        for sp_r, sp_c in spawners:
            if self.match_finished or (sp_r, sp_c) in self.units:
                continue
            gold = self.factions[ai_faction]["gold"]
            w_cnt = sum(1 for unit in self.units.values() if unit.faction == ai_faction and unit.u_type == "worker")
            mask = np.zeros(30, dtype=bool)
            mask[24] = True
            if w_cnt < MAX_WORKERS_PER_FACTION and gold + 1e-9 >= UNIT_STATS["worker"]["cost"]:
                mask[27] = True
            if gold + 1e-9 >= UNIT_STATS["warrior"]["cost"]:
                mask[28] = True
            if gold + 1e-9 >= UNIT_STATS["archer"]["cost"]:
                mask[29] = True
            if not np.any(mask[27:]):
                continue
            chosen = self._predict_neuroplayer_action(agent, "spawn", (sp_r, sp_c), ai_faction, mask)
            spawn_map = {27: "worker", 28: "warrior", 29: "archer"}
            if chosen in spawn_map:
                u_key = spawn_map[chosen]
                c_val = float(UNIT_STATS[u_key]["cost"])
                self.factions[ai_faction]["gold"] = round(self.factions[ai_faction]["gold"] - c_val, 4)
                self.units[(sp_r, sp_c)] = Unit(sp_r, sp_c, ai_faction, u_key, ready=False)
                self.territory[sp_r, sp_c] = ai_faction

        self._log(self._tr(lang, "messages", "ai_turn_summary", turn=self.turn, moves=moves_cnt, atks=atks_cnt))

    def _pick_best_ai_attack_target(self, ai_faction: int, atks: list[list[int]]) -> list[int]:
        enemy_castles = {
            fd["castle_pos"]
            for fk, fd in self.factions.items()
            if fd["alive"] and fk != ai_faction
        }
        for tr_pos, tc_pos in atks:
            if (tr_pos, tc_pos) in enemy_castles:
                return [tr_pos, tc_pos]
        best_t = atks[0]
        best_sc = -1e9
        for tr_pos, tc_pos in atks:
            sc = 0.0
            ou = self.units.get((tr_pos, tc_pos))
            if ou:
                sc += 50.0 + (ou.max_hp - ou.hp) * 4.0 + ou.cost * 2.5
            ost = self.structs.get((tr_pos, tc_pos))
            if ost:
                sc += 35.0 + (ost.max_hp - ost.hp) * 3.0
            if sc > best_sc:
                best_sc = sc
                best_t = [tr_pos, tc_pos]
        return best_t

    def _bot_disband_deficit_units_during_turn(self, ai_faction: int):
        """Optional heuristic bot tactic during its own turn (uses the same disband action available to humans)."""
        fd = self.factions.get(ai_faction)
        if not fd or not fd["alive"]:
            return
        safety = 0
        while safety < 16:
            safety += 1
            _, _, _, _, net = self._compute_economy_for_faction(ai_faction)
            if fd["gold"] + net >= 0.0:
                break
            combat_u = [u for u in self.units.values() if u.faction == ai_faction and u.u_type in ("archer", "warrior")]
            if not combat_u:
                workers_u = [u for u in self.units.values() if u.faction == ai_faction and u.u_type == "worker"]
                if len(workers_u) <= MIN_WORKERS_PER_FACTION:
                    break
                combat_u = workers_u
            worst_u = max(combat_u, key=lambda unit: (unit.upkeep, -unit.hp))
            refund = round(worst_u.cost * DISBAND_REFUND_RATIO, 4)
            del self.units[(worst_u.r, worst_u.c)]
            fd["gold"] = round(min(MAX_GOLD, fd["gold"] + refund), 4)

    def _execute_ai_turn(self, ai_faction: int, lang: str = "en"):
        fd_ai = self.factions.get(ai_faction, {})
        ai_entry = fd_ai.get("ai_entry") or {}
        if ai_entry.get("origin") == "neuroplayer" and self._agent_resolver is not None:
            np_agent = self._agent_resolver(ai_entry, self.max_players)
            if np_agent is not None:
                self._execute_neuroplayer_turn(ai_faction, np_agent, lang=lang)
                return

        self.ai_traces = []
        moves_cnt = 0
        atks_cnt = 0
        self._bot_disband_deficit_units_during_turn(ai_faction)

        for pos, st in list(self.structs.items()):
            if st.owner == ai_faction and st.s_type == 1 and st.ready:
                targets = self._get_valid_attacks_for_tower(st)
                if targets:
                    tr_pos, tc_pos = self._pick_best_ai_attack_target(ai_faction, targets)
                    dealt = self._apply_damage_at(ai_faction, tr_pos, tc_pos, st.dmg)
                    st.ready = False
                    atks_cnt += 1
                    self.ai_traces.append({"from": [st.r, st.c], "to": [tr_pos, tc_pos], "kind": "attack"})
                    self._log(self._tr(lang, "messages", "ai_tower_shot", r=tr_pos, c=tc_pos, dmg=dealt))
                    if self.match_finished:
                        return

        enemy_castles = [fd["castle_pos"] for fk, fd in self.factions.items() if fd["alive"] and fk != ai_faction]
        primary_goal = enemy_castles[0] if enemy_castles else (self.grid_size // 2, self.grid_size // 2)

        ai_units = sorted(
            [u for u in self.units.values() if u.faction == ai_faction and u.ready],
            key=lambda unit: (
                0 if unit.u_type in ("warrior", "archer") else 1,
                abs(unit.r - primary_goal[0]) + abs(unit.c - primary_goal[1]),
            ),
        )

        for u in ai_units:
            if self.match_finished:
                return
            if (u.r, u.c) not in self.units:
                continue

            atks = self._get_valid_attacks_for_unit(u)
            if atks:
                tr_pos, tc_pos = self._pick_best_ai_attack_target(ai_faction, atks)
                self._apply_damage_at(ai_faction, tr_pos, tc_pos, u.dmg, u_attacker=u)
                u.attacked = True
                u.ready = False
                atks_cnt += 1
                self.ai_traces.append({"from": [u.r, u.c], "to": [tr_pos, tc_pos], "kind": "attack"})
                continue

            if u.u_type == "worker":
                tile_y = self._effective_tile_yield(u.r, u.c)
                if tile_y >= 0.15 and self.factions[ai_faction]["gold"] < 15.0 and random.random() < 0.48:
                    bonus = round(tile_y * 1.5, 4)
                    self.factions[ai_faction]["gold"] = round(min(MAX_GOLD, self.factions[ai_faction]["gold"] + bonus), 4)
                    u.gold_harvested += bonus
                    u.moved = True
                    u.attacked = True
                    u.ready = False
                    continue

                if self.turn > AI_BUILD_LOCK_TURNS and self.factions[ai_faction]["gold"] >= 10.0 and random.random() < 0.25:
                    b_type = 2 if (self.factions[ai_faction]["gold"] >= 12.0 and random.random() < 0.50) else 1
                    b_tiles = self._get_valid_build_tiles(u, b_type)
                    if b_tiles:
                        br, bc = min(b_tiles, key=lambda p: abs(p[0] - primary_goal[0]) + abs(p[1] - primary_goal[1]))
                        cost = float(STRUCT_STATS.get(b_type, {"cost": 4.0})["cost"])
                        self.factions[ai_faction]["gold"] = round(self.factions[ai_faction]["gold"] - cost, 4)
                        self.structs[(br, bc)] = Structure(br, bc, ai_faction, b_type, ready=False)
                        self.territory[br, bc] = ai_faction
                        u.moved = True
                        u.attacked = True
                        u.ready = False
                        u.builds_done += 1
                        continue

            move_paths = self._get_valid_move_paths(u)
            v_moves = [[pos[0], pos[1]] for pos in move_paths.keys()]
            if v_moves:
                dist_goal = abs(u.r - primary_goal[0]) + abs(u.c - primary_goal[1])
                siege_w = 2.6 if u.u_type in ("warrior", "archer") else 1.1
                if dist_goal <= 5 and u.u_type in ("warrior", "archer"):
                    siege_w = 4.5
                nr, nc = min(
                    v_moves,
                    key=lambda m: (
                        (abs(m[0] - primary_goal[0]) + abs(m[1] - primary_goal[1])) * siege_w
                        - self._path_capture_score(ai_faction, move_paths.get((m[0], m[1]), [(m[0], m[1])])) * (2.4 if u.u_type == "worker" else 1.5)
                        - self._effective_tile_yield(m[0], m[1]) * 3.2
                    ),
                )
                old_r, old_c = u.r, u.c
                chosen_path = move_paths.get((nr, nc), [(nr, nc)])
                del self.units[(old_r, old_c)]
                self._capture_along_path(u, (old_r, old_c), chosen_path)
                u.r, u.c = nr, nc
                u.moved = True
                self.units[(nr, nc)] = u
                moves_cnt += 1
                self.ai_traces.append({"from": [old_r, old_c], "to": [nr, nc], "kind": "move"})

                post_atks = self._get_valid_attacks_for_unit(u)
                if post_atks:
                    tr_pos, tc_pos = self._pick_best_ai_attack_target(ai_faction, post_atks)
                    self._apply_damage_at(ai_faction, tr_pos, tc_pos, u.dmg, u_attacker=u)
                    u.attacked = True
                    atks_cnt += 1
                    self.ai_traces.append({"from": [nr, nc], "to": [tr_pos, tc_pos], "kind": "attack"})
                u.ready = False

        _, _, army_now, _, net_now = self._compute_economy_for_faction(ai_faction)
        spawners = [self.factions[ai_faction]["castle_pos"]] + [
            (st.r, st.c) for st in self.structs.values() if st.owner == ai_faction and st.s_type == 2
        ]
        w_cnt = sum(1 for unit in self.units.values() if unit.faction == ai_faction and unit.u_type == "worker")
        for sp_r, sp_c in spawners:
            if (sp_r, sp_c) in self.units:
                continue
            gold = self.factions[ai_faction]["gold"]
            extra_tax = SUPPLY_TAX_PER_UNIT if army_now >= SUPPLY_LIMIT else 0.0

            def _is_spawn_safe(u_key: str) -> bool:
                c_val = float(UNIT_STATS[u_key]["cost"])
                u_upk = float(UNIT_STATS[u_key]["upkeep"]) + extra_tax
                rem_gold = gold - c_val
                if rem_gold < 0.0:
                    return False
                if net_now >= AUTO_SPAWN_NET_INCOME_THRESHOLD:
                    return True
                proj_net = net_now - u_upk
                runway_gold = rem_gold + float(DEFICIT_RUNWAY_TURNS) * proj_net
                if rem_gold >= MIN_GOLD_RESERVE_FOR_DEFICIT_SPAWN and runway_gold >= 5.0:
                    return True
                if proj_net >= 0.10:
                    return True
                if u_key != "worker" and army_now <= 3 and proj_net >= -0.35 and runway_gold >= 2.0:
                    return True
                return False

            choice = None
            if w_cnt < 2 and _is_spawn_safe("worker"):
                choice = "worker"
                w_cnt += 1
            elif _is_spawn_safe("archer") and random.random() < 0.45:
                choice = "archer"
            elif _is_spawn_safe("warrior"):
                choice = "warrior"
            elif w_cnt < MAX_WORKERS_PER_FACTION and _is_spawn_safe("worker") and random.random() < 0.40:
                choice = "worker"
                w_cnt += 1

            if choice:
                c_val = float(UNIT_STATS[choice]["cost"])
                self.factions[ai_faction]["gold"] = round(self.factions[ai_faction]["gold"] - c_val, 4)
                self.units[(sp_r, sp_c)] = Unit(sp_r, sp_c, ai_faction, choice, ready=False)
                self.territory[sp_r, sp_c] = ai_faction
                army_now += 1
                net_now -= (float(UNIT_STATS[choice]["upkeep"]) + extra_tax)

        self._bot_disband_deficit_units_during_turn(ai_faction)
        self._log(self._tr(lang, "messages", "ai_turn_summary", turn=self.turn, moves=moves_cnt, atks=atks_cnt))

    def apply_player_action(
        self,
        faction: int,
        action_type: str,
        r: Optional[int] = None,
        c: Optional[int] = None,
        param: Optional[str] = None,
        lang: str = "en",
    ) -> bool:
        if action_type == "set_lang":
            return False
        if action_type == "surrender":
            self.surrender_faction(faction, lang=lang, is_disconnect=False)
            return True
        if action_type == "select_tile":
            if r is not None and c is not None and 0 <= int(r) < self.grid_size and 0 <= int(c) < self.grid_size:
                self.selected_by_faction[faction] = {
                    "pos": [int(r), int(c)],
                    "valid_moves": [],
                    "valid_attacks": [],
                }
                self._recompute_selection(faction)
            return False

        if self.match_finished or self.current_turn_faction != faction or not self.factions.get(faction, {}).get("alive"):
            return False

        if action_type == "end_turn":
            for u in self.units.values():
                if u.faction == faction and u.ready and not u.moved and not u.attacked and u.hp < u.max_hp:
                    gain = min(u.max_hp - u.hp, u.max_hp * HEAL_PCT)
                    u.hp = round(u.hp + gain, 4)
                if u.faction == faction:
                    u.ready = False
            self._advance_turn_and_round(lang)
            return True

        sel = self.selected_by_faction.get(faction)
        if not sel:
            return False
        sr, sc = sel["pos"]
        u = self.units.get((sr, sc))
        st = self.structs.get((sr, sc))

        if action_type in ("order_tile", "move"):
            if r is None or c is None:
                return False
            tr_pos, tc_pos = int(r), int(c)
            self._recompute_selection(faction)
            v_moves = sel.get("valid_moves", [])
            v_atks = sel.get("valid_attacks", [])

            if [tr_pos, tc_pos] in v_atks:
                if u and u.faction == faction and u.ready and not u.attacked:
                    dealt = self._apply_damage_at(faction, tr_pos, tc_pos, u.dmg, u_attacker=u)
                    u.attacked = True
                    u.ready = False
                    self._log(self._tr(lang, "messages", "player_attack", dmg=dealt, r=tr_pos, c=tc_pos))
                    self._recompute_selection(faction)
                    return True
                if st and st.owner == faction and st.s_type == 1 and st.ready:
                    dealt = self._apply_damage_at(faction, tr_pos, tc_pos, st.dmg)
                    st.ready = False
                    self._log(self._tr(lang, "messages", "player_attack", dmg=dealt, r=tr_pos, c=tc_pos))
                    self._recompute_selection(faction)
                    return True
                return False

            if [tr_pos, tc_pos] in v_moves and u and u.faction == faction and u.ready and not u.moved:
                move_paths = self._get_valid_move_paths(u)
                chosen_path = move_paths.get((tr_pos, tc_pos), [(tr_pos, tc_pos)])
                del self.units[(sr, sc)]
                self._capture_along_path(u, (sr, sc), chosen_path)
                u.r, u.c = tr_pos, tc_pos
                u.moved = True
                self.units[(tr_pos, tc_pos)] = u
                sel["pos"] = [tr_pos, tc_pos]
                self._recompute_selection(faction)
                if not sel["valid_attacks"]:
                    u.ready = False
                u_name = self._tr(lang, "units", u.u_type)
                self._log(self._tr(lang, "messages", "player_move", unit=u_name, r=tr_pos, c=tc_pos))
                return True

        elif action_type == "heal":
            if u and u.faction == faction and u.ready and not u.moved and not u.attacked and u.hp < u.max_hp:
                gain = min(u.max_hp - u.hp, u.max_hp * HEAL_PCT)
                u.hp = round(u.hp + gain, 4)
                u.moved = True
                u.attacked = True
                u.ready = False
                self._log(self._tr(lang, "messages", "player_heal", gained=gain))
                self._recompute_selection(faction)
                return True

        elif action_type == "harvest":
            if u and u.faction == faction and u.u_type == "worker" and u.ready and not u.moved and not u.attacked:
                tile_y = self._effective_tile_yield(u.r, u.c)
                if tile_y > 0:
                    bonus = round(tile_y * 1.5, 4)
                    self.factions[faction]["gold"] = round(min(MAX_GOLD, self.factions[faction]["gold"] + bonus), 4)
                    u.gold_harvested += bonus
                    u.moved = True
                    u.attacked = True
                    u.ready = False
                    self._log(self._tr(lang, "messages", "player_harvest", bonus=bonus))
                    self._recompute_selection(faction)
                    return True

        elif action_type == "build":
            if not u or u.faction != faction or u.u_type != "worker" or not u.ready or u.moved or u.attacked:
                return False
            b_type = 1 if param == "tower" else 2
            cost = float(STRUCT_STATS.get(b_type, {"cost": 4.0})["cost"])
            if self.factions[faction]["gold"] + 1e-9 < cost:
                return False
            if r is not None and c is not None and 0 <= int(r) < self.grid_size and 0 <= int(c) < self.grid_size:
                cand_tiles = [(int(r), int(c))]
            else:
                cand_tiles = [
                    (u.r + dr, u.c + dc)
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))
                    if 0 <= u.r + dr < self.grid_size and 0 <= u.c + dc < self.grid_size
                ]
            for br, bc in cand_tiles:
                if max(abs(br - u.r), abs(bc - u.c)) > 1:
                    continue
                if not self._can_build_at(faction, br, bc, b_type):
                    continue
                self.factions[faction]["gold"] = round(self.factions[faction]["gold"] - cost, 4)
                self.structs[(br, bc)] = Structure(br, bc, faction, b_type, ready=False)
                self.territory[br, bc] = faction
                u.moved = True
                u.attacked = True
                u.ready = False
                u.builds_done += 1
                st_name = self._tr(lang, "structs", str(b_type))
                self._log(self._tr(lang, "messages", "player_build", struct=st_name))
                self._recompute_selection(faction)
                return True

        elif action_type == "demolish":
            target_st = self._find_demolishable_struct(u)
            if target_st:
                refund = round(target_st.cost * DEMOLISH_REFUND_RATIO, 4)
                st_name = self._tr(lang, "structs", str(target_st.s_type))
                del self.structs[(target_st.r, target_st.c)]
                self.factions[faction]["gold"] = round(min(MAX_GOLD, self.factions[faction]["gold"] + refund), 4)
                u.moved = True
                u.attacked = True
                u.ready = False
                self._log(self._tr(lang, "messages", "player_demolish", struct=st_name, refund=refund))
                self._recompute_selection(faction)
                return True

        elif action_type == "disband":
            if u and u.faction == faction:
                refund = round(u.cost * DISBAND_REFUND_RATIO, 4)
                u_name = self._tr(lang, "units", u.u_type)
                del self.units[(sr, sc)]
                self.factions[faction]["gold"] = round(min(MAX_GOLD, self.factions[faction]["gold"] + refund), 4)
                self.selected_by_faction.pop(faction, None)
                self._log(self._tr(lang, "messages", "player_disband", unit=u_name, refund=refund))
                return True

        elif action_type == "spawn":
            u_type = str(param or "worker")
            if u_type not in UNIT_STATS:
                return False
            is_my_castle = (self.factions[faction]["castle_pos"] == (sr, sc))
            is_my_barracks = (st is not None and st.owner == faction and st.s_type == 2)
            if not (is_my_castle or is_my_barracks) or (sr, sc) in self.units:
                return False
            if u_type == "worker":
                w_cnt = sum(1 for unit in self.units.values() if unit.faction == faction and unit.u_type == "worker")
                if w_cnt >= MAX_WORKERS_PER_FACTION:
                    return False
            cost = float(UNIT_STATS[u_type]["cost"])
            if self.factions[faction]["gold"] + 1e-9 >= cost:
                self.factions[faction]["gold"] = round(self.factions[faction]["gold"] - cost, 4)
                self.units[(sr, sc)] = Unit(sr, sc, faction, u_type, ready=False)
                self.territory[sr, sc] = faction
                u_name = self._tr(lang, "units", u_type)
                self._log(self._tr(lang, "messages", "player_spawn", unit=u_name))
                self._recompute_selection(faction)
                return True

        return False

    def _build_inspector(self, faction: int, lang: str) -> dict[str, Any]:
        sel = self.selected_by_faction.get(faction)
        res: dict[str, Any] = {
            "lines": [self._tr(lang, "messages", "nothing_selected"), self._tr(lang, "messages", "click_prompt")],
            "can_heal": False,
            "can_harvest": False,
            "can_build_tower": False,
            "can_build_barracks": False,
            "can_demolish": False,
            "can_disband": False,
            "can_spawn_worker": False,
            "can_spawn_warrior": False,
            "can_spawn_archer": False,
            "disband_refund_val": 0.0,
            "demolish_refund_val": 0.0,
            "valid_tower_tiles": [],
            "valid_barracks_tiles": [],
        }
        if not sel:
            return res

        sr, sc = sel["pos"]
        lines = []
        t_owner = int(self.territory[sr, sc])
        if t_owner == 0:
            owner_str = self._tr(lang, "messages", "owner_neutral")
        elif t_owner == faction:
            owner_str = self._tr(lang, "messages", "owner_player")
        else:
            owner_str = f"F{t_owner}"

        eff_y = self._effective_tile_yield(sr, sc)
        base_y = float(TILE_VALUES.get(int(self.terrain[sr, sc]), 0.0))
        if (sr, sc) in self.structs or any(fd["alive"] and fd["castle_pos"] == (sr, sc) for fd in self.factions.values()):
            lines.append(self._tr(lang, "messages", "land_built", base=base_y, owner=owner_str))
        else:
            lines.append(self._tr(lang, "messages", "land_free", eff=eff_y, owner=owner_str))

        u = self.units.get((sr, sc))
        st = self.structs.get((sr, sc))
        my_gold = self.factions.get(faction, {}).get("gold", 0.0)

        if u:
            u_name = self._tr(lang, "units", u.u_type)
            st_key = "status_ready" if (u.ready and not u.moved and not u.attacked) else ("status_can_attack" if (u.ready and not u.attacked) else "status_moved")
            lines.append(self._tr(lang, "messages", "unit_header", name=u_name, faction=f"F{u.faction}", status=self._tr(lang, "messages", st_key)))
            lines.append(self._tr(lang, "messages", "hp_line", hp=u.hp, max_hp=u.max_hp, pct=(u.hp / u.max_hp) * 100.0))
            lines.append(self._tr(lang, "messages", "stats_line", move=u.move_range, atk=u.atk_range, dmg=u.dmg))
            lines.append(self._tr(lang, "messages", "upkeep_line", upk=u.upkeep, eff=u.efficiency))
            u_ref = round(u.cost * DISBAND_REFUND_RATIO, 2)
            lines.append(self._tr(lang, "messages", "unit_refund_line", refund=u_ref, pct=DISBAND_REFUND_RATIO * 100.0, cost=u.cost))

            if u.faction == faction:
                res["disband_refund_val"] = u_ref
                res["can_disband"] = True
                if u.ready and not u.moved and not u.attacked:
                    if u.hp < u.max_hp:
                        res["can_heal"] = True
                    if u.u_type == "worker":
                        if eff_y > 0:
                            res["can_harvest"] = True
                        tow_tiles = self._get_valid_build_tiles(u, 1)
                        bar_tiles = self._get_valid_build_tiles(u, 2)
                        res["valid_tower_tiles"] = tow_tiles
                        res["valid_barracks_tiles"] = bar_tiles
                        res["can_build_tower"] = len(tow_tiles) > 0
                        res["can_build_barracks"] = len(bar_tiles) > 0
                        dem_st = self._find_demolishable_struct(u)
                        if dem_st:
                            res["can_demolish"] = True
                            res["demolish_refund_val"] = round(dem_st.cost * DEMOLISH_REFUND_RATIO, 2)

        is_my_castle = (self.factions.get(faction, {}).get("castle_pos") == (sr, sc) and self.factions.get(faction, {}).get("alive"))
        is_my_barracks = (st is not None and st.owner == faction and st.s_type == 2)

        if is_my_castle:
            c_hp = self.factions[faction]["castle_hp"]
            lines.append(self._tr(lang, "messages", "your_castle", hp=c_hp, max_hp=CASTLE_MAX_HP))
        elif st:
            st_name = self._tr(lang, "structs", str(st.s_type))
            lines.append(self._tr(lang, "messages", "struct_line", name=st_name, hp=st.hp, max_hp=st.max_hp))
            s_ref = round(st.cost * DEMOLISH_REFUND_RATIO, 2)
            lines.append(self._tr(lang, "messages", "struct_refund_line", refund=s_ref, pct=DEMOLISH_REFUND_RATIO * 100.0, cost=st.cost))

        if (is_my_castle or is_my_barracks) and u is None:
            w_cnt = sum(1 for unit in self.units.values() if unit.faction == faction and unit.u_type == "worker")
            res["can_spawn_worker"] = (w_cnt < MAX_WORKERS_PER_FACTION and my_gold + 1e-9 >= UNIT_STATS["worker"]["cost"])
            res["can_spawn_warrior"] = (my_gold + 1e-9 >= UNIT_STATS["warrior"]["cost"])
            res["can_spawn_archer"] = (my_gold + 1e-9 >= UNIT_STATS["archer"]["cost"])

        res["lines"] = lines
        return res

    def build_state_dict(
        self,
        *,
        for_faction: int,
        username: str,
        lang: str,
        base_rating: float,
        winrate: float,
        ui_text: dict[str, Any],
    ) -> dict[str, Any]:
        self._recompute_selection(for_faction)
        sel = self.selected_by_faction.get(for_faction)

        eff_grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                eff_grid[r, c] = self._effective_tile_yield(r, c)

        factions_out = {}
        for fk, fd in self.factions.items():
            tiles_cnt, inc, army_cnt, upk, net = self._compute_economy_for_faction(fk)
            factions_out[str(fk)] = {
                "controller": fd["controller"],
                "kind": fd["kind"],
                "gold": round(fd["gold"], 2),
                "tiles": tiles_cnt,
                "inc": round(inc, 2),
                "army": army_cnt,
                "upk": round(upk, 2),
                "net": round(net, 2),
                "castle_hp": round(fd["castle_hp"], 2),
                "castle_pos": list(fd["castle_pos"]),
                "alive": bool(fd["alive"]),
            }

        units_out = [
            {
                "r": u.r, "c": u.c, "faction": u.faction, "type": u.u_type,
                "hp": round(u.hp, 2), "max_hp": round(u.max_hp, 2),
                "moved": u.moved, "attacked": u.attacked, "ready": u.ready,
                "efficiency": round(u.efficiency, 2),
            }
            for u in self.units.values()
        ]
        structs_out = [
            {
                "r": st.r, "c": st.c, "owner": st.owner, "type": st.s_type,
                "hp": round(st.hp, 2), "max_hp": round(st.max_hp, 2), "ready": st.ready,
            }
            for st in self.structs.values()
        ]

        factions_median = {
            fk: (round(float(np.median(arr)), 2) if arr else 0.0)
            for fk, arr in self.stats_factions_eff.items()
        }
        curr_f = self.current_turn_faction
        curr_user = self.factions.get(curr_f, {}).get("controller", f"F{curr_f}")

        return {
            "screen": "game",
            "is_simulation": False,
            "username": username,
            "lang": lang,
            "grid_size": self.grid_size,
            "base_rating": round(float(base_rating), 2),
            "base_rating_applicable": self.max_players == 2,
            "research_eligible": self.max_players == 2,
            "winrate": round(float(winrate), 2),
            "turn": self.turn,
            "max_turns": self.max_turns,
            "my_faction": for_faction,
            "my_alive": self.factions.get(for_faction, {}).get("alive", False),
            "current_turn_faction": curr_f,
            "current_turn_user": curr_user,
            "is_my_turn": (curr_f == for_faction and not self.match_finished),
            "match_finished": self.match_finished,
            "winner_faction": self.winner_faction,
            "winner_name": self.winner_name,
            "active_gen_label": self.active_gen_label,
            "active_rating": round(self.active_rating, 2),
            "is_training_new_gen": self.is_training_new_gen,
            "last_evolution_report": self.last_evolution_report,
            "factions": factions_out,
            "terrain": self.terrain.tolist(),
            "territory": self.territory.tolist(),
            "eff_yields": np.round(eff_grid, 2).tolist(),
            "units": units_out,
            "structs": structs_out,
            "selected_pos": sel["pos"] if sel else None,
            "valid_moves": sel["valid_moves"] if sel else [],
            "valid_attacks": sel["valid_attacks"] if sel else [],
            "ai_traces": self.ai_traces,
            "event_log": self.event_log,
            "inspector": self._build_inspector(for_faction, lang),
            "stats": {
                "turns": self.stats_turns,
                "factions_eff": self.stats_factions_eff,
                "factions_median": factions_median,
                "player_eff": self.stats_factions_eff.get(str(for_faction), [0.0]),
                "ai_eff": self.stats_factions_eff.get("1", [0.0]),
                "player_median": factions_median.get(str(for_faction), 0.0),
                "ai_median": factions_median.get("1", 0.0),
            },
            "config": {
                "min_training_eff": MIN_TRAINING_EFFICIENCY,
                "disband_ratio": DISBAND_REFUND_RATIO,
                "demolish_ratio": DEMOLISH_REFUND_RATIO,
                "unit_stats": UNIT_STATS,
                "struct_stats": {str(k): v for k, v in STRUCT_STATS.items()},
            },
            "ui_text": ui_text,
        }
