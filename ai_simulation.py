from __future__ import annotations

import json
import os
import threading
from typing import Optional

from game_config import (
    DEMOLISH_REFUND_RATIO,
    DISBAND_REFUND_RATIO,
    GRID_SIZE,
    MAX_STEPS,
    MIN_TRAINING_EFFICIENCY,
    POOL_DIR,
    STRUCT_STATS,
    UNIT_STATS,
)
from neuroplayer_runtime import GLOBAL_NEUROPLAYER_RUNTIME

SIM_LOCK = threading.RLock()
SIM_PERSIST_FILE = os.path.join(POOL_DIR, "sim_persist.json")


class SimulationSession:
    def __init__(
        self,
        username: str,
        num_players: int = 2,
        ai_mode: str = "neuroplayer",
        step_delay: float = 0.50,
    ):
        self.username = str(username)
        self.num_players = 4 if int(num_players) == 4 else 2
        self.ai_mode = "bot" if str(ai_mode).strip().lower() == "bot" else "neuroplayer"
        self.research_eligible = (self.num_players == 2)
        self.dda_enabled = (self.num_players == 2)
        self.paused = False
        self.skip_evo_wait = True
        self.step_delay = round(max(0.0, min(10.0, float(step_delay))), 2)

        self.matches_played = 0
        self.f1_wins = 0
        self.f2_wins = 0
        self.faction_wins = {str(f): 0 for f in range(1, self.num_players + 1)}
        self.selected_pos: Optional[list[int]] = None
        self.history: list[dict] = []
        self.cursor = 0
        self.is_training_new_gen = False
        self.last_evolution_report = None
        self.match_finished = False
        self.winner_faction: Optional[int] = None
        self.winner_name = ""
        self.active_gen_label = ""
        self.active_rating = 0.0
        self.session = None
        self.slot_entries: dict[int, dict] = {}
        self.lang = "en"

        if self.research_eligible:
            self._load_persisted_stats()
        self._start_new_match()

    def _load_persisted_stats(self):
        if not self.research_eligible or not os.path.exists(SIM_PERSIST_FILE):
            return
        try:
            with open(SIM_PERSIST_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            u_data = data.get(self.username) or data.get("_global")
            if isinstance(u_data, dict):
                self.matches_played = int(u_data.get("matches_played", 0))
                self.f1_wins = int(u_data.get("f1_wins", 0))
                self.f2_wins = int(u_data.get("f2_wins", 0))
                self.faction_wins["1"] = self.f1_wins
                self.faction_wins["2"] = self.f2_wins
                self.step_delay = round(max(0.0, min(10.0, float(u_data.get("step_delay", self.step_delay)))), 2)
        except Exception:
            pass

    def _save_persisted_stats(self):
        if not self.research_eligible:
            return
        try:
            os.makedirs(POOL_DIR, exist_ok=True)
            data = {}
            if os.path.exists(SIM_PERSIST_FILE):
                try:
                    with open(SIM_PERSIST_FILE, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception:
                    data = {}
            payload = {
                "matches_played": int(self.matches_played),
                "f1_wins": int(self.f1_wins),
                "f2_wins": int(self.f2_wins),
                "step_delay": round(float(self.step_delay), 2),
                "rating_scope": "1v1",
            }
            data[self.username] = payload
            data["_global"] = payload
            tmp_path = f"{SIM_PERSIST_FILE}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, SIM_PERSIST_FILE)
        except Exception:
            pass

    @property
    def f1_winrate(self) -> Optional[float]:
        if not self.research_eligible:
            return None
        total = self.f1_wins + self.f2_wins
        if total <= 0:
            return 50.00
        return round((self.f1_wins / total) * 100.00, 2)

    @property
    def f2_winrate(self) -> Optional[float]:
        if not self.research_eligible:
            return None
        total = self.f1_wins + self.f2_wins
        if total <= 0:
            return 50.00
        return round((self.f2_wins / total) * 100.00, 2)

    def _select_simulation_slots(self) -> list[dict]:
        from web_server import select_ai_opponent, select_four_player_opponent

        slots = []
        used_ids: set[str] = set()
        self.slot_entries = {}
        target_rating = 10.0
        if self.research_eligible and (self.f1_wins + self.f2_wins) > 0:
            diff = (self.f1_winrate or 50.0) - 50.0
            target_rating = round(max(10.0, 50.0 - diff * 0.5), 2)

        for f in range(1, self.num_players + 1):
            if self.num_players == 4:
                entry = select_four_player_opponent(ai_mode=self.ai_mode, exclude_ids=used_ids)
            else:
                entry = select_ai_opponent(
                    target_rating,
                    ai_mode=self.ai_mode,
                    exclude_ids=used_ids,
                )
            aid = entry.get("agent_id")
            if aid:
                used_ids.add(str(aid))
            self.slot_entries[f] = entry
            lbl = entry.get("label", f"AI-{f}")
            slots.append({
                "faction": f,
                "kind": "ai",
                "username": lbl,
                "ai_rating": float(entry.get("rating") or 0.0),
                "ai_entry": entry,
            })
        return slots

    def _start_new_match(self):
        from web_server import GameSession

        slots = self._select_simulation_slots()
        self.session = GameSession(
            room_id=f"sim_{self.num_players}p_{self.matches_played + 1}",
            max_players=self.num_players,
            slots_config=slots,
            auto_run_ai=False,
        )
        if self.session.turn_order:
            offset = self.matches_played % len(self.session.turn_order)
            self.session.turn_order = self.session.turn_order[offset:] + self.session.turn_order[:offset]
            self.session.turn_idx = 0

        labels = [self.slot_entries[f].get("label", f"F{f}") for f in range(1, self.num_players + 1)]
        self.active_gen_label = " vs ".join(labels)
        if self.research_eligible:
            ratings = [float(self.slot_entries[f].get("rating") or 0.0) for f in (1, 2)]
            self.active_rating = round(sum(ratings) / len(ratings), 2) if ratings else 0.0
        else:
            self.active_rating = 0.0

        self.match_finished = False
        self.winner_faction = None
        self.winner_name = ""
        self.session._log(f"Sim #{self.matches_played + 1} ({self.num_players}P, {self.ai_mode}): {self.active_gen_label}")

        self.history = [self._create_snapshot()]
        self.cursor = 0

    def _finish_simulation_match(self, winner_faction: int):
        if self.match_finished:
            return
        self.match_finished = True
        self.winner_faction = int(winner_faction)
        w_entry = self.slot_entries.get(self.winner_faction, {})
        self.winner_name = str(w_entry.get("label", f"F{self.winner_faction}"))
        self.matches_played += 1
        wf_key = str(self.winner_faction)
        self.faction_wins[wf_key] = int(self.faction_wins.get(wf_key, 0)) + 1

        if self.research_eligible:
            if self.winner_faction == 1:
                self.f1_wins += 1
            elif self.winner_faction == 2:
                self.f2_wins += 1
            self._save_persisted_stats()
            self.session._log(
                f"Winner: F{self.winner_faction} ({self.winner_name}) | F1 WR: {self.f1_winrate:.2f}%"
            )
            e1 = self.slot_entries.get(1, {})
            e2 = self.slot_entries.get(2, {})
            if (
                e1.get("origin") == "neuroplayer"
                and e2.get("origin") == "neuroplayer"
                and e1.get("agent_id")
                and e2.get("agent_id")
                and e1.get("agent_id") != e2.get("agent_id")
            ):
                winner_aid = e1["agent_id"] if self.winner_faction == 1 else e2["agent_id"]
                action_counts = {
                    e1["agent_id"]: self.session.action_counts.get(1, [0] * 30),
                    e2["agent_id"]: self.session.action_counts.get(2, [0] * 30),
                }
                GLOBAL_NEUROPLAYER_RUNTIME.record_1v1_match_if_writable(
                    agent_ids=[e1["agent_id"], e2["agent_id"]],
                    winner_id=winner_aid,
                    game_length=int(self.session.turn),
                    action_counts=action_counts,
                )
        else:
            self.session._log(f"4P Match finished - Winner: F{self.winner_faction} ({self.winner_name})")

    def _create_snapshot(self) -> dict:
        st = self.session.get_state(for_faction=0, username=self.username, lang=self.lang)
        return {
            "turn": st["turn"],
            "current_turn_faction": st["current_turn_faction"],
            "current_turn_user": st["current_turn_user"],
            "match_finished": bool(self.match_finished or st["match_finished"]),
            "winner_faction": self.winner_faction if self.winner_faction is not None else st["winner_faction"],
            "winner_name": self.winner_name or st["winner_name"],
            "factions": st["factions"],
            "terrain": st["terrain"],
            "territory": st["territory"],
            "eff_yields": st["eff_yields"],
            "units": st["units"],
            "structs": st["structs"],
            "ai_traces": list(st["ai_traces"]),
            "event_log": list(st["event_log"]),
            "stats": st["stats"],
            "grid_size": st.get("grid_size", GRID_SIZE),
        }

    def step_forward(self, is_auto: bool = False):
        if is_auto and self.paused:
            return
        if self.cursor < len(self.history) - 1:
            self.cursor += 1
            return
        if self.match_finished:
            self._start_new_match()
            return
        self.session.execute_single_simulation_turn(lang=self.lang)
        if self.session.match_finished:
            self._finish_simulation_match(self.session.winner_faction or 1)
        self.history.append(self._create_snapshot())
        if len(self.history) > 60:
            self.history.pop(0)
        self.cursor = len(self.history) - 1

    def step_backward(self):
        self.paused = True
        if self.cursor > 0:
            self.cursor -= 1

    def toggle_pause(self):
        self.paused = not self.paused

    def build_state_payload(self, base_rating: float, ui_text: dict, lang: str) -> dict:
        self.lang = lang
        snap = self.history[self.cursor]
        inspector = {
            "lines": [],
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
        if self.selected_pos is not None and self.session is not None:
            self.session.selected_by_faction[0] = {
                "pos": list(self.selected_pos),
                "valid_moves": [],
                "valid_attacks": [],
            }
            inspector = self.session._build_inspector(0, lang)

        return {
            "screen": "game",
            "is_simulation": True,
            "sim_num_players": self.num_players,
            "sim_ai_mode": self.ai_mode,
            "research_eligible": self.research_eligible,
            "dda_enabled": self.dda_enabled,
            "base_rating_applicable": self.research_eligible,
            "sim_paused": self.paused,
            "sim_skip_evo_wait": True,
            "sim_waiting_for_evo": False,
            "sim_step_delay": self.step_delay,
            "sim_cursor": self.cursor,
            "sim_history_len": len(self.history),
            "sim_matches": self.matches_played,
            "sim_faction_wins": dict(self.faction_wins),
            "sim_f1_wins": self.f1_wins if self.research_eligible else None,
            "sim_f2_wins": self.f2_wins if self.research_eligible else None,
            "sim_f1_winrate": self.f1_winrate,
            "sim_f2_winrate": self.f2_winrate,
            "sim_f1_comp": None,
            "sim_f2_comp": None,
            "username": self.username,
            "lang": lang,
            "base_rating": round(float(base_rating), 2),
            "winrate": self.f1_winrate if self.f1_winrate is not None else 0.0,
            "turn": snap["turn"],
            "max_turns": int(MAX_STEPS),
            "grid_size": snap.get("grid_size", GRID_SIZE),
            "my_faction": 0,
            "my_alive": True,
            "current_turn_faction": snap["current_turn_faction"],
            "current_turn_user": snap["current_turn_user"],
            "is_my_turn": False,
            "match_finished": snap["match_finished"],
            "winner_faction": snap["winner_faction"],
            "winner_name": snap["winner_name"],
            "active_gen_label": self.active_gen_label,
            "active_rating": self.active_rating,
            "is_training_new_gen": False,
            "last_evolution_report": None,
            "factions": snap["factions"],
            "terrain": snap["terrain"],
            "territory": snap["territory"],
            "eff_yields": snap["eff_yields"],
            "units": snap["units"],
            "structs": snap["structs"],
            "selected_pos": self.selected_pos,
            "valid_moves": [],
            "valid_attacks": [],
            "ai_traces": snap["ai_traces"],
            "event_log": snap["event_log"],
            "inspector": inspector,
            "stats": snap["stats"],
            "config": {
                "min_training_eff": MIN_TRAINING_EFFICIENCY,
                "disband_ratio": DISBAND_REFUND_RATIO,
                "demolish_ratio": DEMOLISH_REFUND_RATIO,
                "unit_stats": UNIT_STATS,
                "struct_stats": {str(k): v for k, v in STRUCT_STATS.items()},
            },
            "ui_text": ui_text,
        }


class SimulationManager:
    sessions: dict[str, SimulationSession] = {}

    @staticmethod
    def has_active(username: str) -> bool:
        with SIM_LOCK:
            return username in SimulationManager.sessions

    @staticmethod
    def start_for_user(username: str, num_players: int = 2, ai_mode: str = "neuroplayer"):
        with SIM_LOCK:
            SimulationManager.sessions[username] = SimulationSession(
                username,
                num_players=num_players,
                ai_mode=ai_mode,
            )

    @staticmethod
    def stop_for_user(username: str):
        with SIM_LOCK:
            SimulationManager.sessions.pop(username, None)

    @staticmethod
    def handle_action(
        username: str,
        action: str,
        r: Optional[int] = None,
        c: Optional[int] = None,
        param: Optional[str] = None,
        num_players: Optional[int] = None,
        ai_mode: Optional[str] = None,
    ):
        with SIM_LOCK:
            if action == "stop":
                SimulationManager.sessions.pop(username, None)
                return
            if action == "start" or username not in SimulationManager.sessions:
                players = 4 if int(num_players or 2) == 4 else 2
                mode = str(ai_mode or "neuroplayer")
                if param and ":" in str(param):
                    p_parts = str(param).split(":", 1)
                    if p_parts[0] in ("2", "4"):
                        players = int(p_parts[0])
                    if p_parts[1] in ("neuroplayer", "bot"):
                        mode = p_parts[1]
                SimulationManager.sessions[username] = SimulationSession(
                    username,
                    num_players=players,
                    ai_mode=mode,
                )
                if action == "start":
                    return
            sess = SimulationManager.sessions.get(username)
            if not sess:
                return
            if action == "auto_step":
                sess.step_forward(is_auto=True)
            elif action == "next":
                sess.step_forward(is_auto=False)
            elif action == "prev":
                sess.step_backward()
            elif action == "pause_toggle":
                sess.toggle_pause()
            elif action == "set_skip_evo_wait":
                sess.skip_evo_wait = (str(param).lower() in ("1", "true", "yes"))
            elif action == "set_delay":
                try:
                    val = float(param) if param is not None else 0.50
                    sess.step_delay = round(max(0.0, min(10.0, val)), 2)
                    sess._save_persisted_stats()
                except Exception:
                    pass
            elif action == "select_tile":
                g_size = sess.session.grid_size if sess.session is not None else GRID_SIZE
                if r is not None and c is not None and 0 <= int(r) < g_size and 0 <= int(c) < g_size:
                    sess.selected_pos = [int(r), int(c)]
                else:
                    sess.selected_pos = None

    @staticmethod
    def get_user_state(username: str, base_rating: float, ui_text: dict, lang: str) -> Optional[dict]:
        with SIM_LOCK:
            sess = SimulationManager.sessions.get(username)
            if not sess:
                return None
            return sess.build_state_payload(base_rating=base_rating, ui_text=ui_text, lang=lang)
