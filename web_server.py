"""HTTP & local desktop API server for AI Strategy.

Game mechanics live in the unified, FastAPI-free CoreGameEngine (game_engine.py).
Model updates are hot-reloaded live from ModelHubClient without updating the app.
Voluntary PC background training is managed cleanly by VolunteerTrainingManager.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Optional
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel
import uvicorn

import game_config as cfg
from ai_simulation import SimulationManager
from atomic_io import atomic_write_json
from game_engine import (
    CoreGameEngine,
    GRID_SIZE,
    Structure,
    Unit,
)
from model_hub import GLOBAL_MODEL_HUB
from neuroplayer_runtime import GLOBAL_NEUROPLAYER_RUNTIME
from rating_scope import apply_player_match_result
from volunteer_trainer import GLOBAL_VOLUNTEER_TRAINER

APP_ROOT = Path(sys._MEIPASS).resolve() if getattr(sys, "_MEIPASS", None) else Path(__file__).resolve().parent
STATIC_DIR = APP_ROOT / "static"
TEMPLATE_DIR = APP_ROOT / "templates"
LOCALES_DIR = APP_ROOT / "locales"
DESKTOP_MODE = os.environ.get("AI_STRATEGY_DESKTOP", "0").strip() == "1"

POOL_DIR = getattr(cfg, "POOL_DIR", "./selfplay_pool/")
USERS_DB_FILE = getattr(cfg, "USERS_DB_FILE", os.path.join(POOL_DIR, "users_db.json"))
DESKTOP_USER_FILE = os.path.join(POOL_DIR, "desktop_user.json")
PLAYER_INITIAL_RATING = float(getattr(cfg, "PLAYER_INITIAL_RATING", 10.00))

app = FastAPI(title="AI Strategy", docs_url=None if DESKTOP_MODE else "/docs", redoc_url=None)
os.makedirs(POOL_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

USERS_LOCK = threading.Lock()
ROOMS_LOCK = threading.Lock()
LOCALE_CACHE: dict[str, dict] = {}
DISCONNECT_TIMEOUT_SECONDS = 65.0


def select_four_player_opponent(ai_mode: str = "neuroplayer", exclude_ids: set[str] | None = None) -> dict:
    mode = "bot" if str(ai_mode or "neuroplayer").strip().lower() == "bot" else "neuroplayer"
    if mode == "neuroplayer":
        picked = GLOBAL_NEUROPLAYER_RUNTIME.select_opponent(num_players=4, exclude_ids=exclude_ids)
        if picked is not None:
            return picked
    return {
        "gen_id": "builtin_4p_heuristic",
        "label": "Tactical Bot",
        "filename": "",
        "rating": 0.0,
        "origin": "built_in_heuristic",
        "training_group": "4p",
    }


def select_ai_opponent(player_rating: float, ai_mode: str = "neuroplayer", exclude_ids: set[str] | None = None) -> dict:
    mode = "bot" if str(ai_mode or "neuroplayer").strip().lower() == "bot" else "neuroplayer"
    if mode == "neuroplayer":
        picked = GLOBAL_NEUROPLAYER_RUNTIME.select_opponent(
            num_players=2,
            player_rating=float(player_rating),
            exclude_ids=exclude_ids,
        )
        if picked is not None:
            return picked
    return {
        "gen_id": "builtin_1v1_heuristic",
        "label": "Tactical Bot",
        "filename": "",
        "rating": float(PLAYER_INITIAL_RATING),
        "origin": "built_in_heuristic",
        "training_group": "1v1",
    }


def load_locale(lang: str) -> dict:
    lang_key = "uk" if str(lang).lower().startswith("uk") else "en"
    path = os.path.join(str(LOCALES_DIR), f"{lang_key}.json")
    try:
        mtime = os.path.getmtime(path)
        cached = LOCALE_CACHE.get(lang_key)
        if cached and cached["mtime"] == mtime:
            return cached["data"]
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        LOCALE_CACHE[lang_key] = {"mtime": mtime, "data": data}
        return data
    except Exception:
        return {"units": {}, "structs": {}, "messages": {}, "ui": {}}


def tr(lang: str, category: str, key: str, **kwargs) -> str:
    data = load_locale(lang)
    template = data.get(category, {}).get(key, key)
    if kwargs:
        try:
            return template.format(**kwargs)
        except Exception:
            return template
    return template


def clean_for_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(x) for x in obj]
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return round(val, 4)
    if isinstance(obj, np.ndarray):
        return clean_for_json(obj.tolist())
    return obj


class UserProfileManager:
    @staticmethod
    def _hash_password(password: str) -> str:
        return hashlib.sha256(password.encode("utf-8")).hexdigest()

    @staticmethod
    def _load_unlocked() -> dict:
        if not os.path.exists(USERS_DB_FILE):
            return {}
        try:
            with open(USERS_DB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _save_unlocked(db: dict):
        atomic_write_json(USERS_DB_FILE, clean_for_json(db), ensure_ascii=False, indent=2, attempts=40)

    @staticmethod
    def generate_guest_name() -> str:
        with USERS_LOCK:
            db = UserProfileManager._load_unlocked()
            for _ in range(100):
                cand = f"Commander_{random.randint(100, 999)}"
                if cand not in db:
                    return cand
            return f"Commander_{uuid.uuid4().hex[:5]}"

    @staticmethod
    def authenticate(mode: str, username: str, password: str, lang: str = "en") -> tuple[bool, str, dict]:
        uname = str(username or "").strip()
        pwd = str(password or "").strip()

        if mode == "guest":
            if not uname:
                uname = UserProfileManager.generate_guest_name()
            with USERS_LOCK:
                db = UserProfileManager._load_unlocked()
                existing = db.get(uname)
                if existing and existing.get("is_registered"):
                    uname = UserProfileManager.generate_guest_name()
                prof = db.get(uname, {
                    "username": uname,
                    "is_registered": False,
                    "base_rating": float(PLAYER_INITIAL_RATING),
                    "matches": 0,
                    "wins": 0,
                    "lang": lang,
                })
                prof["lang"] = lang
                db[uname] = prof
                UserProfileManager._save_unlocked(db)
            return True, "", prof

        if len(uname) < 2 or len(uname) > 28:
            return False, "Username must be between 2 and 28 characters.", {}
        if len(pwd) < 3:
            return False, "Password must be at least 3 characters.", {}

        pwd_hash = UserProfileManager._hash_password(pwd)
        with USERS_LOCK:
            db = UserProfileManager._load_unlocked()
            existing = db.get(uname)
            if mode == "register":
                if existing and existing.get("is_registered"):
                    return False, "Username is already registered. Please log in.", {}
                prof = {
                    "username": uname,
                    "password_hash": pwd_hash,
                    "is_registered": True,
                    "base_rating": float(existing.get("base_rating", PLAYER_INITIAL_RATING)) if existing else float(PLAYER_INITIAL_RATING),
                    "matches": int(existing.get("matches", 0)) if existing else 0,
                    "wins": int(existing.get("wins", 0)) if existing else 0,
                    "lang": lang,
                }
                db[uname] = prof
                UserProfileManager._save_unlocked(db)
                return True, "", prof
            if mode == "login":
                if not existing or not existing.get("is_registered"):
                    return False, "Account not found. Please register first.", {}
                if existing.get("password_hash") != pwd_hash:
                    return False, "Invalid password.", {}
                existing["lang"] = lang
                db[uname] = existing
                UserProfileManager._save_unlocked(db)
                return True, "", existing
        return False, "Unknown auth mode.", {}

    @staticmethod
    def get_profile(username: str) -> dict:
        uname = str(username or "").strip()
        with USERS_LOCK:
            db = UserProfileManager._load_unlocked()
            if uname not in db:
                prof = {
                    "username": uname,
                    "is_registered": False,
                    "base_rating": float(PLAYER_INITIAL_RATING),
                    "matches": 0,
                    "wins": 0,
                    "lang": "en",
                }
                db[uname] = prof
                UserProfileManager._save_unlocked(db)
                return dict(prof)
            return dict(db[uname])

    @staticmethod
    def update_profile(username: str, profile_data: dict):
        uname = str(username).strip()
        if not uname or uname.startswith("__"):
            return
        with USERS_LOCK:
            db = UserProfileManager._load_unlocked()
            existing = db.get(uname, {})
            merged = dict(existing)
            merged.update(clean_for_json(profile_data))
            if existing.get("password_hash") and not merged.get("password_hash"):
                merged["password_hash"] = existing["password_hash"]
                merged["is_registered"] = True
            db[uname] = merged
            UserProfileManager._save_unlocked(db)


def _on_session_match_finished(engine: CoreGameEngine, winner_faction: int):
    for fk, fd in engine.factions.items():
        if fd["kind"] != "human":
            continue
        uname = fd["controller"]
        prof = UserProfileManager.get_profile(uname)
        won = (fk == winner_faction)
        apply_player_match_result(
            prof,
            won=won,
            num_players=engine.max_players,
            initial_rating=PLAYER_INITIAL_RATING,
        )
        UserProfileManager.update_profile(uname, prof)


class GameSession(CoreGameEngine):
    def __init__(self, room_id: str, max_players: int, slots_config: list, auto_run_ai: bool = True):
        super().__init__(
            room_id=room_id,
            max_players=max_players,
            slots_config=slots_config,
            auto_run_ai=auto_run_ai,
            translate_fn=tr,
            agent_resolver=GLOBAL_NEUROPLAYER_RUNTIME.get_agent,
            on_match_finished=_on_session_match_finished,
        )

    def apply_player_action(self, faction: int, action_type: str, r=None, c=None, param=None, lang: str = "en") -> dict:
        if action_type == "set_lang":
            return self.get_state(for_faction=faction, lang=str(param or lang))
        super().apply_player_action(faction, action_type, r=r, c=c, param=param, lang=lang)
        return self.get_state(for_faction=faction, lang=lang)

    def get_state(self, for_faction: int, username: str = "", lang: str = "en") -> dict:
        prof = UserProfileManager.get_profile(username) if username else {"base_rating": PLAYER_INITIAL_RATING, "matches": 0, "wins": 0}
        matches = int(prof.get("matches", 0))
        wins = int(prof.get("wins", 0))
        winrate = (wins / matches * 100.0) if matches > 0 else 0.0
        state = self.build_state_dict(
            for_faction=for_faction,
            username=username,
            lang=lang,
            base_rating=float(prof.get("base_rating", PLAYER_INITIAL_RATING)),
            winrate=winrate,
            ui_text=load_locale(lang).get("ui", {}),
        )
        return clean_for_json(state)


class Room:
    def __init__(
        self,
        room_id: str,
        name: str,
        host: str,
        max_players: int,
        is_private: bool = False,
        password: str = "",
        fill_ai: bool = True,
        ai_mode: str = "neuroplayer",
    ):
        self.room_id = room_id
        self.name = name or f"Room #{room_id[:4]}"
        self.host = host
        self.max_players = 4 if int(max_players) == 4 else 2
        self.ai_mode = "bot" if str(ai_mode or "neuroplayer").strip().lower() == "bot" else "neuroplayer"
        self.is_private = bool(is_private)
        self.password = str(password or "")
        self.status = "waiting"
        self.session: Optional[GameSession] = None
        self.last_seen = {host: time.time()}
        self.slots = []

        host_prof = UserProfileManager.get_profile(host)
        host_rating = float(host_prof.get("base_rating", PLAYER_INITIAL_RATING))
        used_ai_ids: set[str] = set()

        for f in range(1, self.max_players + 1):
            if f == 2:
                self.slots.append({"faction": f, "kind": "human", "username": host, "ai_rating": 0.0, "ai_entry": None})
            elif fill_ai:
                ai_entry = (
                    select_four_player_opponent(ai_mode=self.ai_mode, exclude_ids=used_ai_ids)
                    if self.max_players == 4
                    else select_ai_opponent(host_rating, ai_mode=self.ai_mode, exclude_ids=used_ai_ids)
                )
                if ai_entry.get("agent_id"):
                    used_ai_ids.add(str(ai_entry["agent_id"]))
                ai_lbl = f"AI [{ai_entry.get('label', 'Tactical Bot')}]"
                self.slots.append({
                    "faction": f,
                    "kind": "ai",
                    "username": ai_lbl,
                    "ai_rating": float(ai_entry.get("rating") or 0.0),
                    "ai_entry": ai_entry,
                })
            else:
                self.slots.append({"faction": f, "kind": "empty", "username": "", "ai_rating": 0.0, "ai_entry": None})


class RoomManager:
    rooms: dict[str, Room] = {}
    user_to_room: dict[str, str] = {}

    @staticmethod
    def _sync_volunteer_game_state():
        any_active_human_match = any(
            rm.status == "playing" and rm.session is not None and not rm.session.match_finished
            for rm in RoomManager.rooms.values()
        )
        GLOBAL_VOLUNTEER_TRAINER.notify_match_activity(any_active_human_match)

    @staticmethod
    def touch_user(username: str):
        rid = RoomManager.user_to_room.get(username)
        if rid and rid in RoomManager.rooms:
            RoomManager.rooms[rid].last_seen[username] = time.time()

    @staticmethod
    def check_disconnects():
        now = time.time()
        for rid, rm in list(RoomManager.rooms.items()):
            for s in rm.slots:
                if s["kind"] == "human":
                    u = s["username"]
                    if now - rm.last_seen.get(u, now) > DISCONNECT_TIMEOUT_SECONDS:
                        RoomManager._remove_user_from_room_unlocked(u, is_disconnect=True)

    @staticmethod
    def _remove_user_from_room_unlocked(username: str, is_disconnect: bool = False):
        rid = RoomManager.user_to_room.pop(username, None)
        if not rid or rid not in RoomManager.rooms:
            RoomManager._sync_volunteer_game_state()
            return
        rm = RoomManager.rooms[rid]
        rm.last_seen.pop(username, None)

        user_faction = None
        for s in rm.slots:
            if s["kind"] == "human" and s["username"] == username:
                user_faction = s["faction"]
                s["kind"] = "empty"
                s["username"] = ""
                break

        if rm.status == "playing" and rm.session and user_faction is not None:
            rm.session.surrender_faction(user_faction, is_disconnect=is_disconnect)
            if rm.session.match_finished:
                rm.status = "finished"

        remaining_humans = [s["username"] for s in rm.slots if s["kind"] == "human" and s["username"]]
        if not remaining_humans:
            RoomManager.rooms.pop(rid, None)
        elif rm.host == username:
            rm.host = remaining_humans[0]
        RoomManager._sync_volunteer_game_state()

    @staticmethod
    def build_user_state(username: str, lang: str = "en") -> dict:
        prof = UserProfileManager.get_profile(username)
        lang_code = lang or prof.get("lang", "en")

        sim_state = SimulationManager.get_user_state(
            username=username,
            base_rating=float(prof.get("base_rating", PLAYER_INITIAL_RATING)),
            ui_text=load_locale(lang_code).get("ui", {}),
            lang=lang_code,
        )
        if sim_state is not None:
            return clean_for_json(sim_state)

        RoomManager.check_disconnects()
        RoomManager.touch_user(username)

        rid = RoomManager.user_to_room.get(username)
        if not rid or rid not in RoomManager.rooms:
            rooms_list = []
            for r_id, rm in RoomManager.rooms.items():
                filled = sum(1 for s in rm.slots if s["kind"] != "empty")
                rooms_list.append({
                    "room_id": r_id,
                    "name": rm.name,
                    "max_players": rm.max_players,
                    "filled_slots": filled,
                    "is_private": rm.is_private,
                    "host": rm.host,
                    "status": rm.status,
                })
            return clean_for_json({
                "screen": "lobby",
                "is_simulation": False,
                "username": username,
                "lang": lang_code,
                "base_rating": round(float(prof.get("base_rating", PLAYER_INITIAL_RATING)), 2),
                "base_rating_applicable": True,
                "rooms": rooms_list,
                "ui_text": load_locale(lang_code).get("ui", {}),
            })

        rm = RoomManager.rooms[rid]
        my_slot = next((s for s in rm.slots if s["kind"] == "human" and s["username"] == username), None)
        my_faction = my_slot["faction"] if my_slot else 2

        if rm.status == "playing" and rm.session:
            st = rm.session.get_state(for_faction=my_faction, username=username, lang=lang_code)
            if rm.session.match_finished:
                rm.status = "finished"
                RoomManager._sync_volunteer_game_state()
            return st

        filled_cnt = sum(1 for s in rm.slots if s["kind"] != "empty")
        return clean_for_json({
            "screen": "room_lobby",
            "is_simulation": False,
            "username": username,
            "lang": lang_code,
            "base_rating": round(float(prof.get("base_rating", PLAYER_INITIAL_RATING)), 2),
            "base_rating_applicable": (rm.max_players == 2),
            "is_host": (rm.host == username),
            "can_start": (filled_cnt >= 2),
            "room": {
                "room_id": rm.room_id,
                "name": rm.name,
                "max_players": rm.max_players,
                "host": rm.host,
                "status": rm.status,
                "slots": [
                    {
                        "faction": s["faction"],
                        "kind": s["kind"],
                        "username": s["username"],
                        "ai_rating": round(float(s.get("ai_rating", 0.0)), 2),
                    }
                    for s in rm.slots
                ],
            },
            "ui_text": load_locale(lang_code).get("ui", {}),
        })


class AuthPayload(BaseModel):
    mode: str
    username: Optional[str] = ""
    password: Optional[str] = ""
    lang: Optional[str] = "en"


class RoomActionPayload(BaseModel):
    username: str
    action: str
    room_id: Optional[str] = None
    room_name: Optional[str] = ""
    max_players: Optional[int] = 2
    is_private: Optional[bool] = False
    password: Optional[str] = ""
    fill_ai: Optional[bool] = True
    slot_faction: Optional[int] = None
    ai_mode: Optional[str] = "neuroplayer"


class ActionPayload(BaseModel):
    username: str
    action_type: str
    r: Optional[int] = None
    c: Optional[int] = None
    param: Optional[str] = None
    num_players: Optional[int] = 2
    ai_mode: Optional[str] = "neuroplayer"


class VolunteerSettingsPayload(BaseModel):
    consent_accepted: Optional[bool] = None
    enabled: Optional[bool] = None
    schedule: Optional[str] = None
    cpu_percent: Optional[int] = None
    training_group: Optional[str] = None


class HubSettingsPayload(BaseModel):
    manifest_url: Optional[str] = None
    github_repo: Optional[str] = None
    github_branch: Optional[str] = None
    auto_sync: Optional[bool] = None
    publish_enabled: Optional[bool] = None


@app.on_event("startup")
def on_server_startup():
    hub_cfg = GLOBAL_MODEL_HUB.load_config()
    if hub_cfg.get("auto_sync", True) and hub_cfg.get("manifest_url"):
        GLOBAL_MODEL_HUB.sync_models_async(on_updated=GLOBAL_NEUROPLAYER_RUNTIME.clear_cache)
    GLOBAL_VOLUNTEER_TRAINER.start_if_enabled()


@app.on_event("shutdown")
def on_server_shutdown():
    GLOBAL_VOLUNTEER_TRAINER.shutdown()


def _get_saved_desktop_profile() -> tuple[str, str] | None:
    if not DESKTOP_MODE:
        return None
    try:
        with open(DESKTOP_USER_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        username = str(saved.get("username", "")).strip() if isinstance(saved, dict) else ""
        if not username:
            return None
        with USERS_LOCK:
            profile = UserProfileManager._load_unlocked().get(username)
        if profile and profile.get("is_registered"):
            return None
        lang = str((profile or {}).get("lang", "en"))
        return username, ("uk" if lang.lower().startswith("uk") else "en")
    except (OSError, ValueError, TypeError):
        return None


def _save_desktop_username(username: str) -> None:
    if not DESKTOP_MODE or not username:
        return
    atomic_write_json(DESKTOP_USER_FILE, {"username": username}, ensure_ascii=False, indent=2, attempts=40)


@app.get("/api/init_user")
def api_init_user():
    saved_profile = _get_saved_desktop_profile()
    guest_name = saved_profile[0] if saved_profile else UserProfileManager.generate_guest_name()
    lang = saved_profile[1] if saved_profile else "en"
    return {
        "suggested_guest": guest_name,
        "lang": lang,
        "ui_text": load_locale(lang).get("ui", {}),
    }


@app.post("/api/auth")
def api_auth(payload: AuthPayload):
    ok, err, prof = UserProfileManager.authenticate(
        payload.mode, payload.username or "", payload.password or "", payload.lang or "en"
    )
    if not ok:
        return {"ok": False, "error": err}
    if DESKTOP_MODE and payload.mode == "guest":
        _save_desktop_username(prof["username"])
    with ROOMS_LOCK:
        st = RoomManager.build_user_state(prof["username"], lang=prof.get("lang", "en"))
    return {"ok": True, "state": st}


@app.post("/api/rooms")
def api_rooms(payload: RoomActionPayload):
    uname = payload.username.strip()
    prof = UserProfileManager.get_profile(uname)
    lang = prof.get("lang", "en")

    with ROOMS_LOCK:
        SimulationManager.stop_for_user(uname)
        act = payload.action
        if act == "create":
            RoomManager._remove_user_from_room_unlocked(uname)
            rid = uuid.uuid4().hex[:8]
            rm = Room(
                room_id=rid,
                name=payload.room_name or f"{uname}'s Battle",
                host=uname,
                max_players=payload.max_players or 2,
                is_private=bool(payload.is_private),
                password=payload.password or "",
                fill_ai=bool(payload.fill_ai),
                ai_mode=payload.ai_mode or "neuroplayer",
            )
            RoomManager.rooms[rid] = rm
            RoomManager.user_to_room[uname] = rid

        elif act == "quick_bot_match":
            RoomManager._remove_user_from_room_unlocked(uname)
            rid = uuid.uuid4().hex[:8]
            rm = Room(
                room_id=rid,
                name=f"{uname} vs AI",
                host=uname,
                max_players=payload.max_players or 2,
                is_private=False,
                fill_ai=True,
                ai_mode=payload.ai_mode or "neuroplayer",
            )
            rm.status = "playing"
            rm.session = GameSession(rid, rm.max_players, rm.slots)
            RoomManager.rooms[rid] = rm
            RoomManager.user_to_room[uname] = rid
            RoomManager._sync_volunteer_game_state()

        elif act == "join":
            target_rid = payload.room_id
            if not target_rid or target_rid not in RoomManager.rooms:
                return {"ok": False, "error": "Room not found."}
            rm = RoomManager.rooms[target_rid]
            if rm.is_private and rm.password != (payload.password or ""):
                return {"ok": False, "error": "Incorrect room password."}
            empty_slot = next((s for s in rm.slots if s["kind"] == "empty"), None)
            if not empty_slot:
                ai_slot = next((s for s in rm.slots if s["kind"] == "ai"), None)
                if ai_slot and rm.status == "waiting":
                    empty_slot = ai_slot
            if not empty_slot:
                return {"ok": False, "error": "Room is full."}
            RoomManager._remove_user_from_room_unlocked(uname)
            empty_slot["kind"] = "human"
            empty_slot["username"] = uname
            empty_slot["ai_entry"] = None
            rm.last_seen[uname] = time.time()
            RoomManager.user_to_room[uname] = target_rid

        elif act == "leave":
            RoomManager._remove_user_from_room_unlocked(uname, is_disconnect=False)

        elif act == "switch_slot":
            rid = RoomManager.user_to_room.get(uname)
            if rid and rid in RoomManager.rooms:
                rm = RoomManager.rooms[rid]
                target_f = int(payload.slot_faction or 0)
                target_s = next((s for s in rm.slots if s["faction"] == target_f), None)
                curr_s = next((s for s in rm.slots if s["kind"] == "human" and s["username"] == uname), None)
                if target_s and target_s["kind"] == "empty" and curr_s:
                    curr_s["kind"] = "empty"
                    curr_s["username"] = ""
                    target_s["kind"] = "human"
                    target_s["username"] = uname

        elif act == "add_ai":
            rid = RoomManager.user_to_room.get(uname)
            if rid and rid in RoomManager.rooms:
                rm = RoomManager.rooms[rid]
                if rm.host == uname:
                    target_f = int(payload.slot_faction or 0)
                    target_s = next((s for s in rm.slots if s["faction"] == target_f), None)
                    if target_s and target_s["kind"] == "empty":
                        ai_entry = (
                            select_four_player_opponent(ai_mode=rm.ai_mode)
                            if rm.max_players == 4
                            else select_ai_opponent(float(prof.get("base_rating", PLAYER_INITIAL_RATING)), ai_mode=rm.ai_mode)
                        )
                        target_s["kind"] = "ai"
                        target_s["username"] = f"AI [{ai_entry.get('label', 'Tactical Bot')}]"
                        target_s["ai_rating"] = float(ai_entry.get("rating") or 0.0)
                        target_s["ai_entry"] = ai_entry

        elif act == "kick_slot":
            rid = RoomManager.user_to_room.get(uname)
            if rid and rid in RoomManager.rooms:
                rm = RoomManager.rooms[rid]
                if rm.host == uname:
                    target_f = int(payload.slot_faction or 0)
                    target_s = next((s for s in rm.slots if s["faction"] == target_f), None)
                    if target_s and target_s["kind"] != "empty":
                        if target_s["kind"] == "human":
                            kicked_u = target_s["username"]
                            RoomManager.user_to_room.pop(kicked_u, None)
                            rm.last_seen.pop(kicked_u, None)
                        target_s["kind"] = "empty"
                        target_s["username"] = ""
                        target_s["ai_entry"] = None

        elif act == "start":
            rid = RoomManager.user_to_room.get(uname)
            if rid and rid in RoomManager.rooms:
                rm = RoomManager.rooms[rid]
                if rm.host == uname:
                    rm.status = "playing"
                    rm.session = GameSession(rid, rm.max_players, rm.slots)
                    RoomManager._sync_volunteer_game_state()

        st = RoomManager.build_user_state(uname, lang=lang)
    return {"ok": True, "state": st}


@app.get("/api/neuroplayers")
def api_neuroplayers():
    return clean_for_json(GLOBAL_NEUROPLAYER_RUNTIME.get_summary())


@app.get("/api/settings")
def api_get_settings():
    return clean_for_json({
        "volunteer": GLOBAL_VOLUNTEER_TRAINER.get_status(),
        "hub": GLOBAL_MODEL_HUB.get_status(),
        "neuroplayers": GLOBAL_NEUROPLAYER_RUNTIME.get_summary(),
    })


@app.post("/api/settings/volunteer")
def api_update_volunteer_settings(payload: VolunteerSettingsPayload):
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    return clean_for_json(GLOBAL_VOLUNTEER_TRAINER.update_settings(updates))


@app.post("/api/settings/volunteer/setup")
def api_setup_volunteer_runtime():
    return clean_for_json(GLOBAL_VOLUNTEER_TRAINER.setup_training_runtime_async())


@app.post("/api/settings/hub")
def api_update_hub_settings(payload: HubSettingsPayload):
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    saved = GLOBAL_MODEL_HUB.save_config(updates)
    return clean_for_json({"ok": True, "config": saved, "hub": GLOBAL_MODEL_HUB.get_status()})


@app.post("/api/hub/sync")
def api_hub_sync():
    status = GLOBAL_MODEL_HUB.sync_models(on_updated=GLOBAL_NEUROPLAYER_RUNTIME.clear_cache)
    return clean_for_json({
        "ok": status.get("state") in ("synced", "unconfigured"),
        "hub": GLOBAL_MODEL_HUB.get_status(),
        "neuroplayers": GLOBAL_NEUROPLAYER_RUNTIME.get_summary(),
    })


@app.post("/api/simulation")
def api_simulation(payload: ActionPayload):
    uname = payload.username.strip()
    prof = UserProfileManager.get_profile(uname)
    lang = prof.get("lang", "en")
    with ROOMS_LOCK:
        if payload.action_type == "start":
            RoomManager._remove_user_from_room_unlocked(uname, is_disconnect=False)
        SimulationManager.handle_action(
            uname,
            payload.action_type,
            r=payload.r,
            c=payload.c,
            param=payload.param,
            num_players=payload.num_players,
            ai_mode=payload.ai_mode,
        )
        return RoomManager.build_user_state(uname, lang=lang)


@app.post("/api/state")
def api_state(payload: ActionPayload):
    uname = payload.username.strip()
    prof = UserProfileManager.get_profile(uname)
    lang = payload.param or prof.get("lang", "en")
    with ROOMS_LOCK:
        return RoomManager.build_user_state(uname, lang=lang)


@app.post("/api/action")
def api_action(payload: ActionPayload):
    uname = payload.username.strip()
    prof = UserProfileManager.get_profile(uname)
    lang = prof.get("lang", "en")

    if payload.action_type == "set_lang" and payload.param:
        lang = str(payload.param)
        prof["lang"] = lang
        UserProfileManager.update_profile(uname, prof)

    with ROOMS_LOCK:
        if SimulationManager.has_active(uname):
            SimulationManager.handle_action(uname, payload.action_type, r=payload.r, c=payload.c, param=payload.param)
            return RoomManager.build_user_state(uname, lang=lang)

        RoomManager.touch_user(uname)
        rid = RoomManager.user_to_room.get(uname)
        if not rid or rid not in RoomManager.rooms:
            return RoomManager.build_user_state(uname, lang=lang)
        rm = RoomManager.rooms[rid]
        if rm.status != "playing" or not rm.session:
            return RoomManager.build_user_state(uname, lang=lang)
        my_slot = next((s for s in rm.slots if s["kind"] == "human" and s["username"] == uname), None)
        my_faction = my_slot["faction"] if my_slot else 2
        st = rm.session.apply_player_action(
            faction=my_faction,
            action_type=payload.action_type,
            r=payload.r,
            c=payload.c,
            param=payload.param,
            lang=lang,
        )
        if rm.session.match_finished:
            rm.status = "finished"
            RoomManager._sync_volunteer_game_state()
        return st


@app.post("/api/leave_beacon")
async def api_leave_beacon(request: Request):
    try:
        data = await request.json()
        uname = str(data.get("username", "")).strip()
        if uname:
            with ROOMS_LOCK:
                if not SimulationManager.has_active(uname):
                    RoomManager._remove_user_from_room_unlocked(uname, is_disconnect=True)
    except Exception:
        pass
    return {"ok": True}


@app.get("/healthz")
def healthz():
    return {"ok": True, "desktop": DESKTOP_MODE}


@app.get("/", response_class=HTMLResponse)
def serve_index():
    with (TEMPLATE_DIR / "index.html").open("r", encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    default_host = "127.0.0.1" if DESKTOP_MODE else "0.0.0.0"
    host = os.environ.get("AI_STRATEGY_HOST", default_host)
    port = int(os.environ.get("AI_STRATEGY_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
