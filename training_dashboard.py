"""Local browser dashboard for the current persistent neuroplayer trainer.

Run with the project's virtual environment:
    .venv\\Scripts\\python.exe training_dashboard.py
The dashboard binds to localhost only and delegates training to train_manager.py.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

from game_config import MAP_REPOSITORY_DIR, NEUROPLAYER_DIR, PROJECT_ROOT
from neuroplayer_registry import NeuroplayerRegistry
from neuroplayer_trainer import NeuroplayerTrainingManager
from map_repository import MapRepository
from atomic_io import atomic_write_json

ROOT = PROJECT_ROOT
REGISTRY_DIR = Path(NEUROPLAYER_DIR)
MAP_DIR = Path(MAP_REPOSITORY_DIR)
REGISTRY_PATH = REGISTRY_DIR / "registry.json"
STATUS_PATH = REGISTRY_DIR / "dashboard_status.json"
STOP_PATH = REGISTRY_DIR / "dashboard_stop.request"
LOG_PATH = REGISTRY_DIR / "dashboard_training.log"
TEMPLATE_PATH = ROOT / "templates" / "training_dashboard.html"

app = FastAPI(title="AI Strategy — Neuroplayer Training Dashboard", docs_url=None, redoc_url=None)
_lock = threading.RLock()
_process: subprocess.Popen | None = None
_worker_thread: threading.Thread | None = None
_log_lines: deque[str] = deque(maxlen=180)
_started_at: float | None = None
_map_thread: threading.Thread | None = None
_map_status_path = REGISTRY_DIR / "dashboard_map_status.json"


def _read_json(path: Path, default: Any):
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return default


def _write_status(payload: dict[str, Any]) -> None:
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    data = {**payload, "updated_at": int(time.time())}
    atomic_write_json(STATUS_PATH, data, ensure_ascii=False, indent=2, attempts=40)


def _agent_rows(data: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    registry = NeuroplayerRegistry(str(REGISTRY_DIR))
    if data is None:
        data = registry._load()
    rows = []
    for agent in data.get("agents", []):
        validation = agent.get("last_validation") or {}
        metrics = agent.get("last_ppo_metrics") or {}
        checkpoint = str(agent.get("checkpoint") or "")
        checkpoint_path = registry.resolve_checkpoint_path(checkpoint) if checkpoint else None
        candidate_rate = validation.get("candidate_win_rate")
        rows.append({
            "agent_id": agent.get("agent_id", ""),
            "name": agent.get("name", "Unnamed"),
            # Research Elo is defined only by head-to-head (1v1) matches.
            "rating": (float(agent.get("rating") or 1200.0) if agent.get("training_group") == "1v1" else None),
            "rating_deviation": (float(agent.get("rating_deviation") or 350.0) if agent.get("training_group") == "1v1" else None),
            "rating_scope": "1v1" if agent.get("training_group") == "1v1" else None,
            "games": int(agent.get("games", 0)),
            "wins": int(agent.get("wins", 0)),
            "losses": int(agent.get("losses", 0)),
            "draws": int(agent.get("draws", 0)),
            "status": agent.get("status", "active"),
            "training_updates": int(agent.get("training_updates", 0)),
            "last_training_steps": int(agent.get("last_training_steps", 0)),
            "checkpoint_version": int(agent.get("checkpoint_version", 0)),
            "candidate_version": int(agent.get("candidate_version", 0)),
            "checkpoint_exists": bool(checkpoint_path and checkpoint_path.is_file()),
            "style_tags": list(agent.get("style_tags", [])),
            "training_group": agent.get("training_group", "unassigned"),
            "training_players": agent.get("training_players"),
            "mode_locked": bool(int(agent.get("training_updates", 0) or 0) > 0 or int(agent.get("games", 0) or 0) > 0 or int(agent.get("checkpoint_version", 0) or 0) > 0 or int(agent.get("candidate_version", 0) or 0) > 0),
            "validation_status": validation.get("status", "not evaluated"),
            "validation_promoted": validation.get("promote"),
            "validation_win_rate": candidate_rate,
            "validation_games": int(validation.get("games", 0) or 0),
            "policy_loss": metrics.get("policy_loss"),
            "value_loss": metrics.get("value_loss"),
            "entropy": metrics.get("entropy"),
            "action_entropy": (agent.get("strategy_metrics") or {}).get("action_entropy"),
            "rejected_candidates": int(agent.get("rejected_candidates", 0)),
            "last_trained_at": agent.get("last_trained_at"),
        })
    return rows


def _is_running() -> bool:
    process_running = _process is not None and _process.poll() is None
    worker_launching_or_running = _worker_thread is not None and _worker_thread.is_alive()
    return bool(process_running or worker_launching_or_running)


def _worker(command: list[str]) -> None:
    global _process
    try:
        with subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        ) as proc:
            with _lock:
                _process = proc
            REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as log:
                log.write("\n=== Dashboard run started ===\n")
                for raw in proc.stdout or []:
                    line = raw.rstrip("\r\n")
                    if not line:
                        continue
                    stamp = time.strftime("%H:%M:%S")
                    formatted = f"[{stamp}] {line}"
                    with _lock:
                        _log_lines.append(formatted)
                    log.write(formatted + "\n")
                    log.flush()
                return_code = proc.wait()
        current = _read_json(STATUS_PATH, {})
        if return_code == 0:
            final_status = current.get("status")
            if final_status not in {"completed", "stopped"}:
                final_status = "completed"
            current.update({"status": final_status, "phase": final_status})
            current.setdefault("message", "Тренувальний процес завершився")
        else:
            current.update({
                "status": "failed",
                "phase": "failed",
                "message": f"Тренувальний процес завершився з кодом {return_code}. Перевір журнал нижче.",
                "return_code": return_code,
            })
        _write_status(current)
    except Exception as exc:  # surfaced in the dashboard log/status
        with _lock:
            _log_lines.append(f"[dashboard] ERROR: {type(exc).__name__}: {exc}")
        _write_status({"status": "failed", "phase": "failed", "message": str(exc)})
    finally:
        with _lock:
            _process = None


@app.get("/", response_class=HTMLResponse)
async def index():
    try:
        return HTMLResponse(TEMPLATE_PATH.read_text(encoding="utf-8"))
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Dashboard template is missing: {exc}")


@app.get("/api/state")
async def state():
    registry_data = NeuroplayerRegistry(str(REGISTRY_DIR))._load()
    agents = _agent_rows(registry_data)
    progress = _read_json(STATUS_PATH, {
        "status": "idle", "phase": "idle", "message": "Готово до запуску",
    })
    with _lock:
        running = _is_running()
        logs = list(_log_lines)
    # A new server process can still show the tail of the previous run's log.
    if not logs and LOG_PATH.exists():
        try:
            logs = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
        except OSError:
            logs = []
    total_games = len(registry_data.get("matches", []))
    active_agents = sum(1 for a in agents if a["status"] == "active" and a["checkpoint_exists"])
    return JSONResponse({
        "running": running,
        "progress": progress,
        "agents": agents,
        "summary": {
            "agents": len(agents),
            "active_agents": active_agents,
            "total_games": total_games,
            "trained_updates": sum(a["training_updates"] for a in agents),
            "promoted_candidates": sum(1 for a in agents if a["validation_promoted"] is True),
            "rejected_candidates": sum(a["rejected_candidates"] for a in agents),
        },
        "logs": logs[-100:],
        "map_status": _read_json(_map_status_path, {"status": "idle", "message": "Банк карт ще не перевірявся"}),
        "map_counts": _map_counts(),
    })


def _map_counts() -> dict[str, dict[str, int]]:
    repo = MapRepository(str(MAP_DIR))
    return {str(players): {split: len(repo.list_maps(split=split, num_players=players))
                           for split in sorted(MapRepository.SPLITS)} for players in (2, 4)}


def _write_map_status(payload: dict[str, Any]) -> None:
    _map_status_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(_map_status_path, {**payload, "updated_at": int(time.time())}, ensure_ascii=False, indent=2, attempts=40)


@app.post("/api/population/prepare")
async def prepare_population():
    if _is_running():
        raise HTTPException(status_code=409, detail="Не можна змінювати популяцію під час навчання.")
    registry = NeuroplayerRegistry(str(REGISTRY_DIR))
    manager = NeuroplayerTrainingManager(registry=registry, maps=MapRepository(str(MAP_DIR)))
    agents = manager.bootstrap_population(50, use_telemetry=True)
    # Preserve every explicit assignment. Only never-trained, unassigned profiles
    # may be auto-filled into the 30/20 split. Trained legacy profiles remain
    # unassigned until the operator explicitly binds their known historical mode.
    current = registry.list_agents(active_only=False, sort_by_rating=False)
    two = [a for a in current if a.get("training_group") == "1v1"]
    four = [a for a in current if a.get("training_group") == "4p"]
    unassigned = [a for a in current if a.get("training_group") not in {"1v1", "4p"}]
    for a in unassigned:
        trained = (int(a.get("training_updates", 0) or 0) > 0 or int(a.get("games", 0) or 0) > 0
                   or int(a.get("checkpoint_version", 0) or 0) > 0 or int(a.get("candidate_version", 0) or 0) > 0)
        if trained:
            continue
        if len(two) < 30:
            registry.update_agent(a["agent_id"], training_group="1v1", training_players=2)
            two.append(a)
        elif len(four) < 20:
            registry.update_agent(a["agent_id"], training_group="4p", training_players=4)
            four.append(a)
    all_agents = registry.list_agents(sort_by_rating=False)
    return {"ok": True, "created_or_found": len(agents),
            "groups": {"1v1": len([a for a in all_agents if a.get("training_group")=="1v1"]),
                       "4p": len([a for a in all_agents if a.get("training_group")=="4p"]),
                       "unassigned": len([a for a in all_agents if a.get("training_group") not in {"1v1", "4p"}])}}



@app.post("/api/population/assign")
async def assign_population(request: Request):
    if _is_running():
        raise HTTPException(status_code=409, detail="Не можна змінювати призначення під час навчання.")
    payload = await request.json()
    ids = payload.get("agent_ids", [])
    group = payload.get("group")
    if group not in {"1v1", "4p", "unassigned"} or not isinstance(ids, list) or not ids:
        raise HTTPException(status_code=400, detail="Вкажи список профілів і групу 1v1, 4p або unassigned.")
    ids = list(dict.fromkeys(str(x) for x in ids))
    players = 2 if group == "1v1" else 4 if group == "4p" else None
    registry = NeuroplayerRegistry(str(REGISTRY_DIR))
    current = registry.list_agents(sort_by_rating=False)
    by_id = {a["agent_id"]: a for a in current}
    missing = [agent_id for agent_id in ids if agent_id not in by_id]
    if missing:
        raise HTTPException(status_code=404, detail=f"Невідомі профілі: {', '.join(missing)}")
    for agent_id in ids:
        agent = by_id[agent_id]
        trained = (int(agent.get("training_updates", 0) or 0) > 0 or int(agent.get("games", 0) or 0) > 0
                   or int(agent.get("checkpoint_version", 0) or 0) > 0 or int(agent.get("candidate_version", 0) or 0) > 0)
        old_group = agent.get("training_group")
        if trained and old_group and group != old_group:
            raise HTTPException(
                status_code=409,
                detail=(f"{agent.get('name', agent_id)} уже навчався в режимі {old_group}. "
                        "Його режим заблоковано: не можна переносити нейрогравця між 1v1 та 4 гравцями."),
            )
        if trained and group == "unassigned":
            raise HTTPException(status_code=409, detail=f"Не можна зняти призначення з уже навченого профілю {agent.get('name', agent_id)}.")
    if group != "unassigned":
        group_count = sum(1 for a in current if a.get("training_group") == group and a["agent_id"] not in ids)
        limit = 30 if group == "1v1" else 20
        if group_count + len(ids) > limit:
            raise HTTPException(status_code=400, detail=f"Група {group} має ліміт {limit} профілів; зараз доступно {max(0, limit-group_count)} вільних місць.")
    try:
        for agent_id in ids:
            registry.update_agent(agent_id, training_group=None if group == "unassigned" else group, training_players=players)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "assigned": len(ids), "group": group}



def _generate_map_banks(targets: dict[str, int], sizes: list[int]):
    from microrts_env import MicroRTSEnv
    repo = MapRepository(str(MAP_DIR))
    total = 0
    for players in (2, 4):
        for split in ("train", "validation", "evaluation", "challenge"):
            target = int(targets.get(split, 0))
            existing = len(repo.list_maps(split=split, num_players=players))
            missing = max(0, target - existing)
            if not missing:
                continue
            previous_seeds = [int(x.get("source_seed")) for x in repo.list_maps(split=split, num_players=players) if x.get("source_seed") is not None]
            base_seed = 200000 + players * 100000 + (0 if split == "train" else 10000 if split == "validation" else 20000 if split == "evaluation" else 30000)
            seed = max(base_seed, max(previous_seeds, default=base_seed - 1) + 1)
            # Avoid deterministic ID collisions with any previously generated assets.
            records = repo.generate_from_environment(
                lambda **kw: MicroRTSEnv(mode="manual_p2", record_telemetry=False, lang="en", **kw),
                count=missing, split=split, num_players=players, board_sizes=tuple(sizes), start_seed=seed,
            )
            total += len(records)
            _write_map_status({"status": "running", "message": f"Створено {total} нових карт; режим {players} гравці, набір {split}", "generated": total})
    _write_map_status({"status": "completed", "message": f"Банк карт готовий. Створено {total} нових карт.", "generated": total, "counts": _map_counts()})


@app.post("/api/maps/generate")
async def generate_maps(request: Request):
    global _map_thread
    if _is_running():
        raise HTTPException(status_code=409, detail="Не генеруй карти під час навчання.")
    if _map_thread is not None and _map_thread.is_alive():
        raise HTTPException(status_code=409, detail="Генерація карт уже виконується.")
    payload = await request.json()
    targets = payload.get("targets", {"train":300,"validation":60,"evaluation":100,"challenge":60})
    sizes = payload.get("sizes", [14,18,22,26])
    if not isinstance(targets, dict) or any(int(targets.get(k, 0)) < 0 or int(targets.get(k, 0)) > 5000 for k in ("train","validation","evaluation","challenge")):
        raise HTTPException(status_code=400, detail="Некоректні цільові кількості карт.")
    if not isinstance(sizes, list) or not sizes or any(int(x) not in range(10,65) for x in sizes):
        raise HTTPException(status_code=400, detail="Некоректні розміри карт.")
    _write_map_status({"status":"starting","message":"Підготовка генерації карт…","generated":0})
    def map_worker():
        try:
            _generate_map_banks(targets, [int(x) for x in sizes])
        except Exception as exc:
            _write_map_status({"status": "failed", "message": f"Помилка генерації карт: {type(exc).__name__}: {exc}"})
    _map_thread = threading.Thread(target=map_worker, daemon=True)
    _map_thread.start()
    return {"ok":True,"message":"Генерацію банку карт запущено у фоні."}


@app.post("/api/start")
async def start(request: Request):
    global _worker_thread, _started_at
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Очікувався JSON із параметрами запуску.")
    try:
        population = int(payload.get("population", 5))
        updates = int(payload.get("updates", 1))
        steps = int(payload.get("steps", 2048))
        players = int(payload.get("players", 2))
        group = str(payload.get("group", "1v1"))
        agent_ids = payload.get("agent_ids", [])
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Параметри мають бути цілими числами.")
    if not 1 <= population <= 50:
        raise HTTPException(status_code=400, detail="Кількість нейрогравців має бути від 1 до 50.")
    if not 1 <= updates <= 100:
        raise HTTPException(status_code=400, detail="Кількість циклів має бути від 1 до 100.")
    if not 128 <= steps <= 65536:
        raise HTTPException(status_code=400, detail="Кроки rollout мають бути від 128 до 65536.")
    if players not in (2, 4) or group not in {"1v1", "4p"} or players != (2 if group == "1v1" else 4):
        raise HTTPException(status_code=400, detail="Група та кількість гравців не узгоджені.")
    if not isinstance(agent_ids, list) or not agent_ids:
        raise HTTPException(status_code=400, detail="Спочатку вибери нейрогравців для навчання.")
    registry = NeuroplayerRegistry(str(REGISTRY_DIR))
    chosen = [registry.get_agent(str(x)) for x in agent_ids]
    if any(a is None or a.get("status", "active") != "active" or a.get("training_group") != group
           or a.get("training_players") not in (None, players) for a in chosen):
        raise HTTPException(status_code=400, detail="У виборі є відсутні, неактивні або призначені до іншої групи профілі.")
    if len(set(agent_ids)) != len(agent_ids):
        raise HTTPException(status_code=400, detail="Список профілів містить дублікати.")
    if len(chosen) < players:
        raise HTTPException(status_code=400, detail=f"Для режиму {players} гравці потрібно щонайменше {players} профілів у вибраній групі.")
    if players == 4 and population < 4:
        raise HTTPException(status_code=400, detail="Для режиму на 4 гравців потрібно щонайменше 4 нейрогравці.")
    if not list((MAP_DIR / "train").glob(f"train_{players}p_*.npz")):
        raise HTTPException(status_code=400, detail=f"Немає train-карт для {players} гравців. Спочатку створи банк карт.")
    if not list((MAP_DIR / "evaluation").glob(f"evaluation_{players}p_*.npz")):
        raise HTTPException(status_code=400, detail=f"Немає evaluation-карт для {players} гравців. Вони потрібні для перевірки кандидатів.")

    with _lock:
        if _is_running():
            raise HTTPException(status_code=409, detail="Навчання вже запущене.")
        REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
        for stale in (STOP_PATH, STATUS_PATH):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass
        _log_lines.clear()
        _started_at = time.time()
        command = [
            sys.executable, "-u", str(ROOT / "train_manager.py"),
            "--train", "--updates", str(updates), "--steps", str(steps),
            "--players", str(players), "--agent-ids", ",".join(str(x) for x in agent_ids),
            "--dashboard-status", str(STATUS_PATH),
            "--dashboard-stop", str(STOP_PATH),
        ]
        _write_status({
            "status": "starting", "phase": "starting", "message": "Запуск тренувального процесу…",
            "population_target": population, "updates_total": updates,
            "steps_total": steps, "players": players, "group": group, "selected_profiles": len(agent_ids),
        })
        _worker_thread = threading.Thread(target=_worker, args=(command,), daemon=True)
        _worker_thread.start()
    return {"ok": True, "message": "Тренування запущено."}


@app.post("/api/stop")
async def stop():
    with _lock:
        if not _is_running():
            raise HTTPException(status_code=409, detail="Зараз немає активного навчання.")
        REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
        STOP_PATH.write_text("stop after current neuroplayer\n", encoding="utf-8")
        _log_lines.append("[dashboard] Запит безпечної зупинки: поточний профіль завершить rollout, checkpoint і перевірку.")
    return {"ok": True, "message": "Запит на безпечну зупинку прийнято. Поточний нейрогравець буде завершено повністю."}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Local browser dashboard for AI Strategy neuroplayer training")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (localhost by default)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost"}:
        parser.error("For safety, the dashboard only supports localhost binding.")
    print("AI Strategy Training Dashboard")
    print(f"Open http://127.0.0.1:{args.port} in your browser")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
