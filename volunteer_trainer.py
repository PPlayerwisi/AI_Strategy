from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

from atomic_io import atomic_write_json
from game_config import (
    DATA_ROOT_DIR,
    MAP_REPOSITORY_DIR,
    NEUROPLAYER_DIR,
    PROJECT_ROOT,
    TRAINER_ENV_DIR,
    USER_SETTINGS_FILE,
)


VALID_SCHEDULES = ("idle_only", "background_limited", "always")
VALID_GROUPS = ("auto", "1v1", "4p")
WINDOWS_CREATE_NO_WINDOW = 0x08000000
WINDOWS_IDLE_PRIORITY_CLASS = 0x00000040
WINDOWS_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def compute_thread_budget(cpu_percent: int, schedule: str) -> int:
    cores = max(1, int(os.cpu_count() or 2))
    pct = max(10, min(90, int(cpu_percent)))
    if schedule == "background_limited":
        pct = min(pct, 50)
    return max(1, min(cores, int(round(cores * (pct / 100.0)))))


class VolunteerTrainingManager:
    def __init__(
        self,
        settings_path: str | Path | None = None,
        data_root: str | Path | None = None,
    ):
        self.settings_path = Path(settings_path if settings_path is not None else USER_SETTINGS_FILE)
        self.data_root = Path(data_root if data_root is not None else DATA_ROOT_DIR)
        self.status_path = self.data_root / "volunteer_status.json"
        self.control_path = self.data_root / "volunteer_control.json"
        self.trainer_env_dir = Path(TRAINER_ENV_DIR)
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._setup_thread: threading.Thread | None = None
        self._setup_status: dict[str, Any] = {"state": "idle", "message": "", "progress": 0}
        self._in_active_match = False

    def default_settings(self) -> dict[str, Any]:
        return {
            "consent_accepted": False,
            "consent_accepted_at": None,
            "enabled": False,
            "schedule": "idle_only",
            "cpu_percent": 25,
            "training_group": "auto",
        }

    def load_settings(self) -> dict[str, Any]:
        cfg = self.default_settings()
        if self.settings_path.is_file():
            try:
                raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    sub = raw.get("volunteer_training")
                    if isinstance(sub, dict):
                        cfg.update(sub)
            except (OSError, json.JSONDecodeError):
                pass
        cfg["consent_accepted"] = bool(cfg.get("consent_accepted", False))
        cfg["enabled"] = bool(cfg.get("enabled", False)) and cfg["consent_accepted"]
        if cfg.get("schedule") not in VALID_SCHEDULES:
            cfg["schedule"] = "idle_only"
        try:
            cfg["cpu_percent"] = max(10, min(90, int(cfg.get("cpu_percent", 25))))
        except (TypeError, ValueError):
            cfg["cpu_percent"] = 25
        if cfg.get("training_group") not in VALID_GROUPS:
            cfg["training_group"] = "auto"
        return cfg

    def _save_settings(self, vt_settings: dict[str, Any]) -> dict[str, Any]:
        doc: dict[str, Any] = {}
        if self.settings_path.is_file():
            try:
                raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    doc = raw
            except (OSError, json.JSONDecodeError):
                doc = {}
        doc["volunteer_training"] = dict(vt_settings)
        atomic_write_json(self.settings_path, doc, ensure_ascii=False, indent=2, attempts=40)
        return dict(vt_settings)

    def _find_training_python(self) -> str | None:
        if not getattr(sys, "frozen", False):
            if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("gymnasium") is not None:
                return sys.executable
        candidates = [
            self.trainer_env_dir / "Scripts" / "python.exe",
            self.trainer_env_dir / "bin" / "python",
            PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
            PROJECT_ROOT / ".venv" / "bin" / "python",
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        return None

    def _find_base_python(self) -> list[str] | None:
        py_launcher = shutil.which("py")
        if py_launcher:
            try:
                check = subprocess.run(
                    [py_launcher, "-3", "-c", "import sys; print(sys.executable)"],
                    capture_output=True, text=True, timeout=5,
                )
                if check.returncode == 0 and check.stdout.strip():
                    exe = check.stdout.strip()
                    if "WindowsApps" not in exe:
                        return [py_launcher, "-3"]
            except Exception:
                pass

        for name in ("python", "python3"):
            cand = shutil.which(name)
            if cand and "WindowsApps" not in cand:
                try:
                    check = subprocess.run(
                        [cand, "-c", "import sys; print(sys.executable)"],
                        capture_output=True, text=True, timeout=5,
                    )
                    if check.returncode == 0:
                        return [cand]
                except Exception:
                    pass
        return None

    def _write_control(self, settings: dict[str, Any], stop: bool = False):
        paused_by_game = bool(settings["schedule"] == "idle_only" and self._in_active_match)
        payload = {
            "stop": bool(stop),
            "paused": paused_by_game,
            "schedule": settings["schedule"],
            "cpu_percent": int(settings["cpu_percent"]),
            "threads": compute_thread_budget(settings["cpu_percent"], settings["schedule"]),
            "training_group": settings["training_group"],
            "updated_at": int(time.time()),
        }
        atomic_write_json(self.control_path, payload, ensure_ascii=False, indent=2, attempts=30)

    def _is_worker_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _start_worker_unlocked(self, settings: dict[str, Any]) -> tuple[bool, str]:
        if not settings.get("consent_accepted") or not settings.get("enabled"):
            return False, "Consent or enable flag not active."
        if self._is_worker_running():
            self._write_control(settings, stop=False)
            return True, "already_running"

        py_exe = self._find_training_python()
        if not py_exe:
            return False, "training_runtime_not_installed"

        worker_script = PROJECT_ROOT / "volunteer_worker.py"
        if not worker_script.is_file():
            return False, "worker_script_missing"

        self._write_control(settings, stop=False)
        threads = compute_thread_budget(settings["cpu_percent"], settings["schedule"])
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
        env["OPENBLAS_NUM_THREADS"] = str(threads)
        env["NUMEXPR_NUM_THREADS"] = str(threads)
        env["AI_STRATEGY_DATA_DIR"] = str(self.data_root)
        env["PYTHONUNBUFFERED"] = "1"

        popen_kwargs: dict[str, Any] = {
            "cwd": str(PROJECT_ROOT),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            prio = (
                WINDOWS_IDLE_PRIORITY_CLASS
                if (settings["schedule"] == "background_limited" or int(settings["cpu_percent"]) <= 30)
                else WINDOWS_BELOW_NORMAL_PRIORITY_CLASS
            )
            popen_kwargs["creationflags"] = WINDOWS_CREATE_NO_WINDOW | prio

        cmd = [
            py_exe,
            str(worker_script),
            "--control", str(self.control_path),
            "--status", str(self.status_path),
            "--registry", str(NEUROPLAYER_DIR),
            "--maps", str(MAP_REPOSITORY_DIR),
        ]
        try:
            self._proc = subprocess.Popen(cmd, **popen_kwargs)
            return True, "started"
        except Exception as exc:
            self._proc = None
            return False, f"spawn_failed: {exc}"

    def _stop_worker_unlocked(self, force_timeout: float = 4.0):
        settings = self.load_settings()
        try:
            self._write_control(settings, stop=True)
        except Exception:
            pass
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.poll() is None:
                try:
                    proc.wait(timeout=force_timeout)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass

    def notify_match_activity(self, in_active_match: bool):
        with self._lock:
            changed = (self._in_active_match != bool(in_active_match))
            self._in_active_match = bool(in_active_match)
            if changed:
                settings = self.load_settings()
                if settings["enabled"] and self._is_worker_running():
                    self._write_control(settings, stop=False)

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            settings = self.load_settings()

            if "consent_accepted" in updates:
                accepted = bool(updates["consent_accepted"])
                settings["consent_accepted"] = accepted
                if accepted and not settings.get("consent_accepted_at"):
                    settings["consent_accepted_at"] = int(time.time())
                if not accepted:
                    settings["enabled"] = False

            if "schedule" in updates and updates["schedule"] in VALID_SCHEDULES:
                settings["schedule"] = str(updates["schedule"])

            if "cpu_percent" in updates and updates["cpu_percent"] is not None:
                try:
                    settings["cpu_percent"] = max(10, min(90, int(updates["cpu_percent"])))
                except (TypeError, ValueError):
                    pass

            if "training_group" in updates and updates["training_group"] in VALID_GROUPS:
                settings["training_group"] = str(updates["training_group"])

            if "enabled" in updates:
                want_enable = bool(updates["enabled"])
                if want_enable and not settings["consent_accepted"]:
                    return {
                        "ok": False,
                        "needs_consent": True,
                        "settings": settings,
                        "status": self.get_status(),
                    }
                settings["enabled"] = want_enable

            self._save_settings(settings)

            if settings["enabled"]:
                self._start_worker_unlocked(settings)
            else:
                self._stop_worker_unlocked()

            return {
                "ok": True,
                "needs_consent": False,
                "settings": settings,
                "status": self.get_status(),
            }

    def start_if_enabled(self):
        with self._lock:
            settings = self.load_settings()
            if settings["enabled"] and settings["consent_accepted"]:
                self._start_worker_unlocked(settings)

    def shutdown(self):
        with self._lock:
            self._stop_worker_unlocked(force_timeout=2.5)

    def setup_training_runtime_async(self) -> dict[str, Any]:
        with self._lock:
            if self._find_training_python() is not None:
                return {"ok": True, "message": "Модуль локального навчання вже готовий."}
            if self._setup_thread is not None and self._setup_thread.is_alive():
                return {"ok": True, "message": "Підготовка модуля навчання вже триває у фоні."}

            base_python_cmd = self._find_base_python()
            if not base_python_cmd:
                self._setup_status = {
                    "state": "error",
                    "progress": 0,
                    "message": "На ПК не знайдено робочий системний Python 3.10+ для створення середовища навчання.",
                }
                return {"ok": False, "message": self._setup_status["message"]}

            self._setup_status = {"state": "installing", "progress": 10, "message": "Створення ізольованого середовища навчання…"}

            def _install():
                popen_kw: dict[str, Any] = {
                    "capture_output": True,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "stdin": subprocess.DEVNULL,
                }
                if os.name == "nt":
                    popen_kw["creationflags"] = WINDOWS_CREATE_NO_WINDOW
                try:
                    self.trainer_env_dir.mkdir(parents=True, exist_ok=True)
                    r1 = subprocess.run(base_python_cmd + ["-m", "venv", str(self.trainer_env_dir)], **popen_kw)
                    if r1.returncode != 0:
                        err = (r1.stderr or r1.stdout or "").strip()
                        raise RuntimeError(f"Не вдалося створити середовище навчання: {err or f'код {r1.returncode}'}")
                    venv_py = (
                        self.trainer_env_dir / "Scripts" / "python.exe"
                        if os.name == "nt"
                        else self.trainer_env_dir / "bin" / "python"
                    )
                    self._setup_status = {"state": "installing", "progress": 45, "message": "Встановлення CPU-двигуна навчання (PyTorch + Gymnasium)…"}
                    pkgs = [
                        str(venv_py), "-m", "pip", "install", "--quiet",
                        "--extra-index-url", "https://download.pytorch.org/whl/cpu",
                        "torch>=2.2,<3.0", "numpy>=1.26,<3.0", "gymnasium>=0.29.1,<2.0",
                    ]
                    r2 = subprocess.run(pkgs, **popen_kw)
                    if r2.returncode != 0:
                        err = (r2.stderr or r2.stdout or "").strip()
                        raise RuntimeError(f"Не вдалося встановити пакети навчання: {err or f'код {r2.returncode}'}")
                    self._setup_status = {"state": "ready", "progress": 100, "message": "Модуль навчання успішно підготовлено."}
                    self.start_if_enabled()
                except Exception as exc:
                    self._setup_status = {"state": "error", "progress": 0, "message": str(exc)}

            self._setup_thread = threading.Thread(target=_install, name="AI-Strategy-TrainerSetup", daemon=True)
            self._setup_thread.start()
            return {"ok": True, "message": "Тиху підготовку модуля навчання запущено у фоні."}

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            settings = self.load_settings()
            worker_state: dict[str, Any] = {}
            if self.status_path.is_file():
                try:
                    raw = json.loads(self.status_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        worker_state = raw
                except (OSError, json.JSONDecodeError):
                    worker_state = {}

            running = self._is_worker_running()
            runtime_ready = self._find_training_python() is not None
            paused_by_game = bool(settings["enabled"] and settings["schedule"] == "idle_only" and self._in_active_match)
            threads = compute_thread_budget(settings["cpu_percent"], settings["schedule"])

            if not settings["enabled"]:
                phase = "disabled"
            elif not runtime_ready:
                phase = "runtime_missing"
            elif paused_by_game:
                phase = "paused_in_match"
            elif running:
                phase = str(worker_state.get("phase") or "running")
            else:
                phase = str(worker_state.get("phase") or "idle")

            return {
                "runtime_ready": runtime_ready,
                "setup_status": dict(self._setup_status),
                "running": running,
                "paused_in_match": paused_by_game,
                "phase": phase,
                "threads_allocated": threads,
                "cpu_cores_total": int(os.cpu_count() or 2),
                "current_agent": worker_state.get("agent_name"),
                "current_group": worker_state.get("group"),
                "step": int(worker_state.get("step", 0) or 0),
                "steps_total": int(worker_state.get("steps_total", 0) or 0),
                "promoted_total": int(worker_state.get("promoted_total", 0) or 0),
                "cycles_completed": int(worker_state.get("cycles_completed", 0) or 0),
                "message": worker_state.get("message") or "",
                "updated_at": worker_state.get("updated_at"),
                "settings": settings,
            }


GLOBAL_VOLUNTEER_TRAINER = VolunteerTrainingManager()