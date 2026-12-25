from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from atomic_io import atomic_write_json
from game_config import MAP_REPOSITORY_DIR, NEUROPLAYER_DIR


def _read_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        return dict(default)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else dict(default)
    except (OSError, json.JSONDecodeError):
        return dict(default)


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(path, {**payload, "updated_at": int(time.time())}, ensure_ascii=False, indent=2, attempts=30)


def _apply_os_low_priority() -> None:
    if os.name == "posix":
        try:
            os.nice(10)
        except OSError:
            pass


def _convert_npz_to_pt(
    npz_path: Path,
    pt_path: Path,
    *,
    agent_id: str,
    training_group: str,
    training_players: int,
    checkpoint_version: int,
    sha256: str,
    ppo_config: Any,
) -> bool:
    import torch
    from neuroplayer_model import (
        ACTION_COUNT,
        CustomPPO,
        GLOBAL_FEATURES,
        MAP_CHANNELS,
        VariableMapActorCritic,
    )

    with np.load(npz_path, allow_pickle=False) as archive:
        meta: dict[str, Any] = {}
        if "__meta_json__" in archive.files:
            meta = json.loads(bytes(archive["__meta_json__"].tobytes()).decode("utf-8"))
        state_dict: dict[str, Any] = {}
        for key in archive.files:
            if key == "__meta_json__":
                continue
            arr = np.asarray(archive[key])
            if np.issubdtype(arr.dtype, np.floating):
                state_dict[key] = torch.as_tensor(arr.astype(np.float32, copy=False), dtype=torch.float32)
            else:
                state_dict[key] = torch.as_tensor(arr)

    if "stem_conv.weight" not in state_dict or "actor.weight" not in state_dict:
        return False

    model_cfg_meta = meta.get("model_config") if isinstance(meta.get("model_config"), dict) else {}
    width = int(model_cfg_meta.get("width") or meta.get("width") or state_dict["stem_conv.weight"].shape[0])
    map_channels = int(model_cfg_meta.get("map_channels") or meta.get("map_channels") or state_dict["stem_conv.weight"].shape[1] or MAP_CHANNELS)
    inferred_global = int(state_dict["global_encoder.0.weight"].shape[1]) if "global_encoder.0.weight" in state_dict else GLOBAL_FEATURES
    global_features = int(model_cfg_meta.get("global_features") or meta.get("global_features") or inferred_global)
    action_count = int(model_cfg_meta.get("action_count") or meta.get("action_count") or state_dict["actor.weight"].shape[0] or ACTION_COUNT)

    policy = VariableMapActorCritic(
        map_channels=map_channels,
        global_features=global_features,
        action_count=action_count,
        width=width,
    )
    policy.load_state_dict(state_dict, strict=True)
    trainer = CustomPPO(policy, config=ppo_config, device="cpu")
    trainer.update_count = int(checkpoint_version)
    trainer.save_checkpoint(
        str(pt_path),
        profile_id=agent_id,
        extra={
            "training_group": training_group,
            "training_players": int(training_players),
            "checkpoint_version": int(checkpoint_version),
            "source": "models_cache_npz",
            "source_sha256": str(sha256),
        },
    )
    return True


def _sync_models_cache_into_registry(
    registry: Any,
    hub: Any,
    ppo_config: Any,
    status_path: Path,
    promoted_total: int,
    cycles_completed: int,
) -> int:
    if not hub.manifest_path.is_file():
        return 0
    try:
        manifest = json.loads(hub.manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0

    remote_agents = manifest.get("agents")
    if not isinstance(remote_agents, list) or not remote_agents:
        return 0

    existing_by_id = {
        str(a.get("agent_id")): a
        for a in registry.list_agents(active_only=False, sort_by_rating=False)
        if a.get("agent_id")
    }

    pending: list[tuple[dict[str, Any], Path]] = []
    for item in remote_agents:
        if not isinstance(item, dict):
            continue
        aid = str(item.get("agent_id") or "").strip()
        group = str(item.get("training_group") or "").strip()
        if not aid or group not in {"1v1", "4p"}:
            continue
        fname = Path(str(item.get("filename") or f"{aid}.npz")).name
        npz_path = hub.cache_dir / fname
        if not npz_path.is_file():
            continue

        remote_ver = int(item.get("checkpoint_version", 0) or 0)
        remote_sha = str(item.get("sha256") or "").strip().lower()
        existing = existing_by_id.get(aid)
        needs_import = False
        if existing is None:
            needs_import = True
        else:
            local_ver = int(existing.get("checkpoint_version", 0) or 0)
            local_ckpt = registry.resolve_checkpoint_path(existing.get("checkpoint"))
            local_sha = str(existing.get("hub_sha256") or "").strip().lower()
            if local_ckpt is None or remote_ver > local_ver:
                needs_import = True
            elif remote_sha and local_sha and remote_sha != local_sha and remote_ver >= local_ver:
                needs_import = True

        if needs_import:
            pending.append((item, npz_path))

    if not pending:
        return 0

    _write_status(status_path, {
        "phase": "syncing_models",
        "message": f"Імпорт {len(pending)} моделей із models_cache у локальний реєстр навчання…",
        "promoted_total": promoted_total,
        "cycles_completed": cycles_completed,
    })

    imported = 0
    for item, npz_path in pending:
        aid = str(item["agent_id"]).strip()
        group = str(item["training_group"]).strip()
        players = 2 if group == "1v1" else 4
        name = str(item.get("name") or aid)
        remote_ver = int(item.get("checkpoint_version", 0) or 0)
        remote_sha = str(item.get("sha256") or "").strip().lower()
        pt_path = registry.checkpoint_dir / f"{aid}_v{remote_ver}.pt"
        try:
            ok = _convert_npz_to_pt(
                npz_path,
                pt_path,
                agent_id=aid,
                training_group=group,
                training_players=players,
                checkpoint_version=remote_ver,
                sha256=remote_sha,
                ppo_config=ppo_config,
            )
            if not ok:
                continue
            registry.upsert_synced_agent(
                agent_id=aid,
                name=name,
                checkpoint=str(pt_path),
                training_group=group,
                training_players=players,
                checkpoint_version=remote_ver,
                rating=(item.get("rating") if group == "1v1" else None),
                rating_deviation=(item.get("rating_deviation") if group == "1v1" else None),
                hub_sha256=remote_sha,
            )
            imported += 1
        except Exception:
            continue

    return imported


def main() -> int:
    parser = argparse.ArgumentParser(description="Silent background neuroplayer training worker")
    parser.add_argument("--control", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--registry", default=NEUROPLAYER_DIR)
    parser.add_argument("--maps", default=MAP_REPOSITORY_DIR)
    args = parser.parse_args()

    control_path = Path(args.control)
    status_path = Path(args.status)
    _apply_os_low_priority()

    _write_status(status_path, {"phase": "initializing", "message": "Ініціалізація тихого воркера навчання…"})

    try:
        import torch
        from map_repository import MapRepository
        from model_hub import GLOBAL_MODEL_HUB
        from neuroplayer_model import PPOConfig
        from neuroplayer_registry import NeuroplayerRegistry
        from neuroplayer_trainer import NeuroplayerTrainingManager, select_profiles_for_update
    except Exception as exc:
        _write_status(status_path, {"phase": "error", "message": f"Не вдалося завантажити модуль навчання: {exc}"})
        return 1

    registry = NeuroplayerRegistry(args.registry)
    maps = MapRepository(args.maps)
    ppo_cfg = PPOConfig(rollout_steps=512)
    promoted_total = 0
    cycles_completed = 0
    last_hub_sync_at = 0.0

    def read_ctrl() -> dict[str, Any]:
        return _read_json(control_path, {"stop": False, "paused": False, "cpu_percent": 25, "threads": 1, "training_group": "auto", "schedule": "idle_only"})

    def apply_thread_cap(ctrl: dict[str, Any]) -> None:
        threads = max(1, int(ctrl.get("threads", 1) or 1))
        try:
            torch.set_num_threads(threads)
        except Exception:
            pass

    def pace_cpu(burst_start: float, ctrl: dict[str, Any]) -> float:
        cpu_pct = max(10, min(90, int(ctrl.get("cpu_percent", 25) or 25)))
        if ctrl.get("schedule") == "background_limited":
            cpu_pct = min(cpu_pct, 50)
        elapsed = time.perf_counter() - burst_start
        if cpu_pct < 85 and elapsed > 0.02:
            sleep_sec = min(1.5, elapsed * ((100.0 - cpu_pct) / max(10.0, float(cpu_pct))))
            time.sleep(sleep_sec)
        return time.perf_counter()

    def ensure_maps_for_mode(num_players: int) -> bool:
        has_train = len(maps.list_maps(split="train", num_players=num_players)) >= 4
        has_eval = len(maps.list_maps(split="evaluation", num_players=num_players)) >= 4
        if has_train and has_eval:
            return True
        from microrts_env import MicroRTSEnv
        _write_status(status_path, {
            "phase": "preparing_maps",
            "message": f"Підготовка базового банку карт ({num_players}P)…",
            "promoted_total": promoted_total,
            "cycles_completed": cycles_completed,
        })
        if not has_train:
            maps.generate_from_environment(
                lambda **kw: MicroRTSEnv(mode="manual_p2", record_telemetry=False, lang="en", **kw),
                count=12, split="train", num_players=num_players, board_sizes=(14, 18), start_seed=800000 + num_players * 1000,
            )
        if not has_eval:
            maps.generate_from_environment(
                lambda **kw: MicroRTSEnv(mode="manual_p2", record_telemetry=False, lang="en", **kw),
                count=12, split="evaluation", num_players=num_players, board_sizes=(14, 18), start_seed=850000 + num_players * 1000,
            )
        return True

    while True:
        ctrl = read_ctrl()
        if ctrl.get("stop"):
            _write_status(status_path, {
                "phase": "stopped",
                "message": "Фонове навчання зупинено.",
                "promoted_total": promoted_total,
                "cycles_completed": cycles_completed,
            })
            return 0

        if ctrl.get("paused"):
            _write_status(status_path, {
                "phase": "paused_in_match",
                "message": "Пауза під час активної гри (налаштування «Лише коли я не граю»).",
                "promoted_total": promoted_total,
                "cycles_completed": cycles_completed,
            })
            time.sleep(1.5)
            continue

        apply_thread_cap(ctrl)
        pref_group = str(ctrl.get("training_group") or "auto")
        if pref_group == "1v1":
            num_players = 2
        elif pref_group == "4p":
            num_players = 4
        else:
            num_players = 2 if (cycles_completed % 2 == 0) else 4

        try:
            now_ts = time.time()
            if (not GLOBAL_MODEL_HUB.manifest_path.is_file()) or (now_ts - last_hub_sync_at >= 600.0):
                try:
                    GLOBAL_MODEL_HUB.sync_models()
                except Exception:
                    pass
                last_hub_sync_at = time.time()

            _sync_models_cache_into_registry(
                registry,
                GLOBAL_MODEL_HUB,
                ppo_cfg,
                status_path,
                promoted_total,
                cycles_completed,
            )

            manager = NeuroplayerTrainingManager(
                registry=registry,
                maps=maps,
                device="cpu",
                ppo_config=ppo_cfg,
            )
            chosen = select_profiles_for_update(registry, num_players, None, population_limit=1)
            if not chosen:
                _write_status(status_path, {
                    "phase": "idle",
                    "message": f"Немає активних профілів для режиму {num_players}P.",
                    "promoted_total": promoted_total,
                    "cycles_completed": cycles_completed,
                })
                time.sleep(5.0)
                continue

            ensure_maps_for_mode(num_players)
            profile = chosen[0]
            burst_t = time.perf_counter()

            def on_progress(event: dict[str, Any]):
                nonlocal burst_t
                live_ctrl = read_ctrl()
                while live_ctrl.get("paused") and not live_ctrl.get("stop"):
                    _write_status(status_path, {
                        "phase": "paused_in_match",
                        "agent_name": profile.get("name"),
                        "group": "1v1" if num_players == 2 else "4p",
                        "step": int(event.get("step", 0) or 0),
                        "steps_total": int(event.get("steps_total", 512) or 512),
                        "promoted_total": promoted_total,
                        "cycles_completed": cycles_completed,
                        "message": "Призупинено на час вашої партії…",
                    })
                    time.sleep(1.5)
                    live_ctrl = read_ctrl()
                    burst_t = time.perf_counter()
                apply_thread_cap(live_ctrl)
                burst_t = pace_cpu(burst_t, live_ctrl)
                _write_status(status_path, {
                    "phase": str(event.get("phase") or "training"),
                    "agent_name": profile.get("name"),
                    "group": "1v1" if num_players == 2 else "4p",
                    "step": int(event.get("step", 0) or 0),
                    "steps_total": int(event.get("steps_total", 512) or 512),
                    "promoted_total": promoted_total,
                    "cycles_completed": cycles_completed,
                    "message": str(event.get("message") or f"Навчання {profile.get('name')} ({'1v1' if num_players == 2 else '4P'})…"),
                })

            result = manager.train_agent(
                profile["agent_id"],
                rollout_steps=512,
                num_players=num_players,
                progress_callback=on_progress,
            )
            cycles_completed += 1
            publish_note = ""
            if result.get("promoted"):
                promoted_total += 1
                updated_agent = result["agent"]
                resolved_ckpt = registry.resolve_checkpoint_path(updated_agent.get("checkpoint"))
                if resolved_ckpt is not None:
                    pub = GLOBAL_MODEL_HUB.publish_promoted_model(
                        pt_path=resolved_ckpt,
                        profile=updated_agent,
                        dtype="float16",
                    )
                    rec = pub.get("record")
                    if isinstance(rec, dict) and rec.get("sha256"):
                        try:
                            registry.update_agent(updated_agent["agent_id"], hub_sha256=str(rec["sha256"]))
                        except Exception:
                            pass
                    if pub.get("published"):
                        publish_note = " (відправлено на сервер)"
                    else:
                        publish_note = f" (локально; сервер: {pub.get('reason') or 'не налаштовано'})"
            _write_status(status_path, {
                "phase": "cooldown",
                "agent_name": profile.get("name"),
                "group": "1v1" if num_players == 2 else "4p",
                "step": 512,
                "steps_total": 512,
                "promoted_total": promoted_total,
                "cycles_completed": cycles_completed,
                "message": (
                    f"Профіль {profile.get('name')} покращено та оновлено{publish_note}!"
                    if result.get("promoted")
                    else f"Цикл завершено для {profile.get('name')} (попередню версію збережено)."
                ),
            })
            time.sleep(2.0)
        except Exception as exc:
            _write_status(status_path, {
                "phase": "waiting",
                "message": f"Очікування після помилки циклу: {exc}",
                "promoted_total": promoted_total,
                "cycles_completed": cycles_completed,
            })
            time.sleep(6.0)


if __name__ == "__main__":
    raise SystemExit(main())