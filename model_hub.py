from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from atomic_io import atomic_write_json, replace_with_retry
from file_lock import interprocess_lock
from game_config import HUB_CONFIG_FILE, MODELS_CACHE_DIR, PROJECT_ROOT


DEFAULT_HUB_BRANCH = "models-hub"
DEFAULT_TIMEOUT_SEC = 20.0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_npz_payload(path: Path, expected_group: str) -> tuple[bool, str]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "__meta_json__" not in archive.files:
                return False, "Missing __meta_json__ metadata in .npz"
            meta = json.loads(bytes(archive["__meta_json__"].tobytes()).decode("utf-8"))
            if meta.get("format") != "neuroplayer-runtime-npz-v1":
                return False, f"Unexpected runtime format: {meta.get('format')}"
            if meta.get("training_group") != expected_group:
                return False, f"Group mismatch: file has {meta.get('training_group')}, expected {expected_group}"
            for req_key in ("stem_conv.weight", "actor.weight", "critic.weight"):
                if req_key not in archive.files:
                    return False, f"Missing weight tensor: {req_key}"
        return True, "ok"
    except Exception as exc:
        return False, f"Invalid .npz weights: {exc}"


class ModelHubClient:
    def __init__(
        self,
        cache_dir: str | Path | None = None,
        config_path: str | Path | None = None,
    ):
        self.cache_dir = Path(cache_dir if cache_dir is not None else MODELS_CACHE_DIR)
        self.config_path = Path(config_path if config_path is not None else HUB_CONFIG_FILE)
        self.manifest_path = self.cache_dir / "runtime_manifest.json"
        self.lock_path = self.cache_dir / ".hub.lock"
        self._sync_lock = threading.RLock()
        self._bg_thread: threading.Thread | None = None
        self.status: dict[str, Any] = {
            "state": "idle",
            "configured": False,
            "last_sync_at": None,
            "last_error": None,
            "updated_models": 0,
            "total_remote_models": 0,
            "manifest_url": "",
        }

    def load_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "manifest_url": "",
            "github_repo": "",
            "github_branch": DEFAULT_HUB_BRANCH,
            "proxy_url": "",
            "auto_sync": True,
            "sync_interval_minutes": 15,
            "publish_enabled": False,
        }
        for path in (PROJECT_ROOT / "hub_config.json", self.config_path):
            if path.is_file():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        cfg.update(raw)
                except (OSError, json.JSONDecodeError):
                    pass

        env_url = os.environ.get("AI_STRATEGY_HUB_MANIFEST_URL", "").strip()
        env_repo = os.environ.get("AI_STRATEGY_HUB_REPO", "").strip() or os.environ.get("GITHUB_BACKUP_REPO", "").strip()
        env_branch = os.environ.get("AI_STRATEGY_HUB_BRANCH", "").strip()
        env_proxy = os.environ.get("AI_STRATEGY_HUB_PROXY_URL", "").strip()
        if env_url:
            cfg["manifest_url"] = env_url
        if env_repo:
            cfg["github_repo"] = env_repo
        if env_branch:
            cfg["github_branch"] = env_branch
        if env_proxy:
            cfg["proxy_url"] = env_proxy
        if not cfg.get("manifest_url") and cfg.get("github_repo"):
            repo = str(cfg["github_repo"]).strip().strip("/")
            branch = str(cfg.get("github_branch") or DEFAULT_HUB_BRANCH).strip()
            cfg["manifest_url"] = f"https://raw.githubusercontent.com/{repo}/{branch}/runtime_manifest.json"
        return cfg

    def save_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        cfg = self.load_config()
        for key in (
            "manifest_url",
            "github_repo",
            "github_branch",
            "auto_sync",
            "sync_interval_minutes",
            "publish_enabled",
            "proxy_url",
        ):
            if key in updates and updates[key] is not None:
                cfg[key] = updates[key]
        if updates.get("github_repo") and not updates.get("manifest_url"):
            repo = str(cfg["github_repo"]).strip().strip("/")
            branch = str(cfg.get("github_branch") or DEFAULT_HUB_BRANCH).strip()
            cfg["manifest_url"] = (
                f"https://raw.githubusercontent.com/{repo}/{branch}/runtime_manifest.json" if repo else ""
            )
        cfg.pop("github_token", None)
        atomic_write_json(self.config_path, cfg, ensure_ascii=False, indent=2, attempts=40)
        return cfg

    def _get_publish_token(self) -> str:
        return (
            os.environ.get("AI_STRATEGY_HUB_TOKEN", "").strip()
            or os.environ.get("GITHUB_TOKEN", "").strip()
        )

    def _http_get_bytes(self, url: str, token: str = "", timeout: float = DEFAULT_TIMEOUT_SEC) -> bytes:
        headers = {"User-Agent": "AI-Strategy-ModelHub/1.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    def _github_api(self, url: str, token: str, method: str = "GET", payload: dict | None = None) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "AI-Strategy-ModelHub/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=DEFAULT_TIMEOUT_SEC) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def _ensure_github_branch(self, repo: str, branch: str, token: str) -> bool:
        try:
            self._github_api(f"https://api.github.com/repos/{repo}/git/ref/heads/{branch}", token, method="GET")
            return True
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                return False
        except Exception:
            return False
        try:
            repo_info = self._github_api(f"https://api.github.com/repos/{repo}", token, method="GET")
            default_branch = repo_info.get("default_branch", "main")
            ref_info = self._github_api(f"https://api.github.com/repos/{repo}/git/ref/heads/{default_branch}", token, method="GET")
            base_sha = ref_info["object"]["sha"]
            self._github_api(
                f"https://api.github.com/repos/{repo}/git/refs",
                token,
                method="POST",
                payload={"ref": f"refs/heads/{branch}", "sha": base_sha},
            )
            return True
        except Exception:
            return False

    def _resolve_model_url(self, manifest_url: str, item: dict[str, Any]) -> str:
        explicit = str(item.get("download_url") or "").strip()
        if explicit:
            return explicit
        base = manifest_url.rsplit("/", 1)[0]
        fname = str(item.get("filename") or f"{item['agent_id']}.npz").lstrip("/")
        return f"{base}/{fname}"

    def sync_models(self, on_updated=None) -> dict[str, Any]:
        with self._sync_lock:
            cfg = self.load_config()
            manifest_url = str(cfg.get("manifest_url") or "").strip()
            self.status["manifest_url"] = manifest_url
            self.status["configured"] = bool(manifest_url)
            if not manifest_url:
                self.status.update({"state": "unconfigured", "last_error": None})
                return dict(self.status)

            self.status.update({"state": "syncing", "last_error": None})
            token = self._get_publish_token()
            try:
                raw_manifest = self._http_get_bytes(manifest_url, token=token)
                remote_manifest = json.loads(raw_manifest.decode("utf-8"))
                agents = remote_manifest.get("agents")
                if not isinstance(agents, list):
                    raise ValueError("Remote runtime_manifest.json is missing 'agents' list")
            except Exception as exc:
                self.status.update({
                    "state": "offline",
                    "last_error": str(exc),
                    "last_sync_at": int(time.time()),
                })
                return dict(self.status)

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            updated_count = 0
            verified_agents: list[dict[str, Any]] = []

            with interprocess_lock(self.lock_path, 30.0):
                for item in agents:
                    if not isinstance(item, dict):
                        continue
                    aid = str(item.get("agent_id") or "").strip()
                    group = str(item.get("training_group") or "").strip()
                    expected_sha = str(item.get("sha256") or "").strip().lower()
                    if not aid or group not in {"1v1", "4p"} or not expected_sha:
                        continue
                    fname = Path(str(item.get("filename") or f"{aid}.npz")).name
                    target_path = self.cache_dir / fname

                    if target_path.is_file() and _sha256_file(target_path).lower() == expected_sha:
                        verified_agents.append(item)
                        continue

                    dl_url = self._resolve_model_url(manifest_url, item)
                    try:
                        payload = self._http_get_bytes(dl_url, token=token)
                    except Exception:
                        continue
                    if _sha256_bytes(payload).lower() != expected_sha:
                        continue

                    tmp_path = target_path.with_name(f".{target_path.stem}.{os.getpid()}.tmp.npz")
                    try:
                        tmp_path.write_bytes(payload)
                        ok_npz, _ = _verify_npz_payload(tmp_path, group)
                        if not ok_npz:
                            continue
                        replace_with_retry(tmp_path, target_path, attempts=30)
                        updated_count += 1
                        verified_agents.append(item)
                    finally:
                        if tmp_path.exists():
                            try:
                                tmp_path.unlink()
                            except OSError:
                                pass

                local_manifest = {
                    "format_version": 1,
                    "synced_at": int(time.time()),
                    "manifest_url": manifest_url,
                    "agents": verified_agents,
                }
                atomic_write_json(self.manifest_path, local_manifest, ensure_ascii=False, indent=2, attempts=40)

            self.status.update({
                "state": "synced",
                "last_sync_at": int(time.time()),
                "last_error": None,
                "updated_models": updated_count,
                "total_remote_models": len(verified_agents),
            })
            if updated_count > 0 and callable(on_updated):
                try:
                    on_updated()
                except Exception:
                    pass
            return dict(self.status)

    def sync_models_async(self, on_updated=None) -> bool:
        with self._sync_lock:
            if self._bg_thread is not None and self._bg_thread.is_alive():
                return False
            self._bg_thread = threading.Thread(
                target=self.sync_models,
                kwargs={"on_updated": on_updated},
                name="AI-Strategy-ModelHubSync",
                daemon=True,
            )
            self._bg_thread.start()
            return True

    def publish_promoted_model(
        self,
        *,
        pt_path: str | Path,
        profile: dict[str, Any],
        dtype: str = "float16",
    ) -> dict[str, Any]:
        from neuroplayer_runtime import export_checkpoint_to_npz

        group = str(profile.get("training_group") or "")
        if group not in {"1v1", "4p"}:
            return {"published": False, "reason": "Profile has no valid 1v1/4p training_group"}
        players = 2 if group == "1v1" else 4
        aid = str(profile["agent_id"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.cache_dir / f"{aid}.npz"

        rec = export_checkpoint_to_npz(
            pt_path,
            npz_path,
            profile_id=aid,
            name=str(profile.get("name", aid)),
            training_group=group,
            training_players=players,
            rating=(profile.get("rating") if group == "1v1" else None),
            rating_deviation=(profile.get("rating_deviation") if group == "1v1" else None),
            checkpoint_version=int(profile.get("checkpoint_version", 0)),
            dtype=dtype,
        )

        with interprocess_lock(self.lock_path, 30.0):
            local_data = {"format_version": 1, "agents": []}
            if self.manifest_path.is_file():
                try:
                    local_data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    local_data = {"format_version": 1, "agents": []}
            others = [a for a in local_data.get("agents", []) if a.get("agent_id") != aid]
            local_data["agents"] = others + [rec]
            local_data["updated_at"] = int(time.time())
            atomic_write_json(self.manifest_path, local_data, ensure_ascii=False, indent=2, attempts=40)

        cfg = self.load_config()

        proxy_url = str(cfg.get("proxy_url") or os.environ.get("AI_STRATEGY_HUB_PROXY_URL", "")).strip().rstrip("/")
        if proxy_url:
            try:
                boundary = f"----AIStrategy{int(time.time() * 1000)}"
                meta_bytes = json.dumps(rec, ensure_ascii=False).encode("utf-8")
                file_bytes = npz_path.read_bytes()
                body = (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="metadata"\r\n\r\n'
                    .encode("utf-8")
                    + meta_bytes
                    + f"\r\n--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="file"; filename="{rec["filename"]}"\r\n'
                    f"Content-Type: application/octet-stream\r\n\r\n"
                    .encode("utf-8")
                    + file_bytes
                    + f"\r\n--{boundary}--\r\n".encode("utf-8")
                )
                req = urllib.request.Request(
                    f"{proxy_url}/api/submit_model",
                    data=body,
                    headers={
                        "Content-Type": f"multipart/form-data; boundary={boundary}",
                        "User-Agent": "AI-Strategy-ModelHub/1.0",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45.0) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                    return {
                        "published": bool(result.get("ok")),
                        "cached_locally": True,
                        "via": "proxy",
                        "record": rec,
                    }
            except Exception as exc:
                return {
                    "published": False,
                    "cached_locally": True,
                    "reason": f"Proxy submit failed: {exc}",
                    "record": rec,
                }

        repo = str(cfg.get("github_repo") or "").strip().strip("/")
        branch = str(cfg.get("github_branch") or DEFAULT_HUB_BRANCH).strip()
        token = self._get_publish_token()
        if not (repo and token and cfg.get("publish_enabled", False)):
            return {
                "published": False,
                "cached_locally": True,
                "reason": "Local cache updated; remote Hub publish not enabled or token absent",
                "record": rec,
            }

        if not self._ensure_github_branch(repo, branch, token):
            return {"published": False, "cached_locally": True, "reason": "Could not ensure GitHub hub branch", "record": rec}

        try:
            npz_url = f"https://api.github.com/repos/{repo}/contents/{rec['filename']}"
            existing_sha = None
            try:
                info = self._github_api(f"{npz_url}?ref={branch}", token, method="GET")
                existing_sha = info.get("sha")
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
            upload_payload: dict[str, Any] = {
                "message": f"Update neuroplayer {rec['name']} ({group}) v{rec['checkpoint_version']}",
                "content": base64.b64encode(npz_path.read_bytes()).decode("ascii"),
                "branch": branch,
            }
            if existing_sha:
                upload_payload["sha"] = existing_sha
            self._github_api(npz_url, token, method="PUT", payload=upload_payload)

            manifest_url = f"https://api.github.com/repos/{repo}/contents/runtime_manifest.json"
            for _ in range(3):
                remote_sha = None
                remote_manifest = {"format_version": 1, "agents": []}
                try:
                    info = self._github_api(f"{manifest_url}?ref={branch}", token, method="GET")
                    remote_sha = info.get("sha")
                    decoded = base64.b64decode(info.get("content", "")).decode("utf-8")
                    remote_manifest = json.loads(decoded)
                except urllib.error.HTTPError as exc:
                    if exc.code != 404:
                        raise

                existing_list = [a for a in remote_manifest.get("agents", []) if a.get("agent_id") != aid]
                rec_remote = dict(rec)
                rec_remote["download_url"] = f"https://raw.githubusercontent.com/{repo}/{branch}/{rec['filename']}"
                remote_manifest["agents"] = existing_list + [rec_remote]
                remote_manifest["updated_at"] = int(time.time())

                put_payload: dict[str, Any] = {
                    "message": f"Publish manifest for {rec['name']} ({group}) v{rec['checkpoint_version']}",
                    "content": base64.b64encode(
                        json.dumps(remote_manifest, ensure_ascii=False, indent=2).encode("utf-8")
                    ).decode("ascii"),
                    "branch": branch,
                }
                if remote_sha:
                    put_payload["sha"] = remote_sha
                try:
                    self._github_api(manifest_url, token, method="PUT", payload=put_payload)
                    return {"published": True, "cached_locally": True, "record": rec_remote}
                except urllib.error.HTTPError as exc:
                    if exc.code == 409:
                        time.sleep(0.5)
                        continue
                    raise
        except Exception as exc:
            return {"published": False, "cached_locally": True, "reason": str(exc), "record": rec}
        return {"published": False, "cached_locally": True, "reason": "Conflict updating remote manifest", "record": rec}

    def get_status(self) -> dict[str, Any]:
        cfg = self.load_config()
        cached_count = 0
        if self.manifest_path.is_file():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                cached_count = len(data.get("agents", []))
            except (OSError, json.JSONDecodeError):
                pass
        return {
            **self.status,
            "configured": bool(cfg.get("manifest_url")),
            "manifest_url": str(cfg.get("manifest_url") or ""),
            "github_repo": str(cfg.get("github_repo") or ""),
            "github_branch": str(cfg.get("github_branch") or DEFAULT_HUB_BRANCH),
            "proxy_url": str(cfg.get("proxy_url") or ""),
            "auto_sync": bool(cfg.get("auto_sync", True)),
            "publish_enabled": bool(cfg.get("publish_enabled", False)),
            "publish_token_present": bool(self._get_publish_token()),
            "cached_models": cached_count,
        }


GLOBAL_MODEL_HUB = ModelHubClient()