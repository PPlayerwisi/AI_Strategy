from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

app = FastAPI(title="AI Strategy Hub Proxy", docs_url=None, redoc_url=None)

GITHUB_REPO = os.environ.get("AI_STRATEGY_HUB_REPO", "").strip().strip("/")
GITHUB_BRANCH = os.environ.get("AI_STRATEGY_HUB_BRANCH", "models-hub").strip()
GITHUB_TOKEN = os.environ.get("AI_STRATEGY_HUB_TOKEN", "").strip()
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(8 * 1024 * 1024)))  # 8 MB cap


def _github_api(url: str, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "AI-Strategy-Hub-Proxy/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=25.0) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _validate_npz(raw: bytes, expected_group: str) -> dict[str, Any]:
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if "__meta_json__" not in archive.files:
                raise ValueError("Missing __meta_json__ metadata")
            meta = json.loads(bytes(archive["__meta_json__"].tobytes()).decode("utf-8"))
            if meta.get("format") != "neuroplayer-runtime-npz-v1":
                raise ValueError(f"Unsupported format: {meta.get('format')}")
            if meta.get("training_group") != expected_group:
                raise ValueError("training_group mismatch")
            for req_key in ("stem_conv.weight", "actor.weight", "critic.weight"):
                if req_key not in archive.files:
                    raise ValueError(f"Missing weight tensor: {req_key}")
            return meta
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid .npz model: {exc}") from exc


@app.get("/healthz")
def healthz():
    return {"ok": True, "configured": bool(GITHUB_REPO and GITHUB_TOKEN)}


@app.post("/api/submit_model")
async def submit_model(
    metadata: str = Form(...),
    file: UploadFile = File(...),
):
    if not (GITHUB_REPO and GITHUB_TOKEN):
        raise HTTPException(status_code=503, detail="Proxy is not configured on the server.")

    raw = await file.read()
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is empty or exceeds size limit.")

    try:
        record = json.loads(metadata)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid metadata JSON.") from exc

    agent_id = str(record.get("agent_id") or "").strip()
    group = str(record.get("training_group") or "").strip()
    expected_sha = str(record.get("sha256") or "").strip().lower()
    if not agent_id or group not in {"1v1", "4p"} or not expected_sha:
        raise HTTPException(status_code=400, detail="Missing required metadata fields.")

    actual_sha = hashlib.sha256(raw).hexdigest().lower()
    if actual_sha != expected_sha:
        raise HTTPException(status_code=400, detail="SHA-256 checksum mismatch.")

    _validate_npz(raw, group)
    filename = f"{agent_id}.npz"

    # 1. Upload .npz weights to GitHub
    npz_url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{filename}"
    existing_sha = None
    try:
        info = _github_api(f"{npz_url}?ref={GITHUB_BRANCH}", method="GET")
        existing_sha = info.get("sha")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise HTTPException(status_code=502, detail=f"GitHub read error: {exc.code}")

    put_file_payload: dict[str, Any] = {
        "message": f"Community update: {record.get('name', agent_id)} ({group}) v{record.get('checkpoint_version', 0)}",
        "content": base64.b64encode(raw).decode("ascii"),
        "branch": GITHUB_BRANCH,
    }
    if existing_sha:
        put_file_payload["sha"] = existing_sha
    _github_api(npz_url, method="PUT", payload=put_file_payload)

    manifest_url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/runtime_manifest.json"
    record["filename"] = filename
    record["sha256"] = actual_sha
    record["download_url"] = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_BRANCH}/{filename}"

    for _ in range(3):
        remote_sha = None
        remote_manifest: dict[str, Any] = {"format_version": 1, "agents": []}
        try:
            info = _github_api(f"{manifest_url}?ref={GITHUB_BRANCH}", method="GET")
            remote_sha = info.get("sha")
            decoded = base64.b64decode(info.get("content", "")).decode("utf-8")
            remote_manifest = json.loads(decoded)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise HTTPException(status_code=502, detail=f"Manifest read error: {exc.code}")

        others = [a for a in remote_manifest.get("agents", []) if a.get("agent_id") != agent_id]
        remote_manifest["agents"] = others + [record]
        remote_manifest["updated_at"] = int(time.time())

        put_manifest_payload: dict[str, Any] = {
            "message": f"Update manifest: {record.get('name', agent_id)} ({group}) v{record.get('checkpoint_version', 0)}",
            "content": base64.b64encode(
                json.dumps(remote_manifest, ensure_ascii=False, indent=2).encode("utf-8")
            ).decode("ascii"),
            "branch": GITHUB_BRANCH,
        }
        if remote_sha:
            put_manifest_payload["sha"] = remote_sha
        try:
            _github_api(manifest_url, method="PUT", payload=put_manifest_payload)
            return {"ok": True, "published": True, "agent_id": agent_id, "sha256": actual_sha}
        except urllib.error.HTTPError as exc:
            if exc.code == 409:
                time.sleep(0.5)
                continue
            raise HTTPException(status_code=502, detail=f"Manifest update error: {exc.code}")

    raise HTTPException(status_code=409, detail="Concurrent manifest update conflict, please retry.")