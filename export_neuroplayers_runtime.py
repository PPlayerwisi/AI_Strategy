from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from game_config import NEUROPLAYER_DIR, PROJECT_ROOT
from neuroplayer_registry import NeuroplayerRegistry
from neuroplayer_runtime import export_checkpoint_to_npz, resolve_checkpoint_path


def export_population_runtime(
    registry_dir: str | Path = NEUROPLAYER_DIR,
    output_dir: str | Path = "./build/bundled_neuroplayers",
    dtype: str = "float16",
) -> dict:
    reg_root = Path(registry_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "runtime_manifest.json"

    if not (reg_root / "registry.json").is_file():
        manifest = {"format_version": 1, "exported_at": int(time.time()), "agents": []}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    registry = NeuroplayerRegistry(str(reg_root))
    search_roots = [PROJECT_ROOT, Path.cwd(), reg_root, reg_root.parent.parent]

    exported = []
    skipped = []
    for profile in registry.list_agents(active_only=True, sort_by_rating=True):
        group = profile.get("training_group")
        if group not in {"1v1", "4p"}:
            continue
        players = 2 if group == "1v1" else 4
        ckpt = registry.resolve_checkpoint_path(profile.get("checkpoint")) or resolve_checkpoint_path(str(profile.get("checkpoint", "")), search_roots)
        if ckpt is None:
            skipped.append({"agent_id": profile["agent_id"], "name": profile.get("name"), "reason": "missing checkpoint"})
            continue
        npz_path = out_root / f"{profile['agent_id']}.npz"
        rec = export_checkpoint_to_npz(
            ckpt,
            npz_path,
            profile_id=profile["agent_id"],
            name=profile.get("name", profile["agent_id"]),
            training_group=group,
            training_players=players,
            rating=(profile.get("rating") if group == "1v1" else None),
            rating_deviation=(profile.get("rating_deviation") if group == "1v1" else None),
            checkpoint_version=int(profile.get("checkpoint_version", 0)),
            dtype=dtype,
        )
        exported.append(rec)

    manifest = {
        "format_version": 1,
        "exported_at": int(time.time()),
        "dtype": dtype,
        "counts": {
            "1v1": sum(1 for x in exported if x["training_group"] == "1v1"),
            "4p": sum(1 for x in exported if x["training_group"] == "4p"),
        },
        "agents": exported,
        "skipped": skipped,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Export trained neuroplayers into safe pickle-free NumPy runtime packs")
    parser.add_argument("--registry", default=NEUROPLAYER_DIR)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "build" / "bundled_neuroplayers"))
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()

    manifest = export_population_runtime(args.registry, args.output, dtype=args.dtype)
    counts = manifest.get("counts", {"1v1": 0, "4p": 0})
    print(f"Exported {len(manifest.get('agents', []))} neuroplayers (1v1: {counts.get('1v1', 0)}, 4p: {counts.get('4p', 0)}) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
