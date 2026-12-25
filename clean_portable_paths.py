"""Migrate machine-specific absolute paths in registry.json and audit portability."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time

from game_config import NEUROPLAYER_DIR
from neuroplayer_registry import NeuroplayerRegistry


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize hardcoded checkpoint paths and check project portability")
    parser.add_argument("--registry", default=NEUROPLAYER_DIR)
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()

    reg_dir = Path(args.registry)
    reg_file = reg_dir / "registry.json"
    if reg_file.is_file() and not args.no_backup:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        backup_path = reg_dir / f"registry.backup_{stamp}.json"
        shutil.copy2(reg_file, backup_path)
        print(f"Backup created: {backup_path}")

    registry = NeuroplayerRegistry(reg_dir)
    agents = registry.list_agents(sort_by_rating=False)
    abs_remaining = [a.get("name") for a in agents if a.get("checkpoint") and registry.is_absolute_path_str(a.get("checkpoint"))]
    print(f"Checked {len(agents)} profiles in {reg_dir}. Remaining absolute paths: {len(abs_remaining)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
