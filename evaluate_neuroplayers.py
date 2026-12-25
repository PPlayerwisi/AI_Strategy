"""CLI for AI-vs-AI tournaments and scripted-style exploitation probes."""
from __future__ import annotations

import argparse
import json
import sys

from game_config import MAP_REPOSITORY_DIR, NEUROPLAYER_DIR
from map_repository import MapRepository
from neuroplayer_registry import NeuroplayerRegistry
from neuroplayer_evaluator import NeuroplayerEvaluator
from neuroplayer_trainer import validate_profile_training_mode


def main():
    parser = argparse.ArgumentParser(description="Evaluate persistent neuroplayers")
    parser.add_argument("--probe-baselines", metavar="AGENT_ID", help="Run aggressive/economic/defensive probes for one profile")
    parser.add_argument("--split", choices=("validation", "evaluation", "challenge"), default="challenge")
    parser.add_argument("--games-per-style", type=int, default=30)
    parser.add_argument("--players", type=int, choices=(2, 4), default=2)
    parser.add_argument("--games", type=int, default=20, help="Games per pair (1v1) or group (4-player)")
    parser.add_argument("--agent-ids", default=None, help="Optional comma-separated profile IDs")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.games <= 0 or args.games_per_style <= 0:
        parser.error("game counts must be positive")

    if args.probe_baselines:
        import torch
        root = NEUROPLAYER_DIR
        registry = NeuroplayerRegistry(root)
        profile = registry.get_agent(args.probe_baselines)
        if profile is None:
            parser.error(f"Unknown neuroplayer: {args.probe_baselines}")
        if not profile.get("checkpoint"):
            parser.error("The selected neuroplayer has no checkpoint")
        try:
            validate_profile_training_mode(profile, 2, context="Baseline probe")
        except ValueError as exc:
            parser.error(str(exc))
        maps = MapRepository(MAP_REPOSITORY_DIR)
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        evaluator = NeuroplayerEvaluator(maps, device=device)
        result = evaluator.evaluate_vs_baselines(
            str(registry.resolve_checkpoint_path(profile["checkpoint"]) or profile["checkpoint"]),
            profile["agent_id"],
            split=args.split,
            games_per_style=args.games_per_style,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    # Delegate the population tournament to the shared manager so both entry
    # points use the same rating updates, checkpoint loading and game engine.
    from neuroplayer_trainer import main as trainer_main
    forwarded = ["--ai-vs-ai", "--players", str(args.players), "--games", str(args.games)]
    if args.agent_ids:
        forwarded.extend(["--agent-ids", args.agent_ids])
    if args.device:
        forwarded.extend(["--device", args.device])
    sys.argv = [sys.argv[0], *forwarded]
    trainer_main()


if __name__ == "__main__":
    main()
