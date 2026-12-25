"""Preflight check for the shared game engine and neuroplayer runtime."""
from __future__ import annotations

import argparse
import importlib.metadata
import random
import sys

import numpy as np
import torch

from game_config import MAP_REPOSITORY_DIR


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "MISSING"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check dependencies and a saved-map game-engine reset")
    parser.add_argument("--players", type=int, choices=(2, 4), default=2)
    parser.add_argument("--split", choices=("train", "validation", "evaluation", "challenge"), default="train")
    parser.add_argument("--root", default=MAP_REPOSITORY_DIR)
    args = parser.parse_args()

    print("Python:", sys.version.split()[0])
    for package in ("torch", "numpy", "gymnasium", "stable-baselines3", "fastapi", "uvicorn"):
        print(f"{package}: {package_version(package)}")
    if package_version("gymnasium") == "MISSING":
        print("ERROR: install dependencies with: python -m pip install -r requirements.txt")
        return 2
    if package_version("stable-baselines3") == "MISSING":
        print("ERROR: stable-baselines3 is required by the legacy model adapter imported by the game engine.")
        return 2

    from map_repository import MapRepository
    from microrts_env import MicroRTSEnv
    from neuroplayer_model import VariableMapActorCritic

    maps = MapRepository(args.root)
    records = maps.list_maps(split=args.split, num_players=args.players)
    if not records:
        print(f"ERROR: no {args.split} maps for {args.players} players in {args.root}")
        return 2

    record, terrain = maps.sample(args.split, args.players, rng=random.Random(2026))
    env = MicroRTSEnv(
        mode="selfplay",
        record_telemetry=False,
        lang="en",
        num_players=args.players,
        grid_size=int(terrain.shape[0]),
        defer_reset=True,
    )
    try:
        env.external_opponent_selection = True
        env.reset(options={"map_terrain": terrain, "map_id": record["map_id"]})
        if env.current_map_id != record["map_id"] or not np.array_equal(env.terrain, terrain):
            raise RuntimeError("The game engine did not load the selected persisted map exactly")
        kind, pos, action_mask = env.get_current_p1_entity_and_mask()
        policy_obs = env.get_policy_observation(kind, pos, faction=1)
        if policy_obs["map"].shape != (32, terrain.shape[0], terrain.shape[1]):
            raise RuntimeError(f"Unexpected spatial observation shape: {policy_obs['map'].shape}")
        if policy_obs["global"].shape != (41,):
            raise RuntimeError(f"Unexpected global observation shape: {policy_obs['global'].shape}")
        if action_mask.shape != (30,) or not bool(np.any(action_mask)):
            raise RuntimeError("The initial entity has no valid action mask")

        policy = VariableMapActorCritic(width=24).eval()
        action, _, value, _ = policy.act(
            policy_obs["map"], policy_obs["global"], action_mask,
            device="cpu", deterministic=True,
        )
        if not bool(action_mask[action]) or not np.isfinite(value):
            raise RuntimeError("The policy returned an illegal action or non-finite value")
        env.step(int(action))
        print(f"OK: loaded saved map {record['map_id']} ({terrain.shape[0]}x{terrain.shape[1]}, {args.players} players)")
        print(f"OK: observation 32x{terrain.shape[0]}x{terrain.shape[1]} + 41 global features; action={action}")
        print("OK: one legal policy action was applied by MicroRTSEnv")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
