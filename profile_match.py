"""Where does the time go in ONE evaluation game? (run on the real machine)

    .\\.venv\\Scripts\\python.exe profile_match.py
    .\\.venv\\Scripts\\python.exe profile_match.py --threads 1

Prints seconds per game and the share spent in: neural network forward pass,
observation building, and the rest of the game engine.
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import time
from pathlib import Path

from game_config import MAP_REPOSITORY_DIR, NEUROPLAYER_DIR
from map_repository import MapRepository
from neuroplayer_evaluator import NeuroplayerEvaluator
from neuroplayer_registry import NeuroplayerRegistry
from research_benchmark import resolve_checkpoint_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads(N) before the test")
    ap.add_argument("--games", type=int, default=2)
    args = ap.parse_args()

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    root = Path(__file__).resolve().parent
    reg = NeuroplayerRegistry(NEUROPLAYER_DIR)
    profiles = [p for p in reg.list_agents(active_only=True) if p.get("training_group") == "1v1"]
    ckpts = [resolve_checkpoint_path(str(p.get("checkpoint", "")), root) for p in profiles]
    ckpts = [c for c in ckpts if c][:2]
    if len(ckpts) < 2:
        raise SystemExit("Need two 1v1 profiles with checkpoints")
    maps = MapRepository(MAP_REPOSITORY_DIR)
    ev = NeuroplayerEvaluator(maps)
    rec = maps.list_maps(split="evaluation", num_players=2)[0]
    full, terrain = maps.load_map(rec["map_id"])
    ids = {1: "A", 2: "B"}
    ev.play_match({1: str(ckpts[0]), 2: str(ckpts[1])}, ids, full, terrain)  # warm-up (loads + caches)

    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    turns = []
    for _ in range(args.games):
        turns.append(ev.play_match({1: str(ckpts[0]), 2: str(ckpts[1])}, ids, full, terrain).game_length)
    pr.disable()
    total = time.perf_counter() - t0
    st = pstats.Stats(pr)

    def cum(substr):
        return sum(v[3] for k, v in st.stats.items() if substr in k[2] or substr in k[0] and k[2] == substr)

    def calls(name):
        return sum(v[0] for k, v in st.stats.items() if k[2] == name)

    nn = sum(v[3] for k, v in st.stats.items() if k[2] == "predict_action" and "neuroplayer_model" in k[0])
    obs = sum(v[3] for k, v in st.stats.items() if k[2] == "get_policy_observation")
    n_calls = calls("get_policy_observation")
    print(f"threads={torch.get_num_threads()} games={args.games} turns={turns}")
    print(f"seconds per game : {total / args.games:.1f}")
    print(f"model decisions  : {n_calls // args.games} per game")
    print(f"neural network   : {nn / total * 100:5.1f}% of time ({nn / max(1, n_calls) * 1000:.2f} ms per decision)")
    print(f"observation build: {obs / total * 100:5.1f}%")
    print(f"engine and rest  : {(1 - (nn + obs) / total) * 100:5.1f}%")
    print("\nTop 12 by cumulative time:")
    st.sort_stats("cumulative").print_stats(12)


if __name__ == "__main__":
    main()
