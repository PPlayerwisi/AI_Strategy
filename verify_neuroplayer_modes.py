"""Read-only audit of 1v1 / 4-player profile assignments and path portability."""
from __future__ import annotations
import argparse
from collections import Counter
from game_config import NEUROPLAYER_DIR
from neuroplayer_registry import NeuroplayerRegistry


def main():
    parser = argparse.ArgumentParser(description="Audit neuroplayer mode assignments without changing files")
    parser.add_argument("--registry", default=NEUROPLAYER_DIR)
    args = parser.parse_args()
    registry = NeuroplayerRegistry(args.registry)
    agents = registry.list_agents(sort_by_rating=False)
    groups = Counter(a.get("training_group") or "unassigned" for a in agents)
    print(f"Profiles: {len(agents)}")
    print(f"1v1: {groups['1v1']} | 4-player: {groups['4p']} | unassigned: {groups['unassigned']}")
    problems = []
    for agent in agents:
        group = agent.get("training_group")
        expected = {"1v1": 2, "4p": 4}.get(group)
        players = agent.get("training_players")
        if group not in {"1v1", "4p"}:
            trained = int(agent.get("training_updates", 0) or 0) > 0 or int(agent.get("games", 0) or 0) > 0
            problems.append((agent, "trained profile has no explicit mode" if trained else "profile is not assigned"))
        elif players is not None and int(players) != expected:
            problems.append((agent, f"training_players={players}, expected={expected}"))
        checkpoint = agent.get("checkpoint")
        if checkpoint:
            if registry.is_absolute_path_str(checkpoint):
                problems.append((agent, f"non-portable absolute checkpoint path: {checkpoint}"))
            resolved = registry.resolve_checkpoint_path(checkpoint)
            if resolved is None:
                problems.append((agent, f"checkpoint missing: {checkpoint}"))
    if problems:
        print("\nProfiles needing attention:")
        for agent, reason in problems:
            print(f"- {agent.get('name')} [{agent.get('agent_id')}]: {reason}")
    else:
        print("Mode assignments and portable checkpoint paths look consistent.")
    print("\nThis command is read-only; it does not modify profiles or checkpoints.")


if __name__ == "__main__":
    main()
