"""Player-profile match accounting with a strict 1v1-only research rating."""
from __future__ import annotations

from typing import Any

PLAYER_INITIAL_RATING = 10.0


def apply_player_match_result(
    profile: dict[str, Any],
    *,
    won: bool,
    num_players: int,
    initial_rating: float = PLAYER_INITIAL_RATING,
) -> dict[str, Any]:
    """Update aggregate counters for every mode, but update rating only in 1v1.

    Four-player results are useful match history, not Elo observations. They must
    never move the profile's research rating or its 1v1 opponent-selection signal.
    The supplied dictionary is updated in place and returned for convenience.
    """
    players = int(num_players)
    if players not in (2, 4):
        raise ValueError("num_players must be 2 or 4")

    result = "wins" if won else "losses"
    profile["matches"] = int(profile.get("matches", 0) or 0) + 1
    if won:
        profile["wins"] = int(profile.get("wins", 0) or 0) + 1
    else:
        profile["losses"] = int(profile.get("losses", 0) or 0) + 1
    profile.setdefault("mode_stats", {})
    mode_key = "1v1" if players == 2 else "4p"
    stats = profile["mode_stats"].setdefault(mode_key, {"matches": 0, "wins": 0, "losses": 0})
    stats["matches"] = int(stats.get("matches", 0) or 0) + 1
    stats[result] = int(stats.get(result, 0) or 0) + 1

    if players == 2:
        current = float(profile.get("base_rating", initial_rating))
        profile["base_rating"] = round(current + 4.5, 2) if won else round(max(10.0, current - 2.0), 2)
        profile["rating_scope"] = "1v1"
    else:
        # Preserve the stored 1v1 rating exactly. In particular, do not apply
        # a win/loss delta or recalibrate it from four-player outcomes.
        profile.setdefault("base_rating", float(initial_rating))
        profile["rating_scope"] = "1v1"
    return profile
