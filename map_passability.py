from __future__ import annotations

from collections import deque
from typing import Iterable
import numpy as np


def castle_positions_for_size(grid_size: int) -> dict[int, tuple[int, int]]:
    n = int(grid_size)
    return {
        1: (n - 1, 0),
        2: (0, n - 1),
        3: (0, 0),
        4: (n - 1, n - 1),
    }


def starting_spawn_tiles(grid_size: int, faction: int) -> list[tuple[int, int]]:
    n = int(grid_size)
    f = int(faction)
    if f == 1:
        return [(n - 1, 0), (n - 1, 1), (n - 2, 0), (n - 2, 1)]
    if f == 2:
        return [(0, n - 1), (0, n - 2), (1, n - 1), (1, n - 2)]
    if f == 3:
        return [(0, 0), (0, 1), (1, 0), (1, 1)]
    if f == 4:
        return [(n - 1, n - 1), (n - 1, n - 2), (n - 2, n - 1), (n - 2, n - 2)]
    raise ValueError(f"Unsupported faction: {faction}")


def validate_map_passability(
    terrain: np.ndarray,
    active_factions: Iterable[int] = (1, 2),
    castle_positions: dict[int, tuple[int, int]] | None = None,
    min_castle_exits: int = 2,
    min_reachable_ratio: float = 0.70,
    min_resource_reachable_ratio: float = 0.60,
) -> tuple[bool, str]:
    arr = np.asarray(terrain, dtype=np.int8)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return False, "Terrain must be a square 2D array"
    n = int(arr.shape[0])
    if n < 10 or n > 64:
        return False, f"Board size {n} is outside supported range 10..64"
    if np.any((arr < 0) | (arr > 3)):
        return False, "Terrain contains invalid codes outside 0..3"

    factions = sorted({int(f) for f in active_factions})
    if len(factions) < 2:
        return True, "ok"

    castles = dict(castle_positions) if castle_positions is not None else castle_positions_for_size(n)
    active_castles: dict[int, tuple[int, int]] = {}
    for f in factions:
        if f not in castles:
            return False, f"Missing castle position for faction {f}"
        cr, cc = int(castles[f][0]), int(castles[f][1])
        if not (0 <= cr < n and 0 <= cc < n):
            return False, f"Castle of faction {f} at {(cr, cc)} is out of bounds"
        if int(arr[cr, cc]) == 0:
            return False, f"Castle tile of faction {f} at {(cr, cc)} is impassable"
        active_castles[f] = (cr, cc)

    for f in factions:
        if castle_positions is None:
            for sr, sc in starting_spawn_tiles(n, f):
                if int(arr[sr, sc]) == 0:
                    return False, f"Starting zone tile {(sr, sc)} for faction {f} is impassable"
        cr, cc = active_castles[f]
        exits = 0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < n and 0 <= nc < n and int(arr[nr, nc]) != 0:
                exits += 1
        if exits < int(min_castle_exits):
            return False, f"Castle of faction {f} has only {exits} open exits (min {min_castle_exits})"

    start = active_castles[factions[0]]
    visited = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in visited and int(arr[nr, nc]) != 0:
                visited.add((nr, nc))
                queue.append((nr, nc))

    for f in factions[1:]:
        pos = active_castles[f]
        if pos not in visited:
            return False, f"Castle of faction {f} at {pos} is unreachable from faction {factions[0]}"

    total_passable = int(np.sum(arr != 0))
    if total_passable <= 0:
        return False, "Map has no passable tiles"

    reachable_ratio = len(visited) / float(total_passable)
    if reachable_ratio < float(min_reachable_ratio):
        return False, f"Reachable passable ratio {reachable_ratio:.2f} is below {min_reachable_ratio:.2f}"

    rich_coords = np.argwhere((arr == 2) | (arr == 3))
    if len(rich_coords) > 0:
        rich_reachable = sum(1 for r, c in rich_coords if (int(r), int(c)) in visited)
        rich_ratio = rich_reachable / float(len(rich_coords))
        if rich_ratio < float(min_resource_reachable_ratio):
            return False, f"Reachable resource ratio {rich_ratio:.2f} is below {min_resource_reachable_ratio:.2f}"

    return True, "ok"


def generate_passable_symmetric_terrain(
    grid_size: int = 18,
    num_players: int = 2,
    rng: np.random.Generator | None = None,
    max_attempts: int = 60,
    mountain_prob: float = 0.16,
    fertile_prob: float = 0.24,
    gold_prob: float = 0.12,
) -> np.ndarray:
    n = int(grid_size)
    players = 4 if int(num_players) == 4 else 2
    active_factions = (1, 2, 3, 4) if players == 4 else (1, 2)
    gen = rng if rng is not None else np.random.default_rng()

    p_m = float(mountain_prob)
    p_f = p_m + float(fertile_prob)
    p_g = p_f + float(gold_prob)
    half = (n + 1) // 2

    for _ in range(max(1, int(max_attempts))):
        terrain = np.ones((n, n), dtype=np.int8)
        if players == 4:
            for r in range(half):
                for c in range(half):
                    roll = float(gen.random())
                    if roll < p_m:
                        t_type = 0
                    elif roll < p_f:
                        t_type = 2
                    elif roll < p_g:
                        t_type = 3
                    else:
                        t_type = 1
                    terrain[r, c] = t_type
                    terrain[r, n - 1 - c] = t_type
                    terrain[n - 1 - r, c] = t_type
                    terrain[n - 1 - r, n - 1 - c] = t_type
        else:
            for r in range(n):
                for c in range(n):
                    if r + c <= n - 1:
                        roll = float(gen.random())
                        if roll < p_m:
                            t_type = 0
                        elif roll < p_f:
                            t_type = 2
                        elif roll < p_g:
                            t_type = 3
                        else:
                            t_type = 1
                        terrain[r, c] = t_type
                        terrain[n - 1 - r, n - 1 - c] = t_type

        terrain[n - 3 :, :3] = 1
        terrain[:3, n - 3 :] = 1
        terrain[n - 1, 2] = 3
        terrain[0, n - 3] = 3
        terrain[n - 3, 1] = 2
        terrain[2, n - 2] = 2

        if players == 4:
            terrain[:3, :3] = 1
            terrain[n - 3 :, n - 3 :] = 1
            terrain[0, 2] = 3
            terrain[n - 1, n - 3] = 3
            terrain[2, 1] = 2
            terrain[n - 3, n - 2] = 2

        ok, _ = validate_map_passability(terrain, active_factions=active_factions)
        if ok:
            return terrain

    fallback = np.ones((n, n), dtype=np.int8)
    fallback[n - 1, 2] = 3
    fallback[0, n - 3] = 3
    fallback[n - 3, 1] = 2
    fallback[2, n - 2] = 2
    if players == 4:
        fallback[0, 2] = 3
        fallback[n - 1, n - 3] = 3
        fallback[2, 1] = 2
        fallback[n - 3, n - 2] = 2
    return fallback
