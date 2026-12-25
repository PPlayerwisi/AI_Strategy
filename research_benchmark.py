"""Fast, headless NN-vs-NN benchmark and Generation-based DDA experiment.

Implements the methodology of the research paper:

    dI = round((W_p - W_target) * K_shift),   W_target = 0.50,
    balanced corridor [0.40, 0.60], BRR / MAE metrics, 1000-match scenario with
    a player-skill spike at match 500, compared with Static Easy / Static Hard.

Two stages (so the expensive part is done once and is resumable):

1. ``collect``  - plays real games between neuroplayers (all pairs, evaluation
                  maps, both sides) in parallel worker processes and appends every
                  result to ``games.jsonl``. Interrupt and re-run at any time.
2. ``report``   - ranks the neuroplayers from those games, builds the DDA ladder,
                  runs the 1000-match experiment many times by resampling the REAL
                  game outcomes, and writes charts + JSON/CSV summaries.

``demo`` runs the whole pipeline with scripted stand-ins (no checkpoints needed)
and writes clearly labelled SYNTHETIC output. It exists to verify the tooling.

Windows PowerShell examples::

    .\\.venv\\Scripts\\python.exe research_benchmark.py collect --games-per-pair 40 --workers 6
    .\\.venv\\Scripts\\python.exe research_benchmark.py report
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import sys
import time
import warnings
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

CORRIDOR = (0.40, 0.60)
TARGET = 0.50


# --------------------------------------------------------------------------- #
# Agents
# --------------------------------------------------------------------------- #
class NoisyScriptedAgent:
    """DEMO ONLY: scripted archetype that plays a random legal action with
    probability ``epsilon``. Higher epsilon = weaker, giving a known ladder."""

    def __init__(self, style: str, epsilon: float, seed: int):
        from neuroplayer_evaluator import ScriptedArchetypeAgent
        self.inner = ScriptedArchetypeAgent(style)
        self.epsilon = float(epsilon)
        self.rng = random.Random(seed)

    def predict_action(self, map_obs, global_obs, action_mask, deterministic=True, temperature=1.0):
        valid = np.flatnonzero(np.asarray(action_mask, dtype=bool))
        if len(valid) and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        return self.inner.predict_action(map_obs, global_obs, action_mask, deterministic, temperature)


def resolve_checkpoint_path(path: str, project_root: Path) -> Path | None:
    """Find a checkpoint even when the registry stores an old absolute Windows
    path (e.g. D:\\...\\selfplay_pool\\...) after the folder was moved."""
    if not path:
        return None
    direct = Path(path)
    if direct.is_file():
        return direct
    normalized = str(path).replace("\\", "/")
    marker = "selfplay_pool/"
    if marker in normalized:
        candidate = project_root / (marker + normalized.split(marker, 1)[1])
        if candidate.is_file():
            return candidate
    relative = project_root / normalized
    return relative if relative.is_file() else None


def load_registry_agents(registry_root: str, group: str, limit: int | None, project_root: Path) -> list[dict[str, Any]]:
    from neuroplayer_registry import NeuroplayerRegistry
    registry = NeuroplayerRegistry(registry_root)
    agents = []
    for profile in registry.list_agents(active_only=True, sort_by_rating=True):
        if profile.get("training_group") != group:
            continue  # modes are never mixed
        ckpt = resolve_checkpoint_path(str(profile.get("checkpoint", "")), project_root)
        if ckpt is None:
            print(f"  skip {profile.get('name')}: checkpoint not found", flush=True)
            continue
        agents.append({"id": profile["agent_id"], "name": profile.get("name", profile["agent_id"]),
                       "checkpoint": str(ckpt)})
    if limit:
        agents = agents[: int(limit)]
    return agents


def demo_agents(count: int) -> list[dict[str, Any]]:
    eps = np.linspace(0.95, 0.0, int(count))
    return [{"id": f"demo_{i:02d}", "name": f"Demo eps={e:.2f}", "demo_epsilon": float(e)} for i, e in enumerate(eps)]


# --------------------------------------------------------------------------- #
# Stage 1: collecting real games
# --------------------------------------------------------------------------- #
def plan_jobs(agents: list[dict], map_ids: list[str], games_per_pair: int) -> list[dict]:
    """Every pair plays on `games_per_pair/2` maps, each map from both sides."""
    if games_per_pair % 2:
        raise ValueError("--games-per-pair must be even (each map is played from both sides)")
    maps_per_pair = games_per_pair // 2
    jobs = []
    for pair_idx, (a, b) in enumerate(itertools.combinations(agents, 2)):
        for k in range(maps_per_pair):
            map_id = map_ids[(pair_idx * 7 + k) % len(map_ids)]
            for a_faction in (1, 2):
                jobs.append({"a": a, "b": b, "map_id": map_id, "a_faction": a_faction})
    return jobs


def job_key(job: dict) -> str:
    return f"{job['a']['id']}|{job['b']['id']}|{job['map_id']}|{job['a_faction']}"


_state: dict[str, Any] = {}


def _worker_init():
    try:
        import torch
        torch.set_num_threads(1)  # many small CNN calls scale across processes, not threads
    except Exception:
        pass


def _play_job(payload: dict) -> dict:
    from map_repository import MapRepository
    from neuroplayer_evaluator import NeuroplayerEvaluator

    started = time.perf_counter()
    ev = _state.get("ev")
    if ev is None or str(ev.maps.root) != payload["maps_root"]:
        ev = NeuroplayerEvaluator(MapRepository(payload["maps_root"]), device=payload.get("device", "cpu"))
        _state["ev"] = ev
    job = payload["job"]
    a, b, a_faction = job["a"], job["b"], int(job["a_faction"])
    b_faction = 2 if a_faction == 1 else 1
    full, terrain = ev.maps.load_map(job["map_id"])
    ids = {a_faction: a["id"], b_faction: b["id"]}
    if "demo_epsilon" in a:  # synthetic stand-ins
        baseline = {
            a_faction: NoisyScriptedAgent("aggressive", a["demo_epsilon"], seed=hash(job_key(job)) % 99991),
            b_faction: NoisyScriptedAgent("aggressive", b["demo_epsilon"], seed=hash(job_key(job)) % 99989 + 1),
        }
        result = ev.play_match({}, ids, full, terrain, deterministic=True, baseline_agents=baseline)
    else:
        result = ev.play_match({a_faction: a["checkpoint"], b_faction: b["checkpoint"]}, ids, full, terrain,
                               deterministic=True)
    return {
        "key": job_key(job), "a": a["id"], "b": b["id"], "map": job["map_id"], "a_faction": a_faction,
        "winner": "a" if result.winner_agent_id == a["id"] else "b",
        "turns": int(result.game_length), "sec": round(time.perf_counter() - started, 3),
    }


def collect(agents: list[dict], maps_root: str, out_dir: Path, games_per_pair: int, workers: int,
            device: str = "cpu", split: str = "evaluation", max_games: int | None = None) -> Path:
    from map_repository import MapRepository
    out_dir.mkdir(parents=True, exist_ok=True)
    repo = MapRepository(maps_root)
    records = repo.list_maps(split=split, num_players=2)
    if not records:
        raise SystemExit(f"No 2-player '{split}' maps found in {maps_root}")
    map_ids = [r["map_id"] for r in records]
    jobs = plan_jobs(agents, map_ids, games_per_pair)
    games_path = out_dir / "games.jsonl"
    (out_dir / "agents.json").write_text(json.dumps(agents, ensure_ascii=False, indent=2), encoding="utf-8")

    done = set()
    if games_path.exists():
        for line in games_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                pass  # a half-written last line after an interruption
    todo = [j for j in jobs if job_key(j) not in done]
    if max_games:
        todo = todo[: int(max_games)]
    print(f"Agents: {len(agents)} | pairs: {len(agents) * (len(agents) - 1) // 2} | planned games: {len(jobs)} "
          f"| already done: {len(done)} | to play now: {len(todo)} | workers: {workers}", flush=True)
    if not todo:
        return games_path

    payloads = [{"job": j, "maps_root": str(maps_root), "device": device} for j in todo]
    t0 = time.perf_counter()
    finished = 0
    if games_path.exists() and games_path.stat().st_size:
        with games_path.open("rb") as probe:  # an interrupted run may leave a half line without newline
            probe.seek(-1, os.SEEK_END)
            needs_newline = probe.read(1) != b"\n"
    else:
        needs_newline = False
    with games_path.open("a", encoding="utf-8") as fh:
        if needs_newline:
            fh.write("\n")

        def record(row):
            nonlocal finished
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            finished += 1
            if finished % max(1, min(20, len(todo) // 10 or 1)) == 0 or finished == len(todo):
                rate = finished / (time.perf_counter() - t0)
                eta = (len(todo) - finished) / rate if rate else float("inf")
                print(f"  {finished}/{len(todo)} games | {rate:.2f} games/s | ETA {eta / 60:.1f} min", flush=True)

        if workers <= 1:
            _worker_init()
            for p in payloads:
                record(_play_job(p))
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
                for fut in as_completed([pool.submit(_play_job, p) for p in payloads]):
                    record(fut.result())
    print(f"Done in {(time.perf_counter() - t0) / 60:.1f} min -> {games_path}", flush=True)
    return games_path


# --------------------------------------------------------------------------- #
# Stage 2: strength ranking and the DDA experiment
# --------------------------------------------------------------------------- #
def load_games(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def build_outcomes(rows: list[dict]) -> dict[tuple[str, str], list[int]]:
    """outcomes[(p, o)] = list of 1/0: did p beat o (real games, both sides)."""
    out: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in rows:
        a_won = 1 if r["winner"] == "a" else 0
        out[(r["a"], r["b"])].append(a_won)
        out[(r["b"], r["a"])].append(1 - a_won)
    return out


def bradley_terry(ids: list[str], outcomes: dict, iterations: int = 400) -> dict[str, float]:
    """Strength scores from pairwise results (MM algorithm, +0.5 smoothing)."""
    wins = {i: 0.0 for i in ids}
    games: dict[tuple[str, str], float] = {}
    for (p, o), res in outcomes.items():
        if p in wins and o in wins and p != o:
            wins[p] += sum(res) + 0.5
            games[(p, o)] = len(res) + 1.0
    s = {i: 1.0 for i in ids}
    for _ in range(iterations):
        new = {}
        for i in ids:
            denom = sum(games.get((i, j), 0.0) / (s[i] + s[j]) for j in ids if j != i)
            new[i] = wins[i] / denom if denom > 0 else s[i]
        norm = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        s = {i: v / norm for i, v in new.items()}
    return s


def _round_half_away(x: float) -> int:
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def simulate_run(rng: random.Random, ladder: list[str], outcomes: dict, mode: str, matches: int, spike_at: int,
                 proxy_before: str, proxy_after: str, window: int, k_shift: float, start_index: int,
                 static_index: int) -> tuple[np.ndarray, np.ndarray]:
    """One scenario. Returns (rolling win rate, opponent ladder index) per match."""
    k = len(ladder)
    idx = static_index if mode != "dda" else start_index
    hist: deque[int] = deque(maxlen=window)
    rolling = np.full(matches, np.nan)
    index_trace = np.zeros(matches, dtype=np.int32)
    for m in range(matches):
        player = proxy_before if m < spike_at else proxy_after
        opponent = ladder[idx]
        if player == opponent:
            win = 1 if rng.random() < 0.5 else 0  # mirror match, symmetric by construction
        else:
            res = outcomes[(player, opponent)]
            win = res[rng.randrange(len(res))]
        index_trace[m] = idx
        hist.append(win)
        if len(hist) >= window:
            w_p = sum(hist) / len(hist)
            rolling[m] = w_p
            if mode == "dda":
                idx = min(k - 1, max(0, idx + _round_half_away((w_p - TARGET) * k_shift)))
    return rolling, index_trace


def run_metrics(rolling: np.ndarray, spike_at: int, window: int) -> dict[str, float]:
    valid = ~np.isnan(rolling)
    in_band = (rolling >= CORRIDOR[0]) & (rolling <= CORRIDOR[1]) & valid
    abs_err = np.abs(rolling - TARGET)

    def part(sel):
        sel = sel & valid
        return (float(in_band[sel].mean()) if sel.any() else float("nan"),
                float(abs_err[sel].mean()) if sel.any() else float("nan"))

    idx = np.arange(len(rolling))
    brr, mae = part(np.ones(len(rolling), dtype=bool))
    brr_pre, mae_pre = part(idx < spike_at)
    brr_post, mae_post = part(idx >= spike_at)
    recovery = float("nan")  # matches after the spike until 'window' consecutive matches are in band
    run = 0
    for m in range(spike_at, len(rolling)):
        run = run + 1 if in_band[m] else 0
        if run >= window:
            recovery = float(m - spike_at - window + 1)
            break
    return {"BRR": brr, "MAE": mae, "BRR_pre": brr_pre, "MAE_pre": mae_pre, "BRR_post": brr_post,
            "MAE_post": mae_post, "recovery_matches": recovery}


def ci95(values: list[float]) -> tuple[float, float, float]:
    arr = np.array([v for v in values if not math.isnan(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def coverage_analysis(ladder: list[str], outcomes: dict) -> list[dict]:
    """For every neuroplayer acting as a 'player': is there an opponent in the
    pool whose real win rate against that player lies in the corridor?"""
    rows = []
    for p in ladder:
        best, best_rate, n_in = None, None, 0
        for o in ladder:
            if o == p:
                continue
            res = outcomes.get((p, o))
            if not res:
                continue
            rate = sum(res) / len(res)
            if CORRIDOR[0] <= rate <= CORRIDOR[1]:
                n_in += 1
            if best_rate is None or abs(rate - TARGET) < abs(best_rate - TARGET):
                best, best_rate = o, rate
        rows.append({"player": p, "best_opponent": best, "best_win_rate": best_rate,
                     "opponents_in_corridor": n_in,
                     "covered": bool(best_rate is not None and CORRIDOR[0] <= best_rate <= CORRIDOR[1])})
    return rows


def run_report(out_dir: Path, runs: int, matches: int, spike_at: int, window: int, k_shift: float | None,
               skill_before: float, skill_after: float, seed: int, synthetic: bool) -> dict:
    agents = json.loads((out_dir / "agents.json").read_text(encoding="utf-8"))
    names = {a["id"]: a.get("name", a["id"]) for a in agents}
    rows = load_games(out_dir / "games.jsonl")
    if not rows:
        raise SystemExit("games.jsonl is empty - run 'collect' first")
    outcomes = build_outcomes(rows)
    ids = [a["id"] for a in agents]
    strength = bradley_terry(ids, outcomes)
    ladder = sorted(ids, key=lambda i: strength[i])  # index 0 = weakest
    k = len(ladder)
    missing = [(p, o) for p in ladder for o in ladder if p != o and (p, o) not in outcomes]
    if missing:
        raise SystemExit(f"{len(missing)} pairings have no games yet (e.g. {missing[0]}); finish 'collect' first")
    k_shift = float(k_shift) if k_shift is not None else max(1.0, 10.0 * (k - 1) / 100.0)

    def proxy(p):
        return ladder[int(round(p * (k - 1)))]

    p_before, p_after = proxy(skill_before), proxy(skill_after)
    easy_idx, hard_idx, start_idx = int(round(0.10 * (k - 1))), k - 1, int(round(0.5 * (k - 1)))
    modes = {"Static Easy": ("static", easy_idx), "Static Hard": ("static", hard_idx), "Proposed DDA": ("dda", start_idx)}

    rng = random.Random(seed)
    traces: dict[str, list[np.ndarray]] = {m: [] for m in modes}
    idx_traces: dict[str, list[np.ndarray]] = {m: [] for m in modes}
    metrics: dict[str, list[dict]] = {m: [] for m in modes}
    for _ in range(runs):
        for label, (mode, sidx) in modes.items():
            rolling, itr = simulate_run(rng, ladder, outcomes, mode, matches, spike_at, p_before, p_after,
                                        window, k_shift, start_idx, sidx)
            traces[label].append(rolling)
            idx_traces[label].append(itr)
            metrics[label].append(run_metrics(rolling, spike_at, window))

    summary: dict[str, Any] = {
        "synthetic_demo": synthetic,
        "settings": {"runs": runs, "matches": matches, "spike_at": spike_at, "window": window, "K_shift": k_shift,
                     "corridor": CORRIDOR, "target": TARGET, "ladder_size": k, "player_before": names[p_before],
                     "player_after": names[p_after], "static_easy_index": easy_idx, "static_hard_index": hard_idx,
                     "dda_start_index": start_idx, "games_used": len(rows)},
        "ladder_weak_to_strong": [{"index": i, "id": a, "name": names[a], "strength": round(strength[a], 4)}
                                  for i, a in enumerate(ladder)],
        "modes": {}, "coverage": {},
    }
    for label in modes:
        entry = {}
        for key in ("BRR", "MAE", "BRR_pre", "BRR_post", "MAE_post", "recovery_matches"):
            mean, lo, hi = ci95([m[key] for m in metrics[label]])
            entry[key] = {"mean": mean, "ci95_low": lo, "ci95_high": hi}
        summary["modes"][label] = entry
    cov = coverage_analysis(ladder, outcomes)
    summary["coverage"] = {
        "players_with_balanced_opponent": sum(1 for r in cov if r["covered"]), "players_total": len(cov),
        "share": sum(1 for r in cov if r["covered"]) / max(1, len(cov)), "details": cov}
    pair_rates = [sum(v) / len(v) for (p, o), v in outcomes.items() if p < o]
    summary["pairs_in_corridor"] = {
        "share": float(np.mean([CORRIDOR[0] <= r <= CORRIDOR[1] for r in pair_rates])) if pair_rates else None,
        "pairs": len(pair_rates)}

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "summary_modes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "BRR_mean", "BRR_ci_low", "BRR_ci_high", "MAE_mean", "MAE_ci_low", "MAE_ci_high"])
        for label, e in summary["modes"].items():
            w.writerow([label, e["BRR"]["mean"], e["BRR"]["ci95_low"], e["BRR"]["ci95_high"],
                        e["MAE"]["mean"], e["MAE"]["ci95_low"], e["MAE"]["ci95_high"]])
    draw_charts(out_dir, summary, ladder, names, outcomes, traces, idx_traces, spike_at, matches, window,
                p_before, p_after, strength)
    return summary


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def draw_charts(out_dir, summary, ladder, names, outcomes, traces, idx_traces, spike_at, matches, window,
                p_before, p_after, strength):
    warnings.filterwarnings("ignore", message="All-NaN slice")  # first window-1 matches have no rolling rate
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Static Easy": "#4c9f70", "Static Hard": "#c0504d", "Proposed DDA": "#2f6db5"}
    x = np.arange(matches)
    tag = "  [SYNTHETIC DEMO - not your neuroplayers]" if summary["synthetic_demo"] else ""
    k = len(ladder)

    # ---- Figure 1: the paper's experiment -------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    a = ax[0, 0]
    a.axhspan(*CORRIDOR, color="#bbbbbb", alpha=0.35, label="Corridor 0.40-0.60")
    for label, arrs in traces.items():
        st = np.vstack(arrs)
        med = np.nanmedian(st, axis=0)
        lo, hi = np.nanpercentile(st, 25, axis=0), np.nanpercentile(st, 75, axis=0)
        a.plot(x, med, color=colors[label], lw=1.4, label=label)
        a.fill_between(x, lo, hi, color=colors[label], alpha=0.12)
    a.axvline(spike_at, color="k", ls="--", lw=1)
    a.text(spike_at + 8, 0.02, "player skill spike", fontsize=8)
    a.set(ylim=(0, 1), xlabel="Match number", ylabel=f"Player win rate (rolling {window})",
          title="Player win rate: median and IQR over runs")
    a.legend(loc="upper left", fontsize=8)

    a = ax[0, 1]
    st = np.vstack(idx_traces["Proposed DDA"]).astype(float)
    a.plot(x, np.median(st, axis=0), color=colors["Proposed DDA"], label="DDA opponent index (median)")
    a.fill_between(x, np.percentile(st, 25, axis=0), np.percentile(st, 75, axis=0),
                   color=colors["Proposed DDA"], alpha=0.15)
    a.step([0, spike_at, matches], [ladder.index(p_before), ladder.index(p_after), ladder.index(p_after)],
           where="post", color="k", ls=":", label="Simulated player strength (ladder index)")
    a.set(xlabel="Match number", ylabel="Ladder index (0 = weakest)", ylim=(-0.5, k - 0.5),
          title="Generation index chosen by DDA")
    a.legend(fontsize=8)

    a = ax[1, 0]
    labels = list(summary["modes"])
    brr = [summary["modes"][m]["BRR"]["mean"] * 100 for m in labels]
    err_lo = [(summary["modes"][m]["BRR"]["mean"] - summary["modes"][m]["BRR"]["ci95_low"]) * 100 for m in labels]
    err_hi = [(summary["modes"][m]["BRR"]["ci95_high"] - summary["modes"][m]["BRR"]["mean"]) * 100 for m in labels]
    bars = a.bar(labels, brr, yerr=[err_lo, err_hi], color=[colors[m] for m in labels], capsize=5)
    for bar, m in zip(bars, labels):
        a.text(bar.get_x() + bar.get_width() / 2, 2,
               f"MAE {summary['modes'][m]['MAE']['mean']:.2f}", ha="center", fontsize=9, color="white")
    a.set(ylabel="BRR, % of matches inside corridor", ylim=(0, 100),
          title="Balance Retention Rate (mean, 95% interval over runs)")

    a = ax[1, 1]
    n = k
    mat = np.full((n, n), np.nan)
    for i, p in enumerate(ladder):
        for j, o in enumerate(ladder):
            if i != j and (p, o) in outcomes:
                mat[i, j] = np.mean(outcomes[(p, o)])
    im = a.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, origin="lower")
    for i in range(n):
        for j in range(n):
            if not np.isnan(mat[i, j]) and CORRIDOR[0] <= mat[i, j] <= CORRIDOR[1]:
                a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="k", lw=1.2))
    a.set(xlabel="Opponent (weak -> strong)", ylabel="Player (weak -> strong)",
          title="Real pairwise win rate of player vs opponent\n(black outline = inside 0.40-0.60)")
    fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle("Generation-based DDA experiment" + tag, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "dda_experiment.png", dpi=140)
    plt.close(fig)

    # ---- Figure 2: coverage of the neuroplayer pool ----------------------------------------
    cov = summary["coverage"]["details"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    ids = [r["player"] for r in cov]
    rates = [np.nan if r["best_win_rate"] is None else r["best_win_rate"] for r in cov]
    cols = ["#2f6db5" if r["covered"] else "#c0504d" for r in cov]
    ax[0].axhspan(*CORRIDOR, color="#bbbbbb", alpha=0.4)
    ax[0].bar(range(len(ids)), rates, color=cols)
    ax[0].set(ylim=(0, 1), xlabel="Player (weak -> strong)", ylabel="Win rate vs its best-matched opponent",
              title=f"Pool coverage: {summary['coverage']['players_with_balanced_opponent']}/"
                    f"{summary['coverage']['players_total']} players have a balanced opponent "
                    f"({summary['coverage']['share'] * 100:.0f}%)")
    ax[0].set_xticks(range(len(ids)))
    ax[0].set_xticklabels([str(i) for i in range(len(ids))], fontsize=7)
    ax[1].bar(range(len(ids)), [r["opponents_in_corridor"] for r in cov], color="#6a8caf")
    ax[1].set(xlabel="Player (weak -> strong)", ylabel="Number of opponents inside corridor",
              title=f"Pairs inside corridor overall: {summary['pairs_in_corridor']['share'] * 100:.0f}%"
              if summary["pairs_in_corridor"]["share"] is not None else "Pairs inside corridor")
    fig.suptitle("How much of the pool can give a 40-60% game" + tag, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "pool_coverage.png", dpi=140)
    plt.close(fig)


def write_synthetic_games(out_dir: Path, agents: int, games_per_pair: int, elo_spread: float, seed: int):
    """SYNTHETIC: pairwise outcomes from a logistic Elo model with known strengths.
    Used only to test the simulation/charts; says nothing about your neuroplayers."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    ags = [{"id": f"syn_{i:02d}", "name": f"Synthetic {i:02d}"} for i in range(agents)]
    elo = {a["id"]: elo_spread * i / max(1, agents - 1) for i, a in enumerate(ags)}
    (out_dir / "agents.json").write_text(json.dumps(ags, indent=2), encoding="utf-8")
    with (out_dir / "games.jsonl").open("w", encoding="utf-8") as fh:
        for a, b in itertools.combinations(ags, 2):
            p_a = 1.0 / (1.0 + 10 ** ((elo[b["id"]] - elo[a["id"]]) / 400.0))
            for g in range(games_per_pair):
                fh.write(json.dumps({"key": f"{a['id']}|{b['id']}|{g}", "a": a["id"], "b": b["id"],
                                     "map": f"m{g // 2}", "a_faction": 1 + g % 2,
                                     "winner": "a" if rng.random() < p_a else "b", "turns": 0, "sec": 0}) + "\n")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _default_workers() -> int:
    return max(1, min(6, (os.cpu_count() or 2) // 2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="play real NN-vs-NN games (resumable, parallel)")
    c.add_argument("--registry-root", default=None, help="default: <POOL_DIR>/neuroplayers")
    c.add_argument("--maps", default=None, help="default: MAP_REPOSITORY_DIR")
    c.add_argument("--group", choices=("1v1",), default="1v1",
                   help="only 1v1 has a defined 40-60%% corridor; 4-player needs its own definition")
    c.add_argument("--agents", type=int, default=None, help="use only the first N profiles (by rating)")
    c.add_argument("--games-per-pair", type=int, default=40, help="even; each map is played from both sides")
    c.add_argument("--workers", type=int, default=_default_workers())
    c.add_argument("--device", default="cpu")
    c.add_argument("--max-games", type=int, default=None, help="play at most N new games, e.g. to measure speed")
    c.add_argument("--out", default="research_runs/run1")

    r = sub.add_parser("report", help="rank, run the DDA experiment, draw charts")
    r.add_argument("--out", default="research_runs/run1")
    r.add_argument("--runs", type=int, default=300, help="independent repetitions of the scenario")
    r.add_argument("--matches", type=int, default=1000)
    r.add_argument("--spike-at", type=int, default=500)
    r.add_argument("--window", type=int, default=10, help="rolling window for W_p")
    r.add_argument("--k-shift", type=float, default=None, help="default scales the paper's 10/101 to the ladder size")
    r.add_argument("--skill-before", type=float, default=0.35, help="player strength percentile before the spike")
    r.add_argument("--skill-after", type=float, default=0.85, help="player strength percentile after the spike")
    r.add_argument("--seed", type=int, default=1234)

    d = sub.add_parser("demo", help="end-to-end check with SYNTHETIC scripted stand-ins")
    d.add_argument("--agents", type=int, default=5)
    d.add_argument("--games-per-pair", type=int, default=6)
    d.add_argument("--workers", type=int, default=1)
    d.add_argument("--out", default="research_runs/demo")
    d.add_argument("--matches", type=int, default=1000)
    d.add_argument("--runs", type=int, default=100)

    y = sub.add_parser("synthetic", help="test the DDA simulation on SYNTHETIC outcomes with a known strength ladder")
    y.add_argument("--agents", type=int, default=30)
    y.add_argument("--games-per-pair", type=int, default=40)
    y.add_argument("--elo-spread", type=float, default=900.0, help="Elo difference between weakest and strongest")
    y.add_argument("--out", default="research_runs/synthetic")
    y.add_argument("--matches", type=int, default=1000)
    y.add_argument("--runs", type=int, default=300)
    y.add_argument("--window", type=int, default=10)
    y.add_argument("--k-shift", type=float, default=None)

    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parent

    if args.cmd == "collect":
        from game_config import MAP_REPOSITORY_DIR, NEUROPLAYER_DIR
        registry_root = args.registry_root or NEUROPLAYER_DIR
        maps_root = args.maps or MAP_REPOSITORY_DIR
        agents = load_registry_agents(registry_root, args.group, args.agents, project_root)
        if len(agents) < 3:
            raise SystemExit("Need at least 3 neuroplayers with checkpoints")
        collect(agents, maps_root, Path(args.out), args.games_per_pair, args.workers, args.device,
                max_games=args.max_games)
    elif args.cmd == "report":
        summary = run_report(Path(args.out), args.runs, args.matches, args.spike_at, args.window, args.k_shift,
                             args.skill_before, args.skill_after, args.seed, synthetic=False)
        _print_summary(summary, Path(args.out))
    elif args.cmd == "synthetic":
        out = Path(args.out)
        write_synthetic_games(out, args.agents, args.games_per_pair, args.elo_spread, seed=7)
        summary = run_report(out, args.runs, args.matches, args.matches // 2, args.window, args.k_shift,
                             0.35, 0.85, 1234, synthetic=True)
        _print_summary(summary, out)
    else:  # demo
        import tempfile
        from map_repository import MapRepository
        from microrts_env import MicroRTSEnv
        out = Path(args.out)
        maps_root = tempfile.mkdtemp(prefix="demo_maps_")
        repo = MapRepository(maps_root)
        repo.generate_from_environment(
            lambda grid_size, num_players: MicroRTSEnv(mode="selfplay", record_telemetry=False, lang="en",
                                                       num_players=num_players, grid_size=grid_size),
            count=max(4, args.games_per_pair), split="evaluation", num_players=2, board_sizes=(14,))
        collect(demo_agents(args.agents), maps_root, out, args.games_per_pair, args.workers)
        summary = run_report(out, args.runs, args.matches, args.matches // 2, 10, None, 0.35, 0.85, 1234,
                             synthetic=True)
        _print_summary(summary, out)


def _print_summary(summary: dict, out: Path):
    s = summary["settings"]
    print(f"\nLadder size {s['ladder_size']}, games used {s['games_used']}, runs {s['runs']}, "
          f"window {s['window']}, K_shift {s['K_shift']:.2f}")
    for label, e in summary["modes"].items():
        print(f"  {label:13s} BRR {e['BRR']['mean'] * 100:5.1f}% "
              f"[{e['BRR']['ci95_low'] * 100:.1f}-{e['BRR']['ci95_high'] * 100:.1f}]   MAE {e['MAE']['mean']:.3f}")
    c = summary["coverage"]
    print(f"  Players with a 40-60% opponent in the pool: {c['players_with_balanced_opponent']}/{c['players_total']}")
    print(f"Charts and tables written to {out}")


if __name__ == "__main__":
    main()
