"""Tests for the promotion rule, DDA experiment maths and benchmark plumbing."""
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

import research_benchmark as rb
from map_repository import MapRepository
from neuroplayer_trainer import decide_promotion


class PromotionRuleTests(unittest.TestCase):
    def test_candidate_must_win_more_than_incumbent(self):
        self.assertTrue(decide_promotion(13, 11))
        self.assertTrue(decide_promotion(1, 0))
        self.assertFalse(decide_promotion(12, 12))   # tie keeps the champion
        self.assertFalse(decide_promotion(0, 0))     # nobody won (e.g. externals won everything)
        self.assertFalse(decide_promotion(10, 14))   # losing is never promoted
        self.assertFalse(decide_promotion(9, 15))    # the old 0.40 threshold would have passed this

    def test_four_player_external_wins_do_not_help_candidate(self):
        # candidate 0, incumbent 0, externals 24: used to score 0.5 and pass
        self.assertFalse(decide_promotion(0, 0))


class DdaMathTests(unittest.TestCase):
    def test_paper_example_delta_index(self):
        # dI = round((0.80 - 0.50) * 10) = 3
        self.assertEqual(rb._round_half_away((0.80 - rb.TARGET) * 10.0), 3)
        self.assertEqual(rb._round_half_away((0.20 - rb.TARGET) * 10.0), -3)
        self.assertEqual(rb._round_half_away(0.5), 1)
        self.assertEqual(rb._round_half_away(-0.5), -1)

    def _synthetic_outcomes(self, k=20, spread=800.0, games=40, seed=3):
        rng = random.Random(seed)
        ids = [f"a{i:02d}" for i in range(k)]
        elo = {a: spread * i / (k - 1) for i, a in enumerate(ids)}
        out = {}
        for p in ids:
            for o in ids:
                if p >= o:
                    continue
                pr = 1 / (1 + 10 ** ((elo[o] - elo[p]) / 400))
                res = [1 if rng.random() < pr else 0 for _ in range(games)]
                out[(p, o)] = res
                out[(o, p)] = [1 - x for x in res]
        return ids, out

    def test_bradley_terry_recovers_strength_order(self):
        ids, out = self._synthetic_outcomes()
        s = rb.bradley_terry(ids, out)
        ranked = sorted(ids, key=lambda i: s[i])
        # allow tiny local swaps from sampling noise, but the ends must be right
        self.assertEqual(ranked[0], ids[0])
        self.assertEqual(ranked[-1], ids[-1])
        corr = np.corrcoef([ids.index(i) for i in ranked], range(len(ids)))[0, 1]
        self.assertGreater(corr, 0.98)

    def test_dda_keeps_balance_better_than_static_and_recovers_after_spike(self):
        ids, out = self._synthetic_outcomes()
        ladder = ids
        rng = random.Random(11)
        k_shift = 10 * (len(ladder) - 1) / 100
        res = {}
        for mode, idx in (("static", 2), ("static", len(ladder) - 1), ("dda", 10)):
            runs = [rb.run_metrics(rb.simulate_run(rng, ladder, out, mode, 1000, 500, ladder[7], ladder[17],
                                                   10, k_shift, 10, idx)[0], 500, 10) for _ in range(40)]
            res[(mode, idx)] = (np.mean([r["BRR"] for r in runs]), np.mean([r["MAE"] for r in runs]))
        dda = res[("dda", 10)]
        for key, value in res.items():
            if key[0] == "static":
                self.assertGreater(dda[0], value[0] + 0.15)   # BRR clearly higher
                self.assertLess(dda[1], value[1])             # MAE lower

    def test_coverage_finds_balanced_opponent_for_every_player(self):
        ids, out = self._synthetic_outcomes()
        cov = rb.coverage_analysis(ids, out)
        self.assertGreaterEqual(sum(r["covered"] for r in cov) / len(cov), 0.9)


class PlumbingTests(unittest.TestCase):
    def test_job_plan_is_balanced_and_complete(self):
        agents = [{"id": f"x{i}"} for i in range(4)]
        jobs = rb.plan_jobs(agents, ["m1", "m2", "m3"], games_per_pair=6)
        self.assertEqual(len(jobs), 6 * 6)  # 6 pairs x 6 games
        self.assertEqual(len({rb.job_key(j) for j in jobs}), len(jobs))
        for pair in {(j["a"]["id"], j["b"]["id"]) for j in jobs}:
            sides = [j["a_faction"] for j in jobs if (j["a"]["id"], j["b"]["id"]) == pair]
            self.assertEqual(sides.count(1), sides.count(2))
        with self.assertRaises(ValueError):
            rb.plan_jobs(agents, ["m1"], games_per_pair=5)

    def test_windows_absolute_checkpoint_path_is_resolved_after_folder_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "selfplay_pool" / "neuroplayers" / "checkpoints" / "a.pt"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"x")
            found = rb.resolve_checkpoint_path(r"D:\old\AI_Strategy\selfplay_pool\neuroplayers\checkpoints\a.pt", root)
            self.assertEqual(found, target)
            self.assertIsNone(rb.resolve_checkpoint_path(r"D:\nowhere\missing.pt", root))

    def test_synthetic_report_writes_charts_and_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rb.write_synthetic_games(out, agents=12, games_per_pair=20, elo_spread=700, seed=1)
            summary = rb.run_report(out, runs=10, matches=300, spike_at=150, window=10, k_shift=None,
                                    skill_before=0.35, skill_after=0.85, seed=1, synthetic=True)
            for name in ("dda_experiment.png", "pool_coverage.png", "summary.json", "summary_modes.csv"):
                self.assertTrue((out / name).is_file(), name)
            self.assertTrue(summary["synthetic_demo"])
            self.assertGreater(summary["modes"]["Proposed DDA"]["BRR"]["mean"],
                               summary["modes"]["Static Hard"]["BRR"]["mean"])

    def test_report_refuses_incomplete_pairings(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rb.write_synthetic_games(out, agents=5, games_per_pair=4, elo_spread=300, seed=1)
            lines = (out / "games.jsonl").read_text().splitlines()
            (out / "games.jsonl").write_text("\n".join(l for l in lines if '"syn_00", "b": "syn_01"' not in l and
                                                          '"a": "syn_00", "b": "syn_01"' not in l) + "\n")
            with self.assertRaises(SystemExit):
                rb.run_report(out, 5, 100, 50, 10, None, 0.35, 0.85, 1, synthetic=True)


class MapCacheTests(unittest.TestCase):
    def test_cached_manifest_sees_new_maps_and_other_instances_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader, writer = MapRepository(tmp), MapRepository(tmp)
            self.assertEqual(reader.list_maps(), [])
            terrain = np.random.default_rng(5).integers(0, 4, size=(14, 14)).astype(np.int8)
            writer.add_map(terrain, "train", 2, map_id="t1")
            self.assertEqual([m["map_id"] for m in reader.list_maps()], ["t1"])
            rec, arr = reader.load_map("t1")
            self.assertTrue(np.array_equal(arr, terrain))
            with self.assertRaises(KeyError):
                reader.load_map("nope")


class WorkerCountTests(unittest.TestCase):
    def test_small_jobs_stay_sequential_and_env_override_works(self):
        import os
        from neuroplayer_evaluator import resolve_worker_count
        old = os.environ.pop("NP_EVAL_WORKERS", None)
        try:
            self.assertEqual(resolve_worker_count(4), 1)
            os.environ["NP_EVAL_WORKERS"] = "3"
            self.assertEqual(resolve_worker_count(24), 3)
            os.environ["NP_EVAL_WORKERS"] = "1"
            self.assertEqual(resolve_worker_count(24), 1)
        finally:
            os.environ.pop("NP_EVAL_WORKERS", None)
            if old is not None:
                os.environ["NP_EVAL_WORKERS"] = old


if __name__ == "__main__":
    unittest.main()
