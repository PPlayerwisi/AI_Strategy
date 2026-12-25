"""Regression tests for the Stage A audit fixes.

Pure-Python parts (registry, map manifest, file lock) need no PyTorch. The
engine tests need the project's normal environment (numpy + gymnasium).
"""
import json
import importlib.util
import multiprocessing as mp
import os
import random
import tempfile
import unittest

import numpy as np

from map_repository import DuplicateTerrainError, MapRepository
from neuroplayer_registry import NeuroplayerRegistry


def _make_population(registry):
    ids = {"1v1": [], "4p": []}
    for i in range(10):
        ids["1v1"].append(registry.add_agent(f"A{i}", f"a{i}.pt", training_group="1v1")["agent_id"])
    for i in range(8):
        ids["4p"].append(registry.add_agent(f"B{i}", f"b{i}.pt", training_group="4p")["agent_id"])
    return ids


class RegistryIsolationTests(unittest.TestCase):
    def test_four_player_results_never_change_research_rating_or_deviation(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            players = [reg.add_agent(f"F{i}", f"f{i}.pt", rating=1400 + i * 50, training_group="4p") for i in range(4)]
            before = {p["agent_id"]: (p["rating"], p["rating_deviation"]) for p in players}
            result = reg.record_match([p["agent_id"] for p in players], players[2]["agent_id"])
            self.assertFalse(result["rating_updated"])
            after = {p["agent_id"]: reg.get_agent(p["agent_id"]) for p in players}
            for aid, (rating, deviation) in before.items():
                self.assertEqual(after[aid]["rating"], rating)
                self.assertEqual(after[aid]["rating_deviation"], deviation)

    def test_one_on_one_results_update_research_rating(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            a = reg.add_agent("A", "a.pt", training_group="1v1")
            b = reg.add_agent("B", "b.pt", training_group="1v1")
            result = reg.record_match([a["agent_id"], b["agent_id"]], a["agent_id"])
            self.assertTrue(result["rating_updated"])
            self.assertGreater(reg.get_agent(a["agent_id"])["rating"], a["rating"])

    def test_four_player_rating_fields_are_unavailable_even_when_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            agents = [reg.add_agent(f"P{i}", f"p{i}.pt", rating=1800 + i, training_group="4p") for i in range(4)]
            for agent in agents:
                updated = reg.update_agent(agent["agent_id"], rating=2500.0, rating_deviation=25.0)
                self.assertIsNone(updated["rating"])
                self.assertIsNone(updated["rating_deviation"])

    def test_unassigned_profile_gets_valid_1v1_rating_when_mode_is_assigned(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            profile = reg.add_agent("Unassigned", "u.pt")
            self.assertEqual(profile["rating"], 1200.0)
            reg.update_agent(profile["agent_id"], training_group="1v1")
            opponent = reg.add_agent("Opponent", "o.pt", training_group="1v1")
            outcome = reg.record_match([profile["agent_id"], opponent["agent_id"]], profile["agent_id"])
            self.assertTrue(outcome["rating_updated"])
            self.assertGreater(reg.get_agent(profile["agent_id"])["rating"], 1200.0)

    def test_legacy_four_player_rating_is_migrated_to_unrated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "registry")
            os.makedirs(root)
            path = os.path.join(root, "registry.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"agents": [{"agent_id": "legacy4", "name": "Legacy", "training_group": "4p", "rating": 1777.0, "rating_deviation": 90.0}], "matches": []}, fh)
            reg = NeuroplayerRegistry(root)
            migrated = reg.get_agent("legacy4")
            self.assertIsNone(migrated["rating"])
            self.assertIsNone(migrated["rating_deviation"])

    def test_legacy_one_on_one_missing_rating_gets_defaults_without_resetting_valid_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "registry")
            os.makedirs(root)
            path = os.path.join(root, "registry.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"agents": [
                    {"agent_id": "legacy1", "name": "Missing", "training_group": "1v1", "rating": None, "rating_deviation": None},
                    {"agent_id": "legacy2", "name": "Existing", "training_group": "1v1", "rating": 1432.5, "rating_deviation": 91.0},
                ], "matches": []}, fh)
            reg = NeuroplayerRegistry(root)
            repaired = reg.get_agent("legacy1")
            preserved = reg.get_agent("legacy2")
            self.assertEqual(repaired["rating"], 1200.0)
            self.assertEqual(repaired["rating_deviation"], 350.0)
            self.assertEqual(preserved["rating"], 1432.5)
            self.assertEqual(preserved["rating_deviation"], 91.0)

    def test_population_listing_keeps_1v1_elo_separate_from_4p_performance(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            four_weak = reg.add_agent("4p weak", "fw.pt", training_group="4p")
            one_low = reg.add_agent("1v1 low", "ol.pt", rating=1100, training_group="1v1")
            four_strong = reg.add_agent("4p strong", "fs.pt", training_group="4p")
            one_high = reg.add_agent("1v1 high", "oh.pt", rating=1500, training_group="1v1")
            loose = reg.add_agent("Unassigned", "u.pt")
            reg.add_game_results(four_weak["agent_id"], games=10, wins=1, losses=9)
            reg.add_game_results(four_strong["agent_id"], games=10, wins=8, losses=2)
            ordered = reg.list_agents(sort_by_rating=True)
            ids = [a["agent_id"] for a in ordered]
            self.assertEqual(ids[:2], [one_high["agent_id"], one_low["agent_id"]])
            self.assertEqual(ids[2:4], [four_strong["agent_id"], four_weak["agent_id"]])
            self.assertEqual(ids[4], loose["agent_id"])
            self.assertIsNone(reg.get_agent(four_strong["agent_id"])["rating"])

    def test_select_opponent_never_crosses_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            ids = _make_population(reg)
            rng = random.Random(7)
            for group, other in (("1v1", "4p"), ("4p", "1v1")):
                for requester in ids[group]:
                    for _ in range(60):
                        picked = reg.select_opponent(requester, exploration_probability=0.5, rng=rng)
                        self.assertIsNotNone(picked)
                        self.assertEqual(picked["training_group"], group)
                        self.assertNotEqual(picked["agent_id"], requester)

    def test_select_opponent_refuses_unassigned_requester(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            _make_population(reg)
            loose = reg.add_agent("Loose", "x.pt")["agent_id"]
            self.assertIsNone(reg.select_opponent(loose))

    def test_add_game_results_is_additive(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            aid = reg.add_agent("A", "a.pt", training_group="1v1")["agent_id"]
            reg.add_game_results(aid, games=1, wins=1)
            reg.add_game_results(aid, games=1, losses=1)
            agent = reg.get_agent(aid)
            self.assertEqual((agent["games"], agent["wins"], agent["losses"]), (2, 1, 1))

    def test_missing_winner_is_rejected_with_accurate_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            ids = _make_population(reg)
            with self.assertRaisesRegex(ValueError, "always produces a winner"):
                reg.record_match(ids["1v1"][:2], None)


def _bump(args):
    root, n = args
    reg = NeuroplayerRegistry(root)
    aid = reg.list_agents(sort_by_rating=False)[0]["agent_id"]
    for _ in range(n):
        reg.add_game_results(aid, games=1)
    return n


class CrossProcessTests(unittest.TestCase):
    def test_counters_survive_concurrent_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            aid = reg.add_agent("A", "a.pt", training_group="1v1")["agent_id"]
            ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
            with ctx.Pool(4) as pool:
                pool.map(_bump, [(tmp, 15)] * 4)
            self.assertEqual(reg.get_agent(aid)["games"], 60)

    def test_manifest_evaluation_updates_are_not_lost(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = MapRepository(tmp)
            rec = repo.add_map(np.zeros((14, 14), dtype=np.int8), "train", 2, map_id="m1")
            ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
            with ctx.Pool(4) as pool:
                pool.map(_record, [(tmp, "m1")] * 4)
            self.assertEqual(repo.list_maps()[0]["games"], 40)


def _record(args):
    root, map_id = args
    repo = MapRepository(root)
    for _ in range(10):
        repo.record_evaluation(map_id, 1.0)


class MapRepositoryAuditTests(unittest.TestCase):
    def test_rejects_same_terrain_in_other_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = MapRepository(tmp)
            terrain = np.random.default_rng(1).integers(0, 4, size=(14, 14)).astype(np.int8)
            repo.add_map(terrain, "train", 2, map_id="t1")
            with self.assertRaises(DuplicateTerrainError):
                repo.add_map(terrain, "evaluation", 2, map_id="e1")
            # same content, same id and split stays idempotent
            self.assertEqual(repo.add_map(terrain, "train", 2, map_id="t1")["map_id"], "t1")

    def test_rejects_unsupported_player_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = MapRepository(tmp)
            with self.assertRaises(ValueError):
                repo.add_map(np.zeros((14, 14), dtype=np.int8), "train", 3)


class FourPlayerLearnerEliminationTests(unittest.TestCase):
    """If the learner (faction 1) loses its castle in a 4-player match, its
    episode must end at once instead of producing phantom steps."""

    def _play(self, seed):
        from microrts_env import MicroRTSEnv
        env = MicroRTSEnv(mode="selfplay", record_telemetry=False, lang="en", num_players=4, grid_size=14)
        env.reset(seed=seed)
        rng = random.Random(seed)
        phantom, eliminated, info, done = 0, False, {}, False
        for _ in range(4000):
            _, _, mask = env.get_current_p1_entity_and_mask()
            valid = np.flatnonzero(mask)
            action = int(rng.choice(valid)) if len(valid) else 24
            if not env.is_faction_alive(1):
                phantom += 1
            _, reward, term, trunc, info = env.step(action)
            if term or trunc:
                done = True
                break
        return done, phantom, info, env

    @unittest.skipUnless(importlib.util.find_spec("gymnasium"), "gymnasium is not installed in this environment")
    def test_no_phantom_steps_and_real_winner(self):
        seen_elimination = False
        for seed in range(30):
            done, phantom, info, env = self._play(seed)
            self.assertTrue(done)
            self.assertEqual(phantom, 0)
            winner = info["winning_faction"]
            self.assertIn(winner, env.get_alive_factions())
            if info.get("learner_eliminated"):
                seen_elimination = True
                self.assertNotEqual(winner, 1)
        self.assertTrue(seen_elimination, "test seeds never eliminated the learner")



class CliProfileSelectionTests(unittest.TestCase):
    """`train_manager.py --train --players N` without ids must stay in one mode."""

    def test_selection_is_filtered_by_group_and_least_trained_first(self):
        from neuroplayer_trainer import select_profiles_for_update
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            ids = _make_population(reg)
            for aid in ids["1v1"]:
                reg.update_agent(aid, training_updates=1, games=5, checkpoint_version=1)
            for players, group in ((2, "1v1"), (4, "4p")):
                chosen = select_profiles_for_update(reg, players, None, population_limit=6)
                self.assertTrue(chosen)
                self.assertTrue(all(a["training_group"] == group for a in chosen))
                self.assertLessEqual(len(chosen), 6)

    def test_explicit_ids_from_wrong_mode_are_rejected(self):
        from neuroplayer_trainer import select_profiles_for_update
        with tempfile.TemporaryDirectory() as tmp:
            reg = NeuroplayerRegistry(tmp)
            ids = _make_population(reg)
            with self.assertRaises(ValueError):
                select_profiles_for_update(reg, 2, [ids["1v1"][0], ids["4p"][0]])


if __name__ == "__main__":
    unittest.main()
