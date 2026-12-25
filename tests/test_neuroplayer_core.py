import os
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import torch
from atomic_io import atomic_write_json
from map_repository import MapRepository
from neuroplayer_model import (
    CustomPPO,
    PPOConfig,
    PPORolloutBuffer,
    RolloutItem,
    VariableMapActorCritic,
)
from neuroplayer_registry import NeuroplayerRegistry, choose_dda_opponent
from neuroplayer_evaluator import NeuroplayerEvaluator
from types import SimpleNamespace
from neuroplayer_trainer import (
    NeuroplayerTrainingManager,
    validate_profile_training_mode,
    _population_strength_key,
)


class NeuroplayerCoreTests(unittest.TestCase):
    def test_spatial_policy_accepts_multiple_board_sizes(self):
        policy = VariableMapActorCritic()
        maps = [np.zeros((32, size, size), dtype=np.float32) for size in (14, 18, 26)]
        batch, valid = policy.collate_maps(maps, torch.device("cpu"))
        globals_ = torch.zeros((3, 41), dtype=torch.float32)
        logits, values = policy(batch, globals_, valid)
        self.assertEqual(tuple(logits.shape), (3, 30))
        self.assertEqual(tuple(values.shape), (3,))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(values).all())

    def test_action_mask_is_respected(self):
        policy = VariableMapActorCritic()
        mask = np.zeros(30, dtype=bool)
        mask[[4, 24, 27]] = True
        obs_map = np.zeros((32, 18, 18), dtype=np.float32)
        global_obs = np.zeros(41, dtype=np.float32)
        for _ in range(20):
            action, _, _, _ = policy.act(obs_map, global_obs, mask)
            self.assertTrue(mask[action])

    def test_custom_ppo_update_and_checkpoint_roundtrip(self):
        policy = VariableMapActorCritic(width=24)
        trainer = CustomPPO(
            policy,
            PPOConfig(minibatch_size=4, update_epochs=2, rollout_steps=8),
            device="cpu",
        )
        buffer = PPORolloutBuffer()
        mask = np.zeros(30, dtype=bool)
        mask[[0, 24, 26]] = True
        for idx in range(8):
            obs_map = np.zeros((32, 14 + (idx % 3) * 2, 14 + (idx % 3) * 2), dtype=np.float32)
            global_obs = np.zeros(41, dtype=np.float32)
            action, log_prob, value, _ = policy.act(obs_map, global_obs, mask)
            buffer.add(RolloutItem(obs_map, global_obs, mask.copy(), action, log_prob, value, 0.1, idx == 7))
        buffer.finish(0.0, 0.99, 0.95)
        metrics = trainer.update(buffer)
        self.assertIn("policy_loss", metrics)
        self.assertEqual(trainer.update_count, 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "checkpoint.pt")
            trainer.save_checkpoint(path, profile_id="np_test")
            restored, payload = CustomPPO.load_checkpoint(path)
            self.assertEqual(payload["profile_id"], "np_test")
            self.assertEqual(restored.update_count, 1)
            self.assertEqual(restored.policy.width, 24)

    def test_bootstrap_creates_five_distinct_persistent_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(os.path.join(tmp, "registry"))
            maps = MapRepository(os.path.join(tmp, "maps"))
            manager = NeuroplayerTrainingManager(registry=registry, maps=maps, device="cpu")
            agents = manager.bootstrap_population(5, use_telemetry=False)
            self.assertEqual(len(agents), 5)
            self.assertEqual(len({a["agent_id"] for a in agents}), 5)
            self.assertEqual(
                [a["style_tags"][-1] for a in agents],
                ["balanced", "economic", "aggressive", "defensive", "experimental"],
            )
            for agent in agents:
                self.assertTrue(os.path.isfile(agent["checkpoint"]))
                self.assertEqual(agent["checkpoint_version"], 0)

    def test_map_repository_saves_and_checks_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = MapRepository(tmp)
            terrain = np.ones((18, 18), dtype=np.int8)
            terrain[4:8, 5:9] = 0
            rec = repo.add_map(terrain, split="train", num_players=2, source_seed=123, map_id="known-map")
            loaded_rec, loaded = repo.load_map("known-map")
            self.assertEqual(rec["sha256"], loaded_rec["sha256"])
            self.assertTrue(np.array_equal(terrain, loaded))
            sampled_rec, sampled = repo.sample("train", num_players=2)
            self.assertEqual(sampled_rec["map_id"], "known-map")
            self.assertTrue(np.array_equal(terrain, sampled))

    def test_registry_ratings_are_match_based_and_sort_by_rating(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(tmp)
            a = registry.add_agent("A", "a.pt", rating=1200.0, training_group="1v1")
            b = registry.add_agent("B", "b.pt", rating=1200.0, training_group="1v1")
            out = registry.record_match([a["agent_id"], b["agent_id"]], a["agent_id"], map_id="m1", game_length=30)
            self.assertTrue(out["updated"])
            agents = registry.list_agents()
            by_id = {x["agent_id"]: x for x in agents}
            self.assertGreater(by_id[a["agent_id"]]["rating"], by_id[b["agent_id"]]["rating"])
            self.assertEqual(by_id[a["agent_id"]]["wins"], 1)
            self.assertEqual(by_id[b["agent_id"]]["losses"], 1)

    def test_mixed_size_batch_matches_single_map_inference(self):
        policy = VariableMapActorCritic().eval()
        rng = np.random.default_rng(17)
        small = rng.normal(size=(32, 14, 14)).astype(np.float32)
        large = rng.normal(size=(32, 26, 26)).astype(np.float32)
        with torch.no_grad():
            mixed_maps, mixed_valid = policy.collate_maps([small, large], torch.device("cpu"))
            mixed_logits, mixed_values = policy(mixed_maps, torch.zeros((2, 41)), mixed_valid)
            single_maps, single_valid = policy.collate_maps([small], torch.device("cpu"))
            single_logits, single_values = policy(single_maps, torch.zeros((1, 41)), single_valid)
        self.assertTrue(torch.allclose(mixed_logits[0], single_logits[0], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(mixed_values[0], single_values[0], atol=1e-5, rtol=1e-5))

    def test_pbt_refresh_preserves_target_identity_and_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(os.path.join(tmp, "registry"))
            maps = MapRepository(os.path.join(tmp, "maps"))
            trainer_manager = NeuroplayerTrainingManager(registry=registry, maps=maps, device="cpu")
            policy_a = VariableMapActorCritic()
            policy_b = VariableMapActorCritic()
            trainer_a = CustomPPO(policy_a, PPOConfig(), device="cpu")
            trainer_b = CustomPPO(policy_b, PPOConfig(), device="cpu")
            path_a = os.path.join(tmp, "a.pt")
            path_b = os.path.join(tmp, "b.pt")
            trainer_a.save_checkpoint(path_a, "a", extra={"training_group": "1v1", "training_players": 2})
            trainer_b.save_checkpoint(path_b, "b", extra={"training_group": "1v1", "training_players": 2})
            a = registry.add_agent("A", path_a, rating=1000, training_group="1v1", training_players=2)
            b = registry.add_agent("B", path_b, rating=1600, training_group="1v1", training_players=2)
            before_games = registry.get_agent(a["agent_id"])["games"]
            with patch.object(trainer_manager, "_regression_gate", return_value={"status": "passed", "promote": True, "candidate_win_rate": 0.5}):
                result = trainer_manager.pbt_refresh(a["agent_id"], b["agent_id"])
            refreshed = registry.get_agent(a["agent_id"])
            self.assertEqual(refreshed["agent_id"], a["agent_id"])
            self.assertEqual(refreshed["parent_id"], b["agent_id"])
            self.assertEqual(refreshed["games"], before_games)
            self.assertTrue(os.path.isfile(refreshed["checkpoint"]))
            self.assertEqual(result["event"]["type"], "pbt_refresh")

    def test_four_player_population_strength_ignores_1v1_elo(self):
        weak_4p = {"agent_id": "weak", "rating": 9999, "games": 100, "wins": 1, "training_updates": 10}
        strong_4p = {"agent_id": "strong", "rating": 1, "games": 10, "wins": 9, "training_updates": 2}
        self.assertGreater(_population_strength_key(strong_4p, 4), _population_strength_key(weak_4p, 4))
        # The 1v1 key still uses Elo, proving the two scales remain separate.
        high_elo_1v1 = {"agent_id": "high", "rating": 2000, "games": 2}
        low_elo_1v1 = {"agent_id": "low", "rating": 1000, "games": 20}
        self.assertGreater(_population_strength_key(high_elo_1v1, 2), _population_strength_key(low_elo_1v1, 2))

    def test_four_player_match_counts_one_win_not_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(tmp)
            agents = [registry.add_agent(f"P{i}", f"p{i}.pt", training_group="4p") for i in range(4)]
            ids = [agent["agent_id"] for agent in agents]
            before = {a["agent_id"]: (a["rating"], a["rating_deviation"]) for a in agents}
            out = registry.record_match(ids, ids[0], map_id="map-4p", game_length=55)
            self.assertFalse(out["rating_updated"])
            self.assertEqual(out["ratings"], {})
            refreshed = {a["agent_id"]: a for a in registry.list_agents()}
            for agent_id in ids:
                self.assertEqual(
                    (refreshed[agent_id]["rating"], refreshed[agent_id]["rating_deviation"]),
                    before[agent_id],
                )
            self.assertEqual(refreshed[ids[0]]["wins"], 1)
            self.assertEqual(refreshed[ids[0]]["games"], 1)
            for loser_id in ids[1:]:
                self.assertEqual(refreshed[loser_id]["losses"], 1)
                self.assertEqual(refreshed[loser_id]["games"], 1)

    def test_registry_rejects_cross_mode_rated_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(tmp)
            two_player_agent = registry.add_agent("TwoPlayer", "two.pt", training_group="1v1")
            four_player_agent = registry.add_agent("FourPlayer", "four.pt", training_group="4p")
            with self.assertRaisesRegex(ValueError, "Cross-mode match rejected"):
                registry.record_match(
                    [two_player_agent["agent_id"], four_player_agent["agent_id"]],
                    two_player_agent["agent_id"],
                )

    def test_match_action_counts_update_strategy_diversity_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(tmp)
            a = registry.add_agent("A", "a.pt", rating=1200.0, training_group="1v1")
            b = registry.add_agent("B", "b.pt", rating=1200.0, training_group="1v1")
            counts_a = [0] * 30
            counts_b = [0] * 30
            counts_a[0], counts_a[12], counts_a[25] = 10, 5, 5
            counts_b[1], counts_b[24] = 19, 1
            registry.record_match(
                [a["agent_id"], b["agent_id"]], a["agent_id"],
                action_counts={a["agent_id"]: counts_a, b["agent_id"]: counts_b},
            )
            refreshed = {x["agent_id"]: x for x in registry.list_agents()}
            metrics = refreshed[a["agent_id"]]["strategy_metrics"]
            self.assertEqual(metrics["unique_actions_observed"], 3)
            self.assertGreater(metrics["normalized_action_entropy"], 0.0)

    def test_confidence_aware_dda_selects_near_50_percent_opponent(self):
        candidates = [
            {"agent_id": "weak", "rating": 1000, "rating_deviation": 100},
            {"agent_id": "fair", "rating": 1500, "rating_deviation": 100},
            {"agent_id": "strong", "rating": 2000, "rating_deviation": 100},
        ]
        chosen = choose_dda_opponent(candidates, human_rating=1500, human_rd=60)
        self.assertEqual(chosen["agent_id"], "fair")


    def test_map_sampling_can_gently_focus_population_hard_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = MapRepository(tmp)
            easy = repo.add_map(np.ones((14, 14), dtype=np.int8), "train", 2, map_id="easy")
            hard_terrain = np.zeros((14, 14), dtype=np.int8)
            hard_terrain[0, 0] = 1
            repo.add_map(hard_terrain, "train", 2, map_id="hard")
            repo.record_evaluation("easy", 1.0, games=20)
            repo.record_evaluation("hard", 0.0, games=20)
            rng = __import__("random").Random(91)
            observed = [repo.sample("train", 2, rng=rng, difficulty_focus=1.0)[0]["map_id"] for _ in range(300)]
            self.assertGreater(observed.count("hard"), observed.count("easy"))

    def test_map_repository_rejects_mutating_an_existing_map_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = MapRepository(tmp)
            repo.add_map(np.ones((14, 14), dtype=np.int8), "train", 2, map_id="immutable")
            with self.assertRaises(ValueError):
                repo.add_map(np.zeros((14, 14), dtype=np.int8), "train", 2, map_id="immutable")

    def test_existing_checkpoint_is_not_promoted_without_evaluation_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(os.path.join(tmp, "registry"))
            maps = MapRepository(os.path.join(tmp, "maps"))
            manager = NeuroplayerTrainingManager(registry=registry, maps=maps, device="cpu")
            checkpoint = os.path.join(tmp, "incumbent.pt")
            CustomPPO(VariableMapActorCritic(), PPOConfig(), device="cpu").save_checkpoint(checkpoint, "incumbent")
            profile = registry.add_agent("Incumbent", checkpoint, rating=1200, training_group="1v1", training_players=2)
            result = manager._regression_gate(profile["agent_id"], checkpoint, checkpoint, num_players=2)
            self.assertEqual(result["status"], "blocked")
            self.assertFalse(result["promote"])

    def test_map_difficulty_increases_when_reference_agent_loses(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = MapRepository(tmp)
            terrain = np.ones((14, 14), dtype=np.int8)
            rec = repo.add_map(terrain, split="evaluation", num_players=2, map_id="hard-map")
            repo.record_evaluation("hard-map", 0.0, games=10)
            updated, _ = repo.load_map("hard-map")
            self.assertGreater(updated["difficulty_rating"], rec["difficulty_rating"])


    def test_map_repository_reads_windows_manifest_paths_cross_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = MapRepository(tmp)
            terrain = np.ones((14, 14), dtype=np.int8)
            rec = repo.add_map(terrain, split="train", num_players=2, map_id="windows-path-map")
            manifest = repo._load_manifest()
            manifest["maps"][0]["filename"] = "train\\windows-path-map.npz"
            repo._save_manifest(manifest)
            self.assertEqual(len(repo.list_maps(split="train", num_players=2)), 1)
            _, loaded = repo.load_map("windows-path-map")
            self.assertTrue(np.array_equal(terrain, loaded))

    def test_training_opponents_are_restricted_to_same_assigned_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(os.path.join(tmp, "registry"))
            maps = MapRepository(os.path.join(tmp, "maps"))
            manager = NeuroplayerTrainingManager(registry=registry, maps=maps, device="cpu")
            paths = []
            for name in ("Learner", "DuelOpponent", "FourPlayerOpponent"):
                path = os.path.join(tmp, f"{name}.pt")
                with open(path, "wb") as fh:
                    fh.write(b"checkpoint-placeholder")
                paths.append(path)
            learner = registry.add_agent("Learner", paths[0], rating=1200)
            duel = registry.add_agent("DuelOpponent", paths[1], rating=1200)
            four = registry.add_agent("FourPlayerOpponent", paths[2], rating=1800)
            registry.update_agent(learner["agent_id"], training_group="1v1")
            registry.update_agent(duel["agent_id"], training_group="1v1")
            registry.update_agent(four["agent_id"], training_group="4p")
            with patch("neuroplayer_trainer.NeuroplayerAgent.from_checkpoint", return_value=object()):
                _, opponents = manager._load_opponents(learner["agent_id"], 2)
            self.assertEqual([x["agent_id"] for x in opponents], [duel["agent_id"]])

    def test_registry_mode_is_locked_after_training_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(tmp)
            agent = registry.add_agent("ModeLocked", "m.pt", training_group="1v1", training_players=2)
            registry.update_agent(agent["agent_id"], training_updates=1, candidate_version=1)
            with self.assertRaisesRegex(ValueError, "Training mode is locked"):
                registry.update_agent(agent["agent_id"], training_group="4p", training_players=4)
            unchanged = registry.get_agent(agent["agent_id"])
            self.assertEqual(unchanged["training_group"], "1v1")
            self.assertEqual(unchanged["training_players"], 2)

    def test_trainer_refuses_to_train_profile_in_wrong_mode_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(os.path.join(tmp, "registry"))
            maps = MapRepository(os.path.join(tmp, "maps"))
            manager = NeuroplayerTrainingManager(registry=registry, maps=maps, device="cpu")
            agent = registry.add_agent("DuelOnly", "", training_group="1v1", training_players=2)
            with self.assertRaisesRegex(ValueError, "Використання між режимами заборонене"):
                manager.train_agent(agent["agent_id"], rollout_steps=128, num_players=4)

    def test_training_mode_validation_requires_explicit_correct_group(self):
        self.assertEqual(validate_profile_training_mode({"name": "Duel", "training_group": "1v1", "training_players": 2}, 2), "1v1")
        with self.assertRaises(ValueError):
            validate_profile_training_mode({"name": "Four", "training_group": "4p", "training_players": 4}, 2)
        with self.assertRaises(ValueError):
            validate_profile_training_mode({"name": "Unknown"}, 4)

    def test_opponent_selection_uses_only_same_four_player_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(os.path.join(tmp, "registry"))
            maps = MapRepository(os.path.join(tmp, "maps"))
            manager = NeuroplayerTrainingManager(registry=registry, maps=maps, device="cpu")
            four_profiles = []
            for idx in range(4):
                path = os.path.join(tmp, f"four_{idx}.pt")
                CustomPPO(VariableMapActorCritic(width=24), PPOConfig(), device="cpu").save_checkpoint(
                    path, f"four_{idx}", extra={"training_group": "4p", "training_players": 4}
                )
                four_profiles.append(registry.add_agent(
                    f"Four{idx}", path, training_group="4p", training_players=4
                ))
            two_path = os.path.join(tmp, "duel.pt")
            CustomPPO(VariableMapActorCritic(width=24), PPOConfig(), device="cpu").save_checkpoint(
                two_path, "duel", extra={"training_group": "1v1", "training_players": 2}
            )
            registry.add_agent("DuelOnly", two_path, training_group="1v1", training_players=2)
            models, opponents = manager._load_opponents(four_profiles[0]["agent_id"], 4)
            self.assertEqual(len(opponents), 3)
            self.assertEqual(set(models), {2, 3, 4})
            self.assertTrue(all(a["training_group"] == "4p" for a in opponents))

    def test_atomic_json_write_retries_transient_permission_error(self):
        import atomic_io
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "state.json")
            original_replace = atomic_io.os.replace
            calls = {"count": 0}
            def sometimes_locked(src, dst):
                calls["count"] += 1
                if calls["count"] == 1:
                    raise PermissionError(13, "temporarily locked")
                return original_replace(src, dst)
            with patch("atomic_io.os.replace", side_effect=sometimes_locked):
                atomic_write_json(target, {"ok": True}, attempts=3)
            with open(target, "r", encoding="utf-8") as handle:
                self.assertTrue(json.load(handle)["ok"])
            self.assertGreaterEqual(calls["count"], 2)

    def test_registry_serializes_concurrent_writers_from_separate_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            def add_one(index):
                registry = NeuroplayerRegistry(tmp)
                return registry.add_agent(f"Concurrent{index}", f"{index}.pt")["agent_id"]
            with ThreadPoolExecutor(max_workers=8) as pool:
                ids = list(pool.map(add_one, range(24)))
            registry = NeuroplayerRegistry(tmp)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(registry.list_agents(sort_by_rating=False)), 24)



    def test_registry_does_not_treat_corrupt_existing_file_as_empty_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(tmp)
            registry.registry_path.write_text("{not valid json", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Cannot safely read neuroplayer registry"):
                registry.list_agents()
            self.assertEqual(registry.registry_path.read_text(encoding="utf-8"), "{not valid json")

    def test_pbt_rejects_donor_from_other_training_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(os.path.join(tmp, "registry"))
            maps = MapRepository(os.path.join(tmp, "maps"))
            manager = NeuroplayerTrainingManager(registry=registry, maps=maps, device="cpu")
            entries = []
            for name, group, players in (("Duel", "1v1", 2), ("DuelMate", "1v1", 2), ("Four", "4p", 4)):
                path = os.path.join(tmp, f"{name}.pt")
                CustomPPO(VariableMapActorCritic(width=24), PPOConfig(), device="cpu").save_checkpoint(
                    path, name, extra={"training_group": group, "training_players": players}
                )
                entries.append(registry.add_agent(name, path, training_group=group, training_players=players))
            with self.assertRaisesRegex(ValueError, "same mode"):
                manager.pbt_refresh(entries[0]["agent_id"], entries[2]["agent_id"], num_players=2)

    def test_ai_vs_ai_rejects_cross_mode_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = NeuroplayerRegistry(os.path.join(tmp, "registry"))
            maps = MapRepository(os.path.join(tmp, "maps"))
            manager = NeuroplayerTrainingManager(registry=registry, maps=maps, device="cpu")
            path = os.path.join(tmp, "duel.pt")
            CustomPPO(VariableMapActorCritic(width=24), PPOConfig(), device="cpu").save_checkpoint(
                path, "duel", extra={"training_group": "1v1", "training_players": 2}
            )
            profile = registry.add_agent("Duel", path, training_group="1v1", training_players=2)
            with self.assertRaisesRegex(ValueError, "cannot use profiles from another mode"):
                manager.run_ai_vs_ai(games=1, num_players=4, agent_ids=[profile["agent_id"]])



    def test_pair_evaluator_reports_validation_progress_after_each_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = MapRepository(os.path.join(tmp, "maps"))
            terrain = np.ones((14, 14), dtype=np.int8)
            repo.add_map(terrain, split="evaluation", num_players=2, map_id="progress-map")
            evaluator = NeuroplayerEvaluator(repo, device="cpu")
            fake = SimpleNamespace(
                map_id="progress-map", winner_agent_id="candidate", game_length=30,
                action_counts={1: [0] * 30, 2: [0] * 30},
            )
            events = []
            with patch.object(evaluator, "play_match", return_value=fake):
                result = evaluator.evaluate_pair(
                    "candidate.pt", "candidate", "incumbent.pt", "incumbent",
                    split="evaluation", games=3, progress_callback=events.append,
                )
            self.assertEqual(result["games"], 3)
            self.assertEqual([event["games_completed"] for event in events], [1, 2, 3])
            self.assertTrue(all(event["games_total"] == 3 for event in events))



if __name__ == "__main__":
    unittest.main()
