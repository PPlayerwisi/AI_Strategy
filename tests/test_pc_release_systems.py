import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from game_engine import CoreGameEngine, Unit
from map_passability import generate_passable_symmetric_terrain, validate_map_passability
from map_repository import MapRepository
from model_hub import ModelHubClient
from neuroplayer_evaluator import NeuroplayerEvaluator
from neuroplayer_model import CustomPPO, PPOConfig, VariableMapActorCritic
from neuroplayer_runtime import (
    NeuroplayerPoolRuntime,
    NumpyNeuroplayerAgent,
    export_checkpoint_to_npz,
)
from volunteer_trainer import VolunteerTrainingManager, compute_thread_budget


class MapPassabilityTests(unittest.TestCase):
    def test_generated_2p_and_4p_maps_are_always_passable(self):
        rng = np.random.default_rng(123)
        for players in (2, 4):
            active = (1, 2, 3, 4) if players == 4 else (1, 2)
            for size in (14, 18):
                terrain = generate_passable_symmetric_terrain(grid_size=size, num_players=players, rng=rng)
                ok, reason = validate_map_passability(terrain, active_factions=active)
                self.assertTrue(ok, f"Failed for {players}p {size}x{size}: {reason}")

    def test_walled_off_castle_is_rejected(self):
        terrain = np.ones((14, 14), dtype=np.int8)
        terrain[:, 7] = 0
        ok, _ = validate_map_passability(terrain, active_factions=(1, 2))
        self.assertFalse(ok)


class UnifiedEngineAndRuntimeTests(unittest.TestCase):
    def test_equal_round_end_bankruptcy_wipes_army_for_all_sides(self):
        slots = [
            {"faction": 1, "kind": "ai", "username": "AI", "ai_entry": {"origin": "built_in_heuristic", "label": "Bot"}},
            {"faction": 2, "kind": "human", "username": "Player", "ai_entry": None},
        ]
        eng = CoreGameEngine("r1", 2, slots, auto_run_ai=False, seed=7)
        # Force negative balance on both factions simultaneously
        eng.factions[1]["gold"] = 0.0
        eng.factions[2]["gold"] = 0.0
        eng.territory[:] = 0
        eng._process_global_round_end(lang="en")
        f1_units = [u for u in eng.units.values() if u.faction == 1]
        f2_units = [u for u in eng.units.values() if u.faction == 2]
        self.assertEqual(len(f1_units), 0)
        self.assertEqual(len(f2_units), 0)
        self.assertEqual(eng.factions[1]["gold"], 0.0)
        self.assertEqual(eng.factions[2]["gold"], 0.0)

    def test_npz_export_matches_pytorch_forward_and_runs_in_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = VariableMapActorCritic(width=48).eval()
            trainer = CustomPPO(policy, PPOConfig(), device="cpu")
            pt_path = Path(tmp) / "atlas.pt"
            npz_path = Path(tmp) / "atlas.npz"
            trainer.save_checkpoint(str(pt_path), "np_atlas", extra={"training_group": "1v1", "training_players": 2})

            rec = export_checkpoint_to_npz(
                pt_path,
                npz_path,
                profile_id="np_atlas",
                name="Atlas",
                training_group="1v1",
                training_players=2,
                rating=1240.0,
                rating_deviation=180.0,
                checkpoint_version=3,
                dtype="float32",
            )
            self.assertTrue(npz_path.is_file())
            self.assertEqual(len(rec["sha256"]), 64)

            np_agent = NumpyNeuroplayerAgent.from_npz(npz_path, expected_num_players=2)
            rng = np.random.default_rng(99)
            m = rng.normal(size=(32, 18, 18)).astype(np.float32)
            g = rng.normal(size=(41,)).astype(np.float32)
            with torch.no_grad():
                maps_t, valid_t = policy.collate_maps([m], torch.device("cpu"))
                t_logits, t_val = policy(maps_t, torch.as_tensor(g[None, :]), valid_t)
            n_logits, n_val = np_agent.forward_logits_and_value(m, g)
            self.assertLess(float(np.max(np.abs(t_logits.squeeze(0).numpy() - n_logits))), 1e-4)
            self.assertLess(abs(float(t_val.item()) - n_val), 1e-4)

            # Run a real turn inside CoreGameEngine with the NumPy neuroplayer
            entry = {
                "agent_id": "np_atlas",
                "name": "Atlas",
                "label": "NP: Atlas",
                "training_group": "1v1",
                "training_players": 2,
                "rating": 1240.0,
                "weight_path": str(npz_path),
                "weight_format": "npz",
                "origin": "neuroplayer",
            }
            runtime = NeuroplayerPoolRuntime(registry_dir=Path(tmp) / "empty_reg", bundled_dir=Path(tmp) / "empty_b", hub_cache_dir=Path(tmp) / "empty_h")
            slots = [
                {"faction": 1, "kind": "ai", "username": "NP: Atlas", "ai_entry": entry},
                {"faction": 2, "kind": "ai", "username": "NP: Atlas", "ai_entry": entry},
            ]
            eng = CoreGameEngine("sim_test", 2, slots, auto_run_ai=False, agent_resolver=runtime.get_agent, seed=5)
            eng.execute_single_simulation_turn()
            self.assertGreater(eng.decision_steps, 0)

    def test_evaluator_candidate_dispatch_is_strictly_if_else_by_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            ev = NeuroplayerEvaluator(MapRepository(tmp), device="cpu")
            with patch.object(ev, "evaluate_pair", return_value={"num_players": 2}) as m2,                  patch.object(ev, "evaluate_four_player_candidate", return_value={"num_players": 4}) as m4:
                r2 = ev.evaluate_candidate(num_players=2, candidate_checkpoint="c.pt", candidate_id="c", incumbent_checkpoint="i.pt", incumbent_id="i")
                self.assertEqual(r2["num_players"], 2)
                m2.assert_called_once()
                m4.assert_not_called()

                r4 = ev.evaluate_candidate(num_players=4, candidate_checkpoint="c.pt", candidate_id="c", incumbent_checkpoint="i.pt", incumbent_id="i", other_checkpoints={"o1": "1.pt", "o2": "2.pt"})
                self.assertEqual(r4["num_players"], 4)
                m4.assert_called_once()

                with self.assertRaises(ValueError):
                    ev.evaluate_candidate(num_players=3, candidate_checkpoint="c.pt", candidate_id="c", incumbent_checkpoint="i.pt", incumbent_id="i")


class HubAndVolunteerTests(unittest.TestCase):
    def test_model_hub_local_publish_updates_live_runtime_without_reinstall(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "models_cache"
            cfg_path = Path(tmp) / "hub_config.json"
            hub = ModelHubClient(cache_dir=cache_dir, config_path=cfg_path)

            policy = VariableMapActorCritic(width=48).eval()
            trainer = CustomPPO(policy, PPOConfig(), device="cpu")
            pt_path = Path(tmp) / "nova.pt"
            trainer.save_checkpoint(str(pt_path), "np_nova", extra={"training_group": "1v1", "training_players": 2})

            res = hub.publish_promoted_model(
                pt_path=pt_path,
                profile={"agent_id": "np_nova", "name": "Nova", "training_group": "1v1", "rating": 1280.0, "rating_deviation": 150.0, "checkpoint_version": 5},
            )
            self.assertTrue(res["cached_locally"])

            runtime = NeuroplayerPoolRuntime(
                registry_dir=Path(tmp) / "no_reg",
                bundled_dir=Path(tmp) / "no_bundled",
                hub_cache_dir=cache_dir,
            )
            profiles = runtime.list_profiles(2)
            self.assertEqual(len(profiles), 1)
            self.assertEqual(profiles[0]["agent_id"], "np_nova")
            self.assertEqual(profiles[0]["source"], "hub_cache")
            self.assertEqual(profiles[0]["checkpoint_version"], 5)

    def test_volunteer_trainer_requires_explicit_consent_before_enabling(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = VolunteerTrainingManager(
                settings_path=Path(tmp) / "user_settings.json",
                data_root=Path(tmp),
            )
            # Enabling without consent must be blocked and request consent
            r1 = mgr.update_settings({"enabled": True, "cpu_percent": 30})
            self.assertFalse(r1["ok"])
            self.assertTrue(r1["needs_consent"])
            self.assertFalse(mgr.load_settings()["enabled"])

            # Accepting consent + enabling persists settings cleanly
            with patch.object(mgr, "_start_worker_unlocked", return_value=(True, "mocked")):
                r2 = mgr.update_settings({"consent_accepted": True, "enabled": True, "schedule": "idle_only", "cpu_percent": 35})
            self.assertTrue(r2["ok"])
            saved = mgr.load_settings()
            self.assertTrue(saved["consent_accepted"])
            self.assertTrue(saved["enabled"])
            self.assertEqual(saved["cpu_percent"], 35)
            self.assertEqual(saved["schedule"], "idle_only")
            self.assertGreaterEqual(compute_thread_budget(25, "background_limited"), 1)


if __name__ == "__main__":
    unittest.main()
