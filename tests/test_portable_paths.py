import json
import os
from pathlib import Path
import tempfile
import unittest

import game_config
from neuroplayer_registry import NeuroplayerRegistry


class PortablePathTests(unittest.TestCase):
    def test_game_config_defaults_are_anchored_to_project_root(self):
        project_root = Path(game_config.__file__).resolve().parent
        self.assertEqual(game_config.PROJECT_ROOT, project_root)
        if not os.environ.get("AI_STRATEGY_DATA_DIR", "").strip():
            self.assertEqual(Path(game_config.NEUROPLAYER_DIR), project_root / "selfplay_pool" / "neuroplayers")
            self.assertEqual(Path(game_config.MAP_REPOSITORY_DIR), project_root / "map_repository")

    def test_registry_migrates_legacy_windows_absolute_paths_to_portable_relative(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg_dir = Path(tmp) / "selfplay_pool" / "neuroplayers"
            ckpt_dir = reg_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True)
            ckpt_file = ckpt_dir / "np_abc123_v0000.pt"
            ckpt_file.write_bytes(b"dummy")

            legacy_path = r"D:\типу_робочий_стіл\AI_Strategy\selfplay_pool\neuroplayers\checkpoints\np_abc123_v0000.pt"
            reg_file = reg_dir / "registry.json"
            reg_file.write_text(json.dumps({
                "format_version": 1,
                "agents": [{
                    "agent_id": "np_abc123",
                    "name": "Atlas",
                    "checkpoint": legacy_path,
                    "checkpoint_history": [legacy_path],
                    "candidate_history": [{"checkpoint": legacy_path, "version": 0}],
                    "lineage_events": [{"checkpoint": legacy_path, "donor_checkpoint": legacy_path}],
                    "training_group": "1v1",
                    "training_players": 2,
                    "rating": 1200.0,
                    "rating_deviation": 350.0,
                }],
                "matches": [],
            }), encoding="utf-8")

            reg = NeuroplayerRegistry(reg_dir)
            agent = reg.get_agent("np_abc123")
            expected = "selfplay_pool/neuroplayers/checkpoints/np_abc123_v0000.pt"
            self.assertEqual(agent["checkpoint"], expected)
            self.assertEqual(agent["checkpoint_history"], [expected])
            self.assertEqual(agent["candidate_history"][0]["checkpoint"], expected)
            self.assertEqual(agent["lineage_events"][0]["checkpoint"], expected)
            self.assertEqual(agent["lineage_events"][0]["donor_checkpoint"], expected)
            self.assertFalse(reg.is_absolute_path_str(agent["checkpoint"]))

            resolved = reg.resolve_checkpoint_path(agent["checkpoint"])
            self.assertEqual(resolved.resolve(), ckpt_file.resolve())

    def test_build_script_has_no_personal_drive_paths(self):
        ps1 = (Path(game_config.__file__).resolve().parent / "desktop" / "build_windows.ps1").read_text(encoding="utf-8")
        self.assertNotIn("D:\\programs", ps1)
        self.assertNotIn("D:\programs", ps1)
        self.assertNotIn("3.15.2", ps1)
        self.assertIn("Find-InnoSetupCompiler", ps1)


if __name__ == "__main__":
    unittest.main()
