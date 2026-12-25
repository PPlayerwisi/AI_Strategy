import unittest

from rating_scope import apply_player_match_result


class PlayerRatingScopeTests(unittest.TestCase):
    def test_1v1_win_and_loss_change_research_rating(self):
        profile = {"base_rating": 10.0}
        apply_player_match_result(profile, won=True, num_players=2)
        self.assertEqual(profile["base_rating"], 14.5)
        apply_player_match_result(profile, won=False, num_players=2)
        self.assertEqual(profile["base_rating"], 12.5)
        self.assertEqual(profile["mode_stats"]["1v1"], {"matches": 2, "wins": 1, "losses": 1})

    def test_4p_results_do_not_change_1v1_research_rating(self):
        profile = {"base_rating": 41.75}
        apply_player_match_result(profile, won=True, num_players=4)
        apply_player_match_result(profile, won=False, num_players=4)
        self.assertEqual(profile["base_rating"], 41.75)
        self.assertEqual(profile["mode_stats"]["4p"], {"matches": 2, "wins": 1, "losses": 1})
        self.assertEqual(profile["matches"], 2)
        self.assertEqual(profile["wins"], 1)

    def test_unsupported_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_player_match_result({}, won=True, num_players=3)


if __name__ == "__main__":
    unittest.main()
