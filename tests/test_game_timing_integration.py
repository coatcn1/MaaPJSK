from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tests import test_cooperative_live as cooperative_test_helpers


class GameTimingIntegrationTests(unittest.TestCase):
    def test_cooperative_rounds_each_use_a_fresh_tap_feedback_player(self):
        helpers = cooperative_test_helpers.CooperativeTests()
        with tempfile.TemporaryDirectory() as directory:
            workflow = helpers.run_workflow(Path(directory))
            workflow.game_timing_templates = Mock()
            players = []
            def native(*args, **options):
                self.assertEqual(options["tap_feedback_initial_step_ms"], 35)
                self.assertIsNotNone(options["tap_feedback_chart"])
                self.assertNotIn("game_timing_correction", options)
                player = Mock()
                player.report = {"planned_actions": 2, "sent_actions": 0, "executed_actions": 0,
                                 "tap_feedback": {"effective": True}}
                def play(*_):
                    self.assertIs(workflow.tap_feedback_player, player)
                    player.report.update(sent_actions=2, executed_actions=2)
                player.play.side_effect = play
                player.close.side_effect = lambda: player.report.update(release_confirmed=True, release={
                    "reset_executed": True, "release_proof": "current-reset-jlog-and-cleanup"})
                players.append(player)
                return player
            with patch("project_sekai.native_player.NativePlayer", side_effect=native):
                reports = helpers.execute(workflow, count=2, engine="native",
                                          tap_feedback_initial_step_ms=35)
            self.assertEqual(len(players), 2)
            self.assertIsNone(workflow.tap_feedback_player)
            self.assertTrue(all("game_timing_feedback" not in report for report in reports))
