from collections import deque
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from project_sekai import diagnostics
from project_sekai.chart_player import Touch
from project_sekai.cooperative_live import CooperativeLive
from project_sekai.one_shot_live import OneShotLive
from project_sekai.performance_settings import PerformanceSettings
from project_sekai.solo_live import SoloLive
from project_sekai.song_identity import write_image


class AdaptivePerformanceEvidenceTests(unittest.TestCase):
    frame = np.zeros((16, 32, 3), np.uint8)

    def setUp(self):
        diagnostics.configure(False, framework=False)
        self.addCleanup(diagnostics.configure, False, framework=False)

    def make_run(self, cls, directory, *, full=False):
        workflow = cls.__new__(cls)
        workflow.full_performance_screenshots = full
        workflow.begin_performance_trace()
        workflow.set_performance_trace_plan((
            Touch(.1, 2, 0, "down", 640, 570),
            Touch(.15, 0, 0, "up"),
        ))
        workflow.final_frame = workflow.loading_frame = self.frame
        workflow.life_frames = [(.1, self.frame)]
        workflow.anchor_frames = [(1.3, self.frame)]
        workflow.life_recent_frames = deque([(.1, self.frame)])
        workflow.life_sample_images = deque([({"elapsed_s": .1}, self.frame, self.frame)])
        one_shot = cls is OneShotLive
        report = {"mode": "one_shot" if one_shot else "recorded_result",
                  "completed": True, "engine": "native",
                  "result_status": "not_collected" if one_shot else "recorded",
                  "judgements": {} if one_shot else {"good": 0, "bad": 0, "miss": 0, "great": 2},
                  "report_path": str(directory / "report.json"),
                  "playback": {"planned_actions": 2, "sent_actions": 2, "executed_actions": 2,
                               "release_confirmed": True, "release": {
                                   "reset_executed": True, "release_proof": "current-reset-jlog-and-cleanup"}}}
        return workflow, report

    def test_clean_runs_keep_trace_and_key_images_in_all_modes(self):
        for cls in (SoloLive, CooperativeLive, OneShotLive):
            with self.subTest(mode=cls.__name__), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                workflow, report = self.make_run(cls, directory)
                result = "life-hud-disappeared.png" if cls is OneShotLive else "result.png"
                write_image(directory / result, self.frame)
                workflow.record_settlement_screenshot(directory / "settlement-last.png", self.frame)
                workflow.save_evidence(report, directory)
                self.assertEqual({p.name for p in directory.iterdir()},
                                 {result, "final-cover.png", "trace.jsonl", "touch-plan.jsonl"})
                self.assertEqual(report["screenshot_evidence"], {"mode": "adaptive", "retain_detail": False})
                self.assertFalse(workflow.anchor_frames)
                self.assertFalse(workflow.life_frames)
                self.assertFalse(workflow.settlement_frames)
                self.assertNotIn("anchor_frames", report)
                self.assertNotIn("life_samples", report)

    def test_failure_retains_opening_and_latest_bounded_settlement_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            workflow, report = self.make_run(CooperativeLive, directory)
            report.update(completed=False, error="原结算异常")
            for index in range(12):
                name = f"settlement-{index:02d}.png"
                workflow.record_settlement_screenshot(directory / name, self.frame)
            self.assertEqual(list(directory.glob("*.png")), [])
            workflow.save_evidence(report, directory)
            self.assertEqual(len(list(directory.glob("settlement-*.png"))), 8)
            self.assertFalse((directory / "settlement-03.png").exists())
            self.assertTrue((directory / "settlement-04.png").is_file())
            self.assertTrue((directory / "anchor-frame-00.png").is_file())
            self.assertTrue((directory / "life-sample-000-hud.png").is_file())
            self.assertEqual(report["error"], "原结算异常")
            self.assertTrue(report["screenshot_evidence"]["retain_detail"])

    def test_partial_results_low_judgements_and_interrupted_play_retain_detail(self):
        for diff in ({"result_status": "unreadable"}, {"judgements": {"miss": 1}},
                     {"cancelled": True}, {"runtime_recovery": {"state": "persisted"}}):
            with self.subTest(diff=diff), tempfile.TemporaryDirectory() as tmp:
                workflow, report = self.make_run(SoloLive, Path(tmp))
                report.update(diff)
                workflow.save_evidence(report, Path(tmp))
                self.assertTrue(report["screenshot_evidence"]["retain_detail"])
                self.assertTrue((Path(tmp) / "anchor-frame-00.png").is_file())

    def test_full_setting_retains_detail_and_total_no_logs_takes_precedence(self):
        for disabled in (True, False):
            diagnostics.configure(disabled, framework=False, full_performance_screenshots=True)
            with self.subTest(disabled=disabled), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                workflow, report = self.make_run(SoloLive, directory, full=True)
                workflow.record_settlement_screenshot(directory / "settlement-last.png", self.frame)
                workflow.save_evidence(report, directory)
                if disabled:
                    self.assertEqual(list(directory.iterdir()), [])
                    self.assertEqual(report["screenshot_evidence"]["mode"], "disabled")
                else:
                    self.assertEqual(report["screenshot_evidence"], {"mode": "full", "retain_detail": True})
                    self.assertTrue((directory / "settlement-last.png").is_file())
                    self.assertTrue((directory / "anchor-frame-00.png").is_file())

    def test_unconfirmed_release_cannot_flush_deferred_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            workflow, report = self.make_run(SoloLive, directory)
            report["playback"]["release_confirmed"] = False
            workflow.record_settlement_screenshot(directory / "settlement-last.png", self.frame)
            workflow.save_evidence(report, directory)
            self.assertTrue(report["screenshot_evidence"]["retain_detail"])
            self.assertEqual(len(workflow.anchor_frames), 1)
            self.assertFalse((directory / "anchor-frame-00.png").exists())
            self.assertFalse((directory / "settlement-last.png").exists())

    def test_config_keeps_adaptive_default_and_validates_explicit_full_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "config" / "performance-settings.json"
            path.parent.mkdir()
            values = vars(PerformanceSettings()).copy()
            values.pop("full_performance_screenshots")
            path.write_text(json.dumps(values), encoding="utf-8")
            self.assertFalse(PerformanceSettings.load(path).full_performance_screenshots)
            path.write_text(json.dumps({**values, "full_performance_screenshots": True}), encoding="utf-8")
            with patch("project_sekai.diagnostics._framework_configured", True):
                self.assertTrue(diagnostics.load_policy(root).full_performance_screenshots)
            self.assertTrue(diagnostics.full_performance_screenshots_enabled())
            path.write_text(json.dumps({**values, "full_performance_screenshots": 1}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "截图开关"):
                PerformanceSettings.load(path)
