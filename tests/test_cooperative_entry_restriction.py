import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from project_sekai.cooperative_live import (CooperativeLive, CooperativeNavigator,
                                             CooperativeEntryRestricted, RuntimeRecoveryExhausted)
from project_sekai.ocr import LineOcr
from project_sekai.song_identity import read_image


class EntryRestrictionReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.failure = cls.root / ".local/mfa-generic/debug/cooperative-chart-runs/20261201-154353-058cf7df/failure.png"
        if not cls.failure.is_file():
            raise unittest.SkipTest("本机真实限制截图未提供")
        cls.ocr = LineOcr(cls.root / "resource/models/song_title_ocr")
        cls.navigator = CooperativeNavigator(None, cls.root / ".local/config.json",
                                           cls.root / ".local/mfa-generic/config/cooperative-templates.json")
        cls.frame = read_image(cls.failure)

    def setUp(self):
        self.w = w = CooperativeLive.__new__(CooperativeLive)
        w.navigator, w.ocr = self.navigator, self.ocr
        w.entry_notice_guard = True
        w.check_runtime_stop = Mock()
        w.pause = Mock()
        w.device = Mock()
        w.screenshot = Mock(return_value=self.frame.copy())
        w.current_report = {}
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        w.current_directory = Path(self.tmp.name)
        w.report_root = Path(self.tmp.name)

    def test_real_failure_rejected_by_old_menu_but_restriction_confirmed(self):
        self.assertLess(self.w.score(self.frame, "live_menu"), self.navigator.threshold)
        self.assertTrue(self.w.entry_restriction_visible(self.frame))
        with self.assertRaisesRegex(CooperativeEntryRestricted, "临时限制多人"):
            self.w.handle_entry_restriction(self.frame, self.w.current_report, self.w.current_directory)
        self.assertTrue(self.w.current_report["entry_restriction"]["confirmed"])
        self.assertTrue(issubclass(CooperativeEntryRestricted, RuntimeRecoveryExhausted))
        self.w.device.tap.assert_not_called()
        self.w.device.back.assert_not_called()

    def test_real_normal_pages_are_negative(self):
        for name in ("live_menu", "home", "playfield", "title_screen", "prepare", "result_score"):
            with self.subTest(name=name):
                self.assertFalse(self.w.entry_restriction_visible(read_image(self.root / f".local/captures/{name}.png")))

    def test_real_notice_and_member_room_are_negative(self):
        for relative in (".local/diagnose-20261025-stuck-home/notice-acceptance-203139/entry-notice-1.png",
                         ".local/mfa-generic/debug/cooperative-chart-runs/20261201-135956-8861e3bf/attempt-1/room-disbanded-notice.png"):
            with self.subTest(path=relative):
                self.assertFalse(self.w.entry_restriction_visible(read_image(self.root / relative)))

    def test_open_rooms_terminates_before_navigation(self):
        with self.assertRaises(CooperativeEntryRestricted):
            self.w.open_rooms()
        self.w.device.tap.assert_not_called()
        self.w.device.back.assert_not_called()

    def test_full_run_stops_without_count_or_recovery(self):
        self.w.safe_log = Mock()
        self.w.make_report_directory = Mock(side_effect=lambda path: path.mkdir(parents=True))
        self.w.stop_requested = lambda: False
        self.w.recover_runtime_failure = Mock()
        self.w.device.screenshot.return_value = self.frame
        with self.assertRaises(CooperativeEntryRestricted):
            self.w.run(99, "expert", "random", engine="native")
        self.assertEqual((self.w.performed_rounds, self.w.completed_rounds), (0, 0))
        self.w.make_report_directory.assert_called_once()
        self.w.recover_runtime_failure.assert_not_called()
        self.assertEqual(self.w.last_report["task_state"], "entry_restricted")
        self.assertIn("临时限制", self.w.last_report["error"])
        self.w.device.back.assert_not_called()

    def test_transient_overlay_never_clicks_through(self):
        self.w.screenshot.return_value = read_image(self.root / ".local/captures/live_menu.png")
        self.assertTrue(self.w.handle_entry_restriction(self.frame, {}, self.w.current_directory))
        self.assertNotIn("entry_restriction", self.w.current_report)
        self.w.device.tap.assert_not_called()
        self.w.device.back.assert_not_called()

    def test_outside_entry_scope_and_explicit_rollback(self):
        self.w.join_request_count = 1
        self.assertFalse(self.w.handle_entry_restriction(self.frame, {}, self.w.current_directory))
        self.w.join_request_count = 0
        self.w.entry_notice_guard = False
        self.assertFalse(self.w.handle_entry_restriction(self.frame, {}, self.w.current_directory))

    def test_terminal_report_failure_does_not_retry(self):
        report = {"entry_restriction": {"confirmed": True}, "started_at": "now", "room": "veteran",
                  "requested_difficulty": "expert", "error": "游戏临时限制"}
        self.w.safe_log = Mock()
        with patch("project_sekai.cooperative_live._write_json", side_effect=OSError("disk")) as write:
            self.w.persist_runtime_report(report, self.w.current_directory)
        self.assertEqual(report["task_state"], "entry_restricted")
        self.assertEqual(write.call_count, 1)
        self.assertFalse(report["completed"])


class EntryRestrictionSafetyTests(unittest.TestCase):
    def setUp(self):
        self.w = w = CooperativeLive.__new__(CooperativeLive)
        w.entry_notice_guard = True
        w.current_report = {}
        w.current_directory = None
        w.ocr = Mock()
        w.device = Mock()
        w.check_runtime_stop = Mock()
        w.pause = Mock()
        w.screenshot = Mock(return_value=object())
        w.entry_restriction_visible = Mock(side_effect=[True, False])

    def test_transient_candidate_suppresses_input_without_claiming_confirmation(self):
        self.assertTrue(self.w.handle_entry_restriction(object(), self.w.current_report, None))
        self.assertNotIn('entry_restriction', self.w.current_report)
        self.w.device.tap.assert_not_called()
        self.w.device.back.assert_not_called()

    def test_transient_flicker_cannot_skip_entry_deadline(self):
        self.w.entry_deadline = 1.
        self.w.handle_entry_restriction = Mock(return_value=True)
        with patch('project_sekai.cooperative_live.time.monotonic', return_value=2.):
            with self.assertRaisesRegex(TimeoutError, '60'):
                self.w.open_rooms()
        self.w.screenshot.assert_called_once()

    def test_confirmed_restriction_uses_terminal_without_diagnostics(self):
        self.w.entry_restriction_visible.side_effect = None
        self.w.entry_restriction_visible.return_value = True
        with patch('project_sekai.cooperative_live.enabled', return_value=False):
            with self.assertRaises(CooperativeEntryRestricted):
                self.w.handle_entry_restriction(object(), self.w.current_report, None)
            self.w.persist_runtime_report(self.w.current_report, None)
        self.assertEqual(self.w.current_report['task_state'], 'entry_restricted')
        self.assertTrue(self.w.current_report['diagnostics_disabled'])
        self.w.device.back.assert_not_called()


    def test_scope_rejects_joined_input_pending_and_explicit_rollback(self):
        for attribute, value in (("join_request_count", 1), ("pending_native_player", object()),
                                 ("entry_notice_guard", False), ("matched", True)):
            with self.subTest(attribute=attribute):
                with patch.object(self.w, attribute, value, create=True):
                    self.assertFalse(self.w.handle_entry_restriction(object(), {}, None))
        self.w.entry_restriction_visible.assert_not_called()

    def test_user_stop_precedes_restriction_confirmation(self):
        self.w.check_runtime_stop.side_effect = InterruptedError("用户停止")
        with self.assertRaises(InterruptedError):
            self.w.handle_entry_restriction(object(), self.w.current_report, None)
        self.assertNotIn('entry_restriction', self.w.current_report)
        self.w.screenshot.assert_not_called()
        self.w.device.back.assert_not_called()

    def test_terminal_persistence_failure_is_bounded_without_real_frame(self):
        self.w.report_root = Path('unused')
        self.w.safe_log = Mock()
        report = {"entry_restriction": {"confirmed": True}, "started_at": "now", "room": "veteran",
                  "requested_difficulty": "expert", "error": "游戏临时限制"}
        with patch('project_sekai.cooperative_live._write_json', side_effect=OSError('disk')) as write, \
                patch('project_sekai.cooperative_live.append_cooperative_result_index', side_effect=OSError('disk')) as index:
            self.w.persist_runtime_report(report, Path('unused'))
        self.assertEqual((write.call_count, index.call_count), (1, 1))
        self.assertEqual(report['task_state'], 'entry_restricted')
