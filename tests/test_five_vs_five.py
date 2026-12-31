from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from project_sekai.cooperative_live import CooperativeLive, CooperativeNavigator, RuntimeRecoveryExhausted
from project_sekai.five_vs_five import FiveVsFivePages
from project_sekai.live_end import LiveEndGuard
from project_sekai.ocr import Reading


class FiveVsFivePageTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((720, 1280, 3), 55, np.uint8)
        self.text = {}
        ocr = Mock()
        ocr.read.side_effect = lambda frame, box: Reading(self.text.get(box, ""), .99)
        self.pages = FiveVsFivePages(ocr)
        self.w = CooperativeLive.__new__(CooperativeLive)
        self.nav = self.w.navigator = CooperativeNavigator.__new__(CooperativeNavigator)
        self.nav.templates = {name: np.zeros((5, 5, 3), np.uint8)
                              for name in ("cooperative_personal_result", "home", "playing", "life_hud")}
        self.nav.threshold = .83
        self.nav.five_vs_five = self.w.five_vs_five = self.pages

    def test_public_room_requires_unmasked_activity_cards_and_supports_bonus_return(self):
        self.frame[177:274, 658:1195] = (110, 184, 225)
        self.frame[364:471, 657:1185] = (117, 155, 218)
        self.text.update({(674, 95, 840, 136): "SELECT ROOM", (792, 184, 1052, 246): "フリーマッチ",
                          (789, 367, 1100, 442): "ベテランマッチ", (732, 280, 1115, 338): "チームを組んで5Vs5ライブ"})
        for name in ("cooperative_room", "prepare"):
            self.assertGreaterEqual(self.nav.match(self.frame, name)[0], self.nav.threshold)
        self.assertFalse(self.pages.room_visible(self.frame // 2))
        self.assertFalse(self.pages.room_visible(self.frame[:360]))
        self.text[(732, 280, 1115, 338)] = "みんなでライブ"
        self.assertFalse(self.pages.room_visible(self.frame))
        self.text[(792, 184, 1052, 246)] = "フリールーム"
        self.assertFalse(self.pages.free_match_label(self.frame))

    def test_waiting_requires_both_empty_slot_icon_and_label(self):
        self.text[(1057, 370, 1207, 406)] = "WAITING..."
        self.assertIsNone(self.pages.matching_stage(self.frame))
        cv2.rectangle(self.frame, (1103, 328), (1152, 361), (240, 240, 240), -1)
        cv2.fillConvexPoly(self.frame, np.array([[1129, 357], [1140, 357], [1138, 372]]), (240, 240, 240))
        self.assertEqual(self.pages.matching_stage(self.frame), "matching")
        self.text.clear()
        self.assertIsNone(self.pages.matching_stage(self.frame))

    def bonus_fixture(self):
        self.frame[177:274, 658:1195] = (110, 184, 225)
        self.frame[364:471, 657:1185] = (117, 155, 218)
        self.text.update({(674, 95, 840, 136): "SELECT ROOM", (792, 184, 1052, 246): "フリーマッチ",
                          (789, 367, 1100, 442): "ベテランマッチ", (732, 280, 1115, 338): "チームを組んで5Vs5ライブ"})
        notice = self.frame.copy()
        notice[307:413] = (100, 83, 76)
        self.text[(465, 342, 808, 380)] = "ライブポーナスを5回復しました。"
        nav = self.nav
        nav.stop_requested = self.w.stop_requested = lambda: False
        nav.log_message = Mock()
        nav.device = self.w.device = Mock()
        nav._persist_recovery_evidence = Mock()
        nav._save_failure = Mock()
        nav.bonus_reader = self.w.read_available_bonus = lambda f: (5 if f is notice else 0, Reading("5/25", .99))
        nav.recovery_evidence = dict(mode="small", requested_bottles=5, available_before=0, expected_increase=5,
                                     completed_bottles=0, status="started", ok_requested=True)
        original_match = nav.match
        nav.match = lambda frame, name, area=None: (original_match(frame, name, area)
                    if name in {"prepare", "cooperative_room"} else (0., (0, 0)))
        return notice

    def test_recovery_overlay_can_prove_credit_but_cannot_authorize_join(self):
        notice = self.bonus_fixture()
        nav = self.nav
        self.assertFalse(self.pages.room_visible(notice))
        self.assertTrue(nav._bonus_return_visible(notice))
        for text in ("ライブボーナスを5回復しますか？", "ライブボーナスを10回復しました。", "ルームが解散されました。"):
            self.text[(465, 342, 808, 380)] = text
            self.assertFalse(nav._bonus_return_visible(notice))
        nav.device.back.assert_not_called()

    def test_bonus_banner_retries_back_after_credit_and_stops_on_clear_room(self):
        notice = self.bonus_fixture()
        nav = self.nav
        now = [0.]
        nav.recovery_evidence = {}
        nav.device.screenshot.side_effect = lambda: notice if nav.device.back.call_count < 2 else self.frame
        nav.recover_bonus_from_dialog = Mock(side_effect=lambda *_: nav.recovery_evidence.update(ok_requested=True))
        saved = []
        nav.device.back.side_effect = lambda: self.assertEqual(saved, [5])
        with patch("project_sekai.navigator.time.sleep", side_effect=lambda n: now.__setitem__(0, now[0]+n)), \
                patch("project_sekai.navigator.time.monotonic", side_effect=lambda: now[0]):
            nav._recover_and_verify(self.frame, "small", 5, on_recovered=lambda n, image: saved.append(n))
        self.assertEqual(nav.recovery_evidence["status"], "credited")
        self.assertEqual(nav.device.back.call_count, 2)
        nav.recover_bonus_from_dialog.assert_called_once_with("small", 5)
        nav.device.tap.assert_not_called()

    def test_late_bonus_after_failure_is_rechecked_and_recorded_before_dismissal(self):
        notice = self.bonus_fixture()
        nav = self.nav
        w = self.w
        w.pause = Mock()
        w.log = Mock()
        report = {"recovery": dict(nav.recovery_evidence), "bonus": {"consumption": 5, "availability": "insufficient"}}
        nav.device.screenshot.side_effect = lambda: self.frame if nav.device.back.called else notice
        nav.device.back.side_effect = lambda: self.assertEqual(report["recovery"]["completed_bottles"], 5)
        with tempfile.TemporaryDirectory() as directory, patch("project_sekai.navigator.time.sleep"):
            self.assertTrue(w.reconcile_bonus_recovery(notice, report, Path(directory)))
        nav.device.back.assert_called_once()
        nav.device.tap.assert_not_called()
        self.assertEqual(report["bonus"]["availability"], "recovered")
        self.assertEqual(nav.recovery_evidence["status"], "credited")

    def test_completed_banner_disappears_during_preflight_no_back_on_room(self):
        notice = self.bonus_fixture()
        self.nav.device.screenshot.side_effect = [notice, self.frame, self.frame]
        self.nav.recovery_evidence.update(status="credited", completed_bottles=5)
        self.nav._dismiss_bonus_notice("关闭体力回复完成提示")
        self.nav.device.back.assert_not_called()

    def test_new_task_recovers_previous_notice_without_second_back_on_lost_receipt(self):
        notice = self.bonus_fixture()
        self.nav.device.screenshot.side_effect = [notice, notice, self.frame]
        self.nav.device.back.side_effect = OSError("回执丢失")
        with patch("project_sekai.navigator.time.sleep"):
            self.assertTrue(self.w.handle_previous_bonus_notice(notice, {"attempts": []}))
        self.nav.device.back.assert_called_once()
        self.nav.device.tap.assert_not_called()
        self.assertFalse(self.w.handle_previous_bonus_notice(notice, {"attempts": [{}]}))

    def test_insufficient_increase_never_closes_notice_or_marks_credit(self):
        notice = self.bonus_fixture()
        batch = dict(self.nav.recovery_evidence, available_before=1)
        report = {"recovery": batch, "bonus": {"consumption": 5, "availability": "insufficient"}}
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(self.w.reconcile_bonus_recovery(notice, report, Path(directory)))
        self.assertEqual(batch["completed_bottles"], 0)
        self.nav.device.back.assert_not_called()
        self.nav._persist_recovery_evidence.assert_not_called()

    def test_stop_before_dismissal_prevents_back(self):
        notice = self.bonus_fixture()
        self.nav.device.screenshot.return_value = notice
        self.nav.stop_requested = lambda: self.nav.device.preflight.called
        with self.assertRaises(InterruptedError):
            self.nav.close_room_bonus_notice(5, "关闭提示")
        self.nav.device.back.assert_not_called()

    def test_persistent_credited_banner_obeys_original_deadline_and_spaces_back_requests(self):
        notice = self.bonus_fixture()
        w = self.w
        w.log = Mock()
        self.nav.device.screenshot.return_value = notice
        report = {"attempts": [{}], "bonus": {"availability": "insufficient", "consumption": 5},
                  "recovery": dict(self.nav.recovery_evidence), "error": "原始体力异常"}
        now = [0.]
        def advance(seconds):
            now[0] += seconds
        w.pause = advance
        with tempfile.TemporaryDirectory() as directory, \
                patch("project_sekai.navigator.time.sleep", side_effect=advance), \
                patch("project_sekai.navigator.time.monotonic", side_effect=lambda: now[0]):
            w.report_root = Path(directory)
            w.check_runtime_recovery_deadline(report, "原始体力异常", enforce=False)
            advance(9.)
            with self.assertRaisesRegex(RuntimeRecoveryExhausted, "60 秒"):
                w.reconcile_bonus_recovery(notice, report, Path(directory))
        self.assertLess(now[0], 60.5)
        self.assertEqual(report["recovery"]["completed_bottles"], 5)
        self.assertLessEqual(self.nav.device.back.call_count, 8)
        self.assertEqual(report["error"], "原始体力异常")
        self.nav.device.tap.assert_not_called()

    def test_two_teams_do_not_depend_on_current_event_name_or_side(self):
        self.frame[104:165, 150:456] = (230, 185, 60)
        self.frame[107:155, 890:1190] = (62, 147, 241)
        self.assertIsNone(self.pages.matching_stage(self.frame))
        self.text[(843, 86, 1210, 135)] = "相手チームとのマッチングまで"
        self.assertEqual(self.pages.matching_stage(self.frame), "team")
        self.text.clear()
        self.text[(847, 96, 1097, 163)] = "マッチング中…"
        self.assertEqual(self.pages.matching_stage(self.frame), "opponent")
        self.frame[107:155, 890:1190] = 60
        self.assertIsNone(self.pages.matching_stage(self.frame))

    def test_both_scores_and_two_frames_are_required_for_five_vs_five_settlement(self):
        self.frame[16:132, 599:1024] = (62, 147, 241)
        self.frame[588:705, 238:652] = (230, 185, 60)
        self.text.update({(161, 178, 289, 218): "合計スコア", (169, 208, 507, 277): "001234567",
                          (769, 445, 905, 485): "合計スコア"})
        self.assertFalse(self.pages.team_result(self.frame))
        self.text[(765, 479, 1114, 540)] = "002345678"
        self.w.score = Mock(return_value=0.)
        self.nav.match = Mock(return_value=(0., (0, 0)))
        page = self.w.settlement_page(self.frame)
        self.assertEqual(page, "team_result")
        report = {"playback": {"planned_actions": 1, "sent_actions": 1, "release_confirmed": False}}
        guard = LiveEndGuard(self.nav, report, life_seen=True, require_settlement=True)
        self.assertFalse(guard.observe(self.frame, settlement_page=page))
        report["playback"]["release_confirmed"] = True
        self.assertFalse(guard.observe(self.frame, settlement_page=page))
        self.assertTrue(guard.observe(self.frame, settlement_page=page))
        self.w.five_vs_five = None
        self.assertIsNone(self.w.settlement_page(self.frame))
