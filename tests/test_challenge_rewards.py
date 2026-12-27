from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from project_sekai.challenge_live import ChallengeLive
from project_sekai.challenge_rewards import ChallengeRewards, _crystal, _reward_grid
from project_sekai.ocr import Reading


def scene():
    frame = np.full((720, 1280, 3), 80, np.uint8)
    frame[10:90, 100:600] = 170
    return frame


def stamps():
    frame = scene()
    for x, y in ((468, 330), (612, 330), (757, 330), (468, 491), (612, 491)):
        frame[y:y + 7, x:x + 29] = 255
    return frame


def choices(*marked):
    frame = scene()
    frame[64:656, 251:1029] = 232
    frame[124:145, 483:797] = 62
    frame[172:195, 446:823] = 62
    for y in (301, 445):
        for x in (424, 568, 712, 856):
            frame[y - 54:y + 54, x - 54:x + 54] = (222, 232, 120)
    for x, color in ((403, (211, 233, 15)), (424, (173, 245, 235)), (445, (237, 181, 67))):
        frame[291:303, x - 5:x + 5] = color
    for x in marked:
        cv2.rectangle(frame, (x - 62, 239), (x + 62, 363), (125, 30, 235), 4)
        frame[552:612, 540:740] = (212, 209, 28)
    return frame


class ChallengeRewardTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.live = live = ChallengeLive.__new__(ChallengeLive)
        live.device, live.navigator = Mock(), Mock()
        live.reward = "crystal"
        live.navigator.threshold = .83
        live.navigator.templates = {"life_hud", "playing", "home", "live_failed"}
        self.home = scene()
        self.home[0, 0, 0] = 42
        live.navigator.match.side_effect = lambda f, key, *args: (float(
            key == "home" and f[0, 0, 0] == 42 or key == "life_hud" and f[0, 0, 0] == 43), None)
        live.life_guard = SimpleNamespace(hud_seen=True)
        live.screenshot, live.log, live.pause = Mock(), Mock(), Mock()
        live.date_update_notice = Mock(return_value=None)
        live.read_result = Mock(return_value=None)
        self.login = Mock()
        self.login.foreground.return_value = True
        live.settlement_login_service = Mock(return_value=self.login)
        self.texts = {
            (380, 181): "今週のチャレンジスタンプ",
            (477, 120): "今週のチャレンジスタンプ報酬",
            (440, 168): "受け取る報酬を１つ選んでください。",
            (407, 323): "×100",
            (540, 552): "決定",
        }
        live.ocr = Mock()
        live.ocr.read.side_effect = lambda f, box: Reading(self.texts.get(box[:2], ""), .99)
        self.report = {
            "phase": "settlement", "engine": "native",
            "playback": {"planned_actions": 4, "sent_actions": 4, "executed_actions": 4,
                         "release_confirmed": True, "release": {
                             "reset_executed": True, "release_proof": "current-reset-jlog-and-cleanup"}},
            "end_detection": {"input_and_release_complete": True, "confirmation_frames": 2,
                              "life_seen_during_playback": True},
        }
        self.rewards = ChallengeRewards(live, self.report, self.directory, live.reward)

    def handle(self, frame, *, current=None, ended=True, deadline=None):
        self.live.screenshot.return_value = frame.copy() if current is None else current
        return self.rewards.handle(frame, ended, time.monotonic() + 60 if deadline is None else deadline)

    def collect(self, *frames):
        self.report.pop("end_detection")
        self.report.pop("challenge_reward")
        self.live.screenshot.side_effect = [f.copy() for f in frames]
        self.live.collect(self.report, self.directory)
        self.assertTrue(self.report["returned_home"])
        self.assertTrue(self.report["performance_completed"])
        self.live.device.back.assert_not_called()
        return self.report["challenge_reward"]

    def test_day_six_only_dismisses_stamp_after_end_and_recheck(self):
        page = stamps()
        state = self.collect(page, page, page, self.home)
        self.live.navigator.tap.assert_called_once_with(832, 510, "推进挑战印章")
        self.assertEqual(self.live.screenshot.call_count, 4)
        self.assertEqual(state["stamp_taps"], 1)
        self.assertEqual(state["selection_requests"], 0)
        self.assertNotIn("judgements", self.report)

    def test_stamp_appears_during_back_wait_and_weekly_selection_follows(self):
        stamp, select, marked = stamps(), choices(), choices(424)
        state = self.collect(scene(), scene(), stamp, stamp, select, select, marked, marked, self.home)
        self.assertEqual(self.live.navigator.tap.call_args_list, [
            call(832, 510, "推进挑战印章"), call(424, 301, "选择挑战奖励钻石"),
            call(640, 582, "确认挑战奖励钻石")])
        self.assertEqual(state, dict(mode="crystal", stamp_taps=1, selection_requests=1, confirm_requests=1))
        self.assertEqual(self.live.read_result.call_count, 3)

    def test_manual_setting_waits_for_player_but_still_advances_stamp(self):
        self.live.reward = "manual"
        stamp, choice = stamps(), choices()
        state = self.collect(stamp, stamp, stamp, choice, choice, choice, self.home)
        self.assertTrue(state["manual_required"])
        self.assertEqual(state["mode"], "manual")
        self.assertEqual(state["selection_requests"], 0)
        self.live.log.assert_called_once()
        self.live.navigator.tap.assert_called_once_with(832, 510, "推进挑战印章")

    def test_choice_requires_matching_evidence(self):
        page = choices()
        self.assertEqual(self.rewards.inspect(page), ("select", (424, 301)))
        for key in ((477, 120), (440, 168), (407, 323)):
            with self.subTest(key=key), patch.dict(self.texts, {key: "×10"}):
                self.assertEqual(self.rewards.inspect(page), ("manual", None))
        page[291:303, 395:410] = 230
        self.assertEqual(self.rewards.inspect(page), ("manual", None))
        self.assertIsNone(self.rewards.inspect(scene()))
        self.assertIsNone(self.rewards.inspect(np.zeros_like(page)))
        self.assertIsNone(self.rewards.inspect(page[:700]))
        with patch.dict(self.texts, {(380, 181): "スタンプ"}):
            self.assertIsNone(self.rewards.inspect(stamps()))

    def test_chest_preview_is_not_a_claim_even_when_crystal_matches(self):
        page = choices()
        with patch.dict(self.texts, {(440, 168): "7個スタンプを集めると、以下の中から選択した報酬を1つ獲得でき"}):
            self.assertIsNone(self.rewards.inspect(page))
        self.live.navigator.tap.assert_not_called()

    def test_reordered_grid_finds_only_one_crystal_and_incomplete_grid_waits(self):
        page = choices()
        page[279:320, 534:602] = page[279:320, 390:458]
        with patch.dict(self.texts, {(551, 323): "×100"}):
            self.assertEqual(self.rewards.inspect(page), ("manual", None))
            page[279:320, 390:458] = (222, 232, 120)
            self.assertEqual(self.rewards.inspect(page), ("select", (568, 301)))
            page[380:510, 790:922] = 232
            self.assertEqual(self.rewards.inspect(page), ("manual", None))

    def test_local_preview_and_weekly_info_are_distinct_from_selection(self):
        root = Path(__file__).resolve().parents[1]
        probe = root / ".local/uu-start-probe"
        if not all((probe / name).is_file() for name in ("reward_preview.png", "stamp_info.png")):
            self.skipTest("无本机宝箱预览")
        from project_sekai.ocr import LineOcr
        self.live.ocr = LineOcr(root / "resource/models/song_title_ocr")
        page = cv2.imread(str(probe / "reward_preview.png"))
        grid = _reward_grid(page)
        self.assertEqual(len(grid), 8)
        self.assertEqual(grid[0], (456, 321))
        self.assertEqual([point for point in grid if _crystal(page, self.live.ocr, point)], [(456, 321)])
        self.assertIsNone(self.rewards.inspect(page))
        self.assertIsNone(self.rewards.inspect(cv2.imread(str(probe / "stamp_info.png"))))

    def test_never_confirms_other_items_or_unrelated_dialogs(self):
        self.assertEqual(self.rewards.inspect(choices(424)), ("manual", None))
        self.handle(choices())
        for page in (choices(568), choices(424, 568)):
            self.assertEqual(self.rewards.inspect(page), ("manual", None))
        with patch.dict(self.texts, {(540, 552): "キャンセル"}):
            self.assertEqual(self.rewards.inspect(choices(424)), ("manual", None))
        popup = scene()
        popup[200:520, 300:980] = 235
        with patch.dict(self.texts, {}, clear=True):
            self.assertTrue(self.handle(popup))
        self.assertTrue(self.rewards.state["manual_required"])
        self.handle(choices(424))
        self.live.navigator.tap.assert_called_once_with(424, 301, "选择挑战奖励钻石")

    def test_ends_only_and_drops_stale_or_unsafe_frames(self):
        self.handle(stamps(), ended=False)
        self.live.screenshot.assert_not_called()
        hud = choices()
        hud[0, 0, 0] = 43
        for other in (self.home, hud, stamps(), choices(568)):
            self.assertTrue(self.handle(choices(), current=other))
        for key, value in (("phase", "playing"), ("live_status", "failed"), ("cancelled", True),
                           ("playback_error", "error"), ("release_error", "error")):
            with self.subTest(key=key), patch.dict(self.report, {key: value}), self.assertRaises(RuntimeError):
                self.handle(stamps())
        for record, key in (("playback", "executed_actions"), ("playback", "release_confirmed"),
                            ("end_detection", "confirmation_frames"), ("end_detection", "life_seen_during_playback")):
            with patch.dict(self.report[record], {key: 0}), self.assertRaises(RuntimeError):
                self.handle(choices())
        self.live.navigator.tap.assert_not_called()

    def test_foreground_stop_and_deadline_are_checked_before_tap(self):
        for checks in ([False], [True, False]):
            self.login.foreground.side_effect = checks
            with self.assertRaises(RuntimeError):
                self.handle(choices())
        self.login.foreground.side_effect = None
        with self.assertRaises(TimeoutError):
            self.handle(choices(), deadline=0)
        self.login.check_stop.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.handle(choices())
        self.live.navigator.tap.assert_not_called()

    def test_no_repeat_on_slow_or_stuck_selection_and_confirm(self):
        self.handle(choices())
        self.handle(choices())
        self.handle(choices(424))
        self.handle(choices(424))
        self.rewards.last_request -= 4
        self.handle(choices(424))
        self.assertTrue(self.rewards.state["manual_required"])
        self.assertEqual(self.live.navigator.tap.call_count, 2)
        self.live.log.assert_called_once()

    def test_stamp_budget_and_disabled_diagnostics(self):
        self.live.full_performance_screenshots = True
        with patch("project_sekai.solo_live.enabled", return_value=False):
            self.handle(stamps())
            self.handle(stamps())
            with self.assertRaisesRegex(RuntimeError, "印章"):
                self.handle(stamps())
        self.assertFalse(list(self.directory.iterdir()))
        self.assertEqual(self.live.navigator.tap.call_count, 2)
