import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from agent import solo_live as agent
from project_sekai.challenge_live import ChallengeLive, TEAMS, daily_marker, selected_team
from project_sekai.navigator import Navigator
from project_sekai.ocr import LineOcr, Reading
from project_sekai.solo_live import SoloLive


ROOT = Path(__file__).resolve().parents[1]
ENTRY = "ChallengeChartLive"


def argument(values, task_id=43):
    return SimpleNamespace(task_detail=SimpleNamespace(task_id=task_id), custom_action_param=json.dumps(values))


class ChallengeConfigTests(unittest.TestCase):
    def setUp(self):
        self.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.config = agent.ProjectSekaiChallengeLiveConfig()
        self.action = agent.ProjectSekaiChallengeLive()
        self.interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        self.pipeline = json.loads((ROOT / "resource/pipeline/challenge_chart_live.json").read_text(encoding="utf-8"))
        self.addCleanup(agent._CHALLENGE_SETTINGS.clear)

    def configure(self, overrides):
        node = self.pipeline[ENTRY]["next"][0]
        for _ in range(7):
            if node == ENTRY + "Run":
                self.assertEqual(self.pipeline[node]["custom_action"], "ProjectSekaiChallengeLive")
                return
            config = {**self.pipeline[node], **overrides.get(node, {})}
            self.assertEqual(config["custom_action"], "ProjectSekaiChallengeLiveConfig")
            self.assertTrue(self.config.run(self.context, argument(config["custom_action_param"])))
            node, = config["next"]
        self.fail("挑战配置未进入执行节点")

    def test_team_submenus_reach_only_the_selected_character(self):
        tasks = self.interface["task"]
        task = tasks[[task["name"] for task in tasks].index("SoloChartLive") + 1]
        self.assertEqual(task["entry"], ENTRY)
        self.assertFalse(task["default_check"])
        self.assertEqual(task["option"], [ENTRY + key for key in ("Team", "SongMode", "Difficulty", "Reward")])
        options = self.interface["option"]
        teams = options[ENTRY + "Team"]["cases"]
        self.assertEqual([team["name"] for team in teams], list(TEAMS))
        self.assertEqual(sum(map(len, TEAMS.values())), 26)
        for team in teams:
            submenu, = team["option"]
            characters = options[submenu]["cases"]
            self.assertEqual([case["label"] for case in characters], list(TEAMS[team["name"]]))
            self.assertEqual(options[submenu]["default_case"], characters[0]["name"])
            for case in characters:
                self.configure({**team["pipeline_override"], **case["pipeline_override"]})
                self.assertEqual(agent._CHALLENGE_SETTINGS.pop(43), {
                    "team": team["name"], "character": case["label"], "difficulty": "easy", "song_mode": "current",
                    "reward": "crystal"})

    def test_specified_song_all_difficulties_and_saved_settings(self):
        options = self.interface["option"]
        modes = {case["name"]: case for case in options[ENTRY + "SongMode"]["cases"]}
        self.assertEqual(list(modes), ["Current", "Random", "Specified"])
        name, = modes["Specified"]["option"]
        name_override = json.loads(json.dumps(options[name]["pipeline_override"]).replace("{SongName}", "Tell Your World"))
        difficulties = options[ENTRY + "Difficulty"]["cases"]
        self.assertEqual([case["name"] for case in difficulties], ["EASY", "NORMAL", "HARD", "EXPERT", "MASTER", "APPEND"])
        for difficulty in difficulties:
            self.configure({**modes["Specified"]["pipeline_override"], **name_override, **difficulty["pipeline_override"]})
            selected = agent._CHALLENGE_SETTINGS[43]
            self.assertEqual(selected["song_name"], "Tell Your World")
            self.assertEqual(selected["difficulty"], difficulty["name"].lower())
        perf = SimpleNamespace(engine="native", touch_offset_ms=-51, use_calibration_profile=False,
                               play_failure_retry_count=7, bonus_consumption=5,
                               tap_feedback_enabled=True, tap_feedback_initial_step_ms=45)
        with patch.object(agent, "load_performance", return_value=perf), patch.object(agent, "visible_log"), \
                patch.object(agent, "create_workflow") as create, patch.object(agent, "attach_failure_summary") as attach:
            self.assertTrue(self.action.run(self.context, argument({})))
        self.assertEqual(create.call_args.kwargs["challenge"], {
            "team": "VirtualSinger", "character": "初音ミク", "reward": "crystal"})
        self.assertEqual(attach.call_args.args[-2:], ("challenge", 7))
        self.assertEqual(create.return_value.failure_retry_changed, attach.return_value.update)
        args, kwargs = create.return_value.run.call_args
        self.assertEqual(args, (1, "append", "specified", -51))
        self.assertEqual(kwargs["play_failure_retry_count"], 7)
        self.assertEqual(kwargs["recovery_mode"], "off")
        self.assertEqual(kwargs["bonus_consumption"], 0)
        self.assertEqual(kwargs["tap_feedback_initial_step_ms"], 45)
        self.assertEqual(kwargs["song_name"], "Tell Your World")
        self.assertNotIn(43, agent._CHALLENGE_SETTINGS)

    def test_daily_skip_continues_queue_before_calibration_and_song_lookup(self):
        self.configure({})
        agent._CHALLENGE_SETTINGS[43].update(song_mode="specified", song_name="已下架的歌曲")
        perf = SimpleNamespace(engine="native", use_calibration_profile=True)
        with patch.object(agent, "load_performance", return_value=perf), \
                patch.object(agent, "create_workflow") as create, patch.object(agent, "environment_signature") as env:
            create.return_value.check_daily.return_value = False
            self.assertTrue(self.action.run(self.context, argument({})))
        env.assert_not_called()
        create.return_value.run.assert_not_called()
        self.assertNotIn(43, agent._CHALLENGE_SETTINGS)

    def test_stop_during_daily_skip_never_continues_the_queue(self):
        self.configure({})
        def cancel():
            self.context.tasker.stopping = True
            return False
        with patch.object(agent, "load_performance", return_value=SimpleNamespace(play_failure_retry_count=0)), \
                patch.object(agent, "create_workflow") as create:
            create.return_value.check_daily.side_effect = cancel
            self.assertFalse(self.action.run(self.context, argument({})))
        create.return_value.run.assert_not_called()

    def test_invalid_stale_or_cancelled_selection_cannot_start(self):
        for invalid in ({"character": "初音ミク"}, {"count": 2}, {"team": "unknown"}, {"recovery_mode": "large"},
                        {"reward": "unknown"}):
            self.assertTrue(self.config.run(self.context, argument({"difficulty": "hard"})))
            self.assertTrue(self.config.run(self.context, argument({"team": "Nightcord"})))
            with patch("builtins.print"):
                self.assertFalse(self.config.run(self.context, argument(invalid)))
            self.assertNotIn(43, agent._CHALLENGE_SETTINGS)
        with patch.dict(agent._SETTINGS, {43: {"difficulty": "hard"}}):
            self.configure({})
            self.context.tasker.stopping = True
            self.assertFalse(self.action.run(self.context, argument({})))
            self.assertNotIn(43, agent._CHALLENGE_SETTINGS)
            self.assertEqual(agent._SETTINGS[43], {"difficulty": "hard"})


class ChallengeNavigationTests(unittest.TestCase):
    def test_ignored_challenge_button_rechecks_daily_and_retries_before_team_page(self):
        live = self.live
        live._character_page = Mock(side_effect=lambda _: live.team if live.navigator.tap.called else None)
        live._menu_status = Mock(return_value=True)
        live.screenshot.return_value = self.frame
        now = [0.]
        live.pause.side_effect = lambda t: now.__setitem__(0, now[0]+t)
        with patch("time.monotonic", side_effect=lambda: now[0]):
            self.assertEqual(live._wait_team()[0], live.team)
        self.assertGreaterEqual(live._menu_status.call_count, 2)
        live.navigator.tap.assert_called_once_with(756, 390, "挑战演出")

    def setUp(self):
        live = self.live = ChallengeLive.__new__(ChallengeLive)
        live.team, live.character, live.stage = "Nightcord", "宵崎奏", 21
        live.last_report = {}
        live.navigator, live.device, live.ocr = Mock(threshold=.83), Mock(), Mock()
        live.log, live.pause, live.stop_requested = Mock(), Mock(), lambda: False
        live.screenshot = Mock()
        live.navigator.match.side_effect = lambda frame, name, *rest: (float(name in {"live_menu", "auto_off"}), (0, 0))
        self.frame = np.full((720, 1280, 3), 125, np.uint8)

    def test_marker_absent_skips_without_claiming_a_play_or_using_bonus(self):
        live = self.live
        live.navigator.wait_stable_live_menu.return_value = live.screenshot.return_value = self.frame
        live.ocr.read.return_value = Reading("チャレンジライブ", .99)
        self.assertIs(daily_marker(self.frame), False)
        self.assertEqual(live.run(1, "easy", "current"), [])
        self.assertEqual(live.performed_rounds, 0)
        live.navigator.tap.assert_called_once_with(1194, 649, "主页 Live")
        self.assertEqual(live.navigator.return_to_home.call_count, 2)
        self.assertIn("跳过", live.log.call_args.args[0])

    def test_retry_ignores_stale_daily_check_and_reads_new_menu_before_another_entry(self):
        live = self.live
        live._daily_ready = True
        live.navigator.wait_stable_live_menu.return_value = live.screenshot.return_value = self.frame
        live.ocr.read.return_value = Reading("チャレンジライブ", .99)
        self.assertFalse(live.prepare_retry())
        live.navigator.tap.assert_called_once_with(1194, 649, "主页 Live")
        self.assertEqual(live.navigator.return_to_home.call_count, 2)
        self.assertFalse(live._daily_ready)
        self.frame[343:368, 886:911] = (143, 90, 250)
        self.assertTrue(live.prepare_retry())
        self.assertEqual(live.navigator.wait_stable_live_menu.call_count, 2)
        self.assertEqual(live.screenshot.call_count, 2)
        self.assertEqual(live.navigator.tap.call_args.args, (756, 390, "挑战演出"))

    def test_changing_daily_marker_or_menu_conflict_never_enters(self):
        live = self.live
        marker = self.frame.copy()
        marker[343:368, 886:911] = (143, 90, 250)
        live.navigator.wait_stable_live_menu.return_value = marker
        live.screenshot.return_value = self.frame
        live.ocr.read.return_value = Reading("チャレンジライブ", .99)
        self.assertFalse(live.enter_challenge())
        self.assertEqual(live.screenshot.call_count, 2)
        live.navigator.tap.assert_called_once()
        live.navigator.match.side_effect = lambda *args: (1., (0, 0))
        with self.assertRaisesRegex(RuntimeError, "入口"):
            live._menu_status(marker)

    def test_unstable_badge_waits_for_consistent_positive_frames_and_rechecks_before_tap(self):
        live = self.live
        marker = self.frame.copy()
        marker[343:368, 886:911] = (143, 90, 250)
        live.navigator.wait_stable_live_menu.return_value = self.frame
        live.screenshot.side_effect = [marker, marker, marker, self.frame, self.frame]
        live.ocr.read.return_value = Reading("チャレンジライブ", .99)
        self.assertTrue(live.check_daily())
        self.assertFalse(live.enter_challenge())
        self.assertEqual(live.screenshot.call_count, 5)
        live.navigator.tap.assert_called_once_with(1194, 649, "主页 Live")

    def test_brief_ocr_loss_and_menu_transition_do_not_open_challenge_twice(self):
        live = self.live
        marker = self.frame.copy()
        marker[343:368, 886:911] = (143, 90, 250)
        live.navigator.wait_stable_live_menu.return_value = marker
        live.screenshot.side_effect = [np.zeros_like(marker), marker, marker, marker, marker]
        live.ocr.read.side_effect = [Reading("", .1)] + [Reading("チャレンジライブ", .99)] * 4
        self.assertTrue(live.check_daily())
        self.assertTrue(live.enter_challenge())
        self.assertEqual([c.args[:2] for c in live.navigator.tap.call_args_list], [(1194, 649), (756, 390)])

    def test_unreadable_badge_on_confirmed_menu_skips_after_bounded_retries(self):
        live = self.live
        self.frame[343:351, 886:911] = (143, 90, 250)
        live.navigator.wait_stable_live_menu.return_value = live.screenshot.return_value = self.frame
        live.ocr.read.return_value = Reading("チャレンジライブ", .99)
        self.assertFalse(live.check_daily())
        self.assertEqual(live.screenshot.call_count, 5)
        self.assertIn("无法确定", live.log.call_args.args[0])
        live.navigator.tap.assert_called_once_with(1194, 649, "主页 Live")

    def test_unsafe_last_frame_does_not_tap_or_send_back_to_a_live(self):
        live = self.live
        live.navigator.wait_stable_live_menu.return_value = self.frame
        live.screenshot.return_value = np.zeros_like(self.frame)
        live.ocr.read.return_value = Reading("チャレンジライブ", .99)
        with self.assertRaisesRegex(RuntimeError, "未确认 LIVE"):
            live.enter_challenge()
        live.navigator.return_to_home.assert_called_once()
        live.navigator.tap.assert_called_once_with(1194, 649, "主页 Live")

    def test_exhausted_entry_retries_skip_only_if_still_on_confirmed_home(self):
        live = self.live
        live.navigator.wait_stable_live_menu.side_effect = TimeoutError()
        self.assertFalse(live.check_daily())
        live.navigator.return_to_home.assert_called_with(max_backs=0)
        live.navigator.return_to_home.side_effect = [None, RuntimeError("未知页面")]
        with self.assertRaisesRegex(RuntimeError, "未知页面"):
            live.check_daily()
        live.navigator.return_to_home.assert_called_with(max_backs=0)

    def test_refuse_extra_rounds_consumption_invalid_retry_and_bad_song_before_input(self):
        live = self.live
        for count, options in [(2, {}), (1, {"bonus_consumption": 1}), (1, {"recovery_mode": "small"}),
                               (1, {"play_failure_retry_count": 100}), (1, {"play_failure_retry_count": True})]:
            with self.assertRaises(ValueError):
                live.run(count, "easy", "current", **options)
        live.repository = SimpleNamespace(songs={})
        with self.assertRaises(ValueError):
            live.run(1, "easy", "specified", song_name="missing")
        live.navigator.tap.assert_not_called()
        live.device.preflight.assert_not_called()

    def test_team_change_rechecks_name_and_stage_before_character_tap(self):
        live = self.live
        live._wait_team = Mock(side_effect=[("VirtualSinger", self.frame), ("Nightcord", self.frame)])
        live._character_page = Mock(return_value="Nightcord")
        live._card = Mock(side_effect=[(312, 21), (312, 22)])
        with self.assertRaisesRegex(RuntimeError, "发生变化"):
            live.open_song_select()
        live.navigator.tap.assert_called_once_with(80, 576, "切换挑战队伍")
        live.navigator.wait.assert_not_called()

    def test_ambiguous_group_locked_member_and_wrong_name_rejected(self):
        self.frame[108:164, 14:154] = (219, 230, 111)
        self.assertEqual(selected_team(self.frame), "VirtualSinger")
        self.frame[548:604, 14:154] = (219, 230, 111)
        self.assertIsNone(selected_team(self.frame))
        for name, reason in [("宵崎奏", "解锁"), ("暁山瑞希", "拒绝改选")]:
            self.live.ocr.read.return_value = Reading(name, .99)
            with self.assertRaisesRegex(RuntimeError, reason):
                self.live._card(self.frame)
        self.live.navigator.tap.assert_not_called()

    def test_preparation_stage_mismatch_and_song_change_block_start(self):
        live = self.live
        live.screenshot.return_value = self.frame
        live.ocr.read.side_effect = [Reading("チャレンジステージ", .99), Reading("STAGE", .99), Reading("22", .99)]
        with self.assertRaisesRegex(RuntimeError, "STAGE"):
            live.wait_preparation()
        live.wait_preparation = Mock(return_value=self.frame)
        live.ocr.read.side_effect = [Reading("軽量", .99)]
        live.matcher = Mock()
        live.matcher.match.return_value.song_id = 2
        with self.assertRaisesRegex(RuntimeError, "歌曲发生变化"):
            live.confirm_ready(SimpleNamespace(difficulty="master", song_id=1))
        live.navigator.tap.assert_not_called()

    def test_preparation_disables_auto_and_never_opens_bonus(self):
        live = self.live
        live.wait_preparation = Mock(return_value=self.frame)
        live._auto_state = Mock(side_effect=[True, False])
        live.ocr.read.return_value = Reading("軽量", .99)
        report = {}
        live.prepare_round(report, None, {}, 0, "off", 1)
        self.assertEqual(report["bonus"]["availability"], "not_applicable")
        self.assertEqual(live.navigator.tap.call_args.args[:2], (620, 667))
        live.navigator.tap.assert_called_once()

    def test_one_round_uses_shared_start_play_and_settlement(self):
        live = self.live
        live.enter_challenge = Mock(return_value=True)
        live.confirm_ready = Mock()
        identity = SimpleNamespace(song_id=1, difficulty="easy", to_dict=lambda: {"song_id": 1})
        live.select = Mock(return_value=(identity, self.frame))
        live.repository = Mock()
        live.repository.songs = {1: {"charts": {"easy": {"music_id": 1, "difficulty": "easy",
            "sha256": "hash", "path": "chart.sus", "total_note_count": 1}}}}
        live.wait_preparation = Mock(return_value=self.frame)
        live.ocr.read.return_value = Reading("軽量", .99)
        live.play, live.collect = Mock(), Mock(side_effect=lambda report, directory: report.update(completed=True))
        live.prepare_task_bonus, live.ensure_bonus_available = Mock(), Mock()

        def start(*args, ready_action, **kwargs):
            ready_action()
            return 10.

        with tempfile.TemporaryDirectory() as tmp, patch.object(SoloLive, "start", side_effect=start), \
                patch("project_sekai.solo_live.parse_sus", return_value=SimpleNamespace(duration=1)), \
                patch("project_sekai.solo_live.compile_touches", return_value=[]):
            live.report_root = Path(tmp)
            reports = live.run(1, "easy", "current")
        self.assertEqual(len(reports), 1)
        self.assertEqual(live.performed_rounds, 1)
        live.navigator.tap.assert_called_once_with(1013, 563, "开始挑战演出")
        live.confirm_ready.assert_called_once_with(identity)
        live.prepare_task_bonus.assert_not_called()
        live.ensure_bonus_available.assert_not_called()
        live.play.assert_called_once()
        live.collect.assert_called_once()


class ChallengeCaptures(unittest.TestCase):
    def test_local_team_and_preparation_captures(self):
        folder = ROOT / ".local/challenge-probe"
        if not all((folder / (name + ".png")).exists() for name in
                   ("challenge", "group1", "group2", "group3", "group4", "group5", "live", "preparation")):
            self.skipTest("本机挑战演出帧未采集")
        live = ChallengeLive.__new__(ChallengeLive)
        live.ocr = LineOcr(ROOT / "resource/models/song_title_ocr")
        live.navigator = Navigator(None, ROOT / ".local/config.json")
        self.assertTrue(live._menu_status(cv2.imread(str(folder / "live.png"))))
        for index, (team, names) in enumerate(TEAMS.items()):
            frame = cv2.imread(str(folder / ("challenge.png" if not index else f"group{index}.png")))
            self.assertEqual(live._character_page(frame), team)
            live.team = team
            for name in names:
                live.character = name
                self.assertGreater(live._card(frame)[1], 0)
        live.stage = 28
        live.screenshot = Mock(return_value=cv2.imread(str(folder / "preparation.png")))
        self.assertFalse(live._auto_state(live.wait_preparation()))


if __name__ == "__main__":
    unittest.main()
