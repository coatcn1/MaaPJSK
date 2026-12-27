import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent import uu_game_start as agent
from project_sekai.game_login import GameLogin
from project_sekai.ocr import Reading
from project_sekai.uu_game_start import GAME, UU, UuGameStart, UuPages, focused_app


ROOT = Path(__file__).resolve().parents[1]
MAIN = "MainActivity"
DETAIL = "BoostDetailActivity2"
TITLE = "世界计划 彩色舞台! feat. 初音未来"


def local_games():
    frame = np.full((720, 1280, 3), 235, np.uint8)
    for y in (156, 306, 456):
        frame[y:y + 132, 214:1066] = 255
    return frame


def active_game():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[621:696, 646:1256] = (176, 181, 40)
    return frame


class UuPageTests(unittest.TestCase):
    def setUp(self):
        self.labels = {
            (32, 65): "本地游戏", (339, 183): "其他游戏", (339, 333): TITLE, (339, 483): TITLE,
            (345, 380): "国服", (345, 530): "日服", (936, 202): "加速", (936, 352): "加速",
            (936, 502): "加速", (145, 157): TITLE, (234, 196): "00:05:01",
            (276, 640): "停止加速", (896, 640): "打开游戏",
        }
        ocr = Mock()
        ocr.read.side_effect = lambda frame, box: Reading(self.labels.get(box[:2], ""), .98)
        self.pages = UuPages(ocr)

    def test_game_name_region_and_button_must_be_in_same_row(self):
        frame = local_games()
        self.assertEqual(self.pages.inspect(MAIN, frame), ("boost", 988, 521))
        with patch.dict(self.labels, {(345, 380): "日服"}), self.assertRaises(RuntimeError):
            self.pages.inspect(MAIN, frame)
        with patch.dict(self.labels, {(936, 202): "加速中"}), self.assertRaises(RuntimeError):
            self.pages.inspect(MAIN, frame)
        for key, text in [((936, 502), "立即购买"), ((32, 65), "推荐游戏")]:
            with patch.dict(self.labels, {key: text}):
                self.assertIsNone(self.pages.inspect(MAIN, frame))
        with patch.dict(self.labels, {(339, 483): "世界计划"}):
            self.assertEqual(self.pages.inspect(MAIN, frame)[0], "scroll")
        self.assertIsNone(self.pages.inspect("LoginActivity", frame))
        self.assertIsNone(self.pages.inspect(MAIN, frame[:500]))

    def test_running_timer_title_and_open_button_required(self):
        frame = active_game()
        self.assertEqual(self.pages.inspect(DETAIL, frame), ("open", 951, 659))
        for key, value in [((145, 157), "其他游戏"), ((234, 196), "00:82:11"),
                           ((276, 640), "正在加速"), ((896, 640), "开通会员")]:
            with self.subTest(key=key), patch.dict(self.labels, {key: value}):
                self.assertIsNone(self.pages.inspect(DETAIL, frame))
        self.assertIsNone(self.pages.inspect(DETAIL, frame * 0))

    def test_shorter_wifi_label_moves_timer_but_still_requires_full_hours(self):
        frame = active_game()
        self.labels[(234, 196)] = "41:35"
        for text in ("41:35", "07:65:35", "连接中"):
            self.labels[(210, 195)] = text
            self.assertIsNone(self.pages.inspect(DETAIL, frame))
        self.labels[(210, 195)] = "07:41:35"
        self.assertEqual(self.pages.inspect(DETAIL, frame), ("open", 951, 659))
        self.labels[(896, 640)] = "登录"
        self.assertIsNone(self.pages.inspect(DETAIL, frame))

    def test_active_row_needs_both_timer_and_status(self):
        with patch.dict(self.labels, {(936, 502): "00:10:09", (396, 528): "正在加速..."}):
            self.assertEqual(self.pages.inspect(MAIN, local_games()), ("resume", 988, 521))
            self.labels[(396, 528)] = "正在连接"
            self.assertIsNone(self.pages.inspect(MAIN, local_games()))

    def test_local_uu_captures_when_present(self):
        import cv2
        from project_sekai.ocr import LineOcr
        root = ROOT / ".local/uu-start-probe"
        checks = [
            ("uu1", MAIN, ("boost", 988, 221)), ("uu_list_active", MAIN, ("resume", 988, 221)),
            ("uu2", DETAIL, ("open", 951, 659)), ("uu_return", DETAIL, ("open", 951, 659)),
            ("home_game", MAIN, None), ("reward_preview", DETAIL, None),
        ]
        if not all((root / f"{name}.png").is_file() for name, _, _ in checks):
            self.skipTest("无本机 UU 画面")
        pages = UuPages(LineOcr(ROOT / "resource/models/song_title_ocr"))
        for name, activity, expected in checks:
            with self.subTest(name=name):
                self.assertEqual(pages.inspect(activity, cv2.imread(str(root / f"{name}.png"))), expected)

    def test_focus_only_uses_the_active_window(self):
        self.assertEqual(focused_app("mCurrentFocus=Window{d1 u0 com.netease.uu/com.netease.uu.boost.MainActivity}"),
                         (UU, MAIN))
        self.assertEqual(focused_app("mCurrentFocus=null\nWindow com.netease.uu/.MainActivity"), ("", ""))
        self.assertNotEqual(focused_app("mCurrentFocus=com.netease.uux/.MainActivity")[0], UU)


class StartTests(unittest.TestCase):
    def setUp(self):
        self.clock = 0.
        self.package, self.activity = "app.lawnchair", "Launcher"
        self.device = device = Mock()
        device.checked_shell.side_effect = self.shell
        device.tap.side_effect = self.tap
        self.login = GameLogin(device, Mock(), ROOT, clock=lambda: self.clock,
                               sleeper=self.advance, log_message=Mock(), ocr=Mock())
        self.login.run = Mock(return_value={"completed": True, "phase": "home_confirmed"})
        self.workflow = UuGameStart(self.login)
        self.workflow.pages.inspect = Mock(side_effect=lambda activity, frame:
                                           ("boost", 988, 221) if activity == MAIN else ("open", 951, 659))

    def advance(self, seconds):
        self.clock += seconds

    def shell(self, command):
        if command == "dumpsys window":
            return f"mCurrentFocus=Window{{e3 u0 {self.package}/.{self.activity}}}"
        if command.startswith("pm path "):
            return "package:/data/app/base.apk"
        if command == "wm density":
            return "Physical density: 240"
        if command == "monkey -p com.netease.uu -c android.intent.category.LAUNCHER 1":
            self.package, self.activity = UU, MAIN
            return "Events injected: 1"
        raise AssertionError(command)

    def tap(self, x, y):
        if (x, y) == (988, 221):
            self.activity = DETAIL
        elif (x, y) == (951, 659):
            self.package, self.activity = GAME, "UnityPlayerActivity"
        else:
            self.fail(f"意外点击 {(x, y)}")

    def test_start_from_launcher_waits_for_real_home(self):
        self.assertTrue(self.workflow.run()["completed"])
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(988, 221), (951, 659)])
        self.login.run.assert_called_once_with(wait_for_home=True)
        self.device.back.assert_not_called()

    def test_already_boosted_only_opens_game(self):
        self.package, self.activity = UU, DETAIL
        self.workflow.run()
        self.device.tap.assert_called_once_with(951, 659)

    def test_changed_target_on_second_observation_discards_stale_click(self):
        self.workflow.pages.inspect.side_effect = [("boost", 988, 221), None, ("open", 951, 659), ("open", 951, 659)]
        self.workflow.run()
        self.device.tap.assert_called_once_with(951, 659)

    def test_no_repeated_boost_or_open_when_page_stalls(self):
        for activity in (MAIN, DETAIL):
            self.package, self.activity = UU, activity
            self.device.tap.reset_mock()
            self.device.tap.side_effect = None
            with self.assertRaises(TimeoutError):
                self.workflow.run()
            self.assertEqual(self.device.tap.call_count, 1)
            self.login.run.assert_not_called()

    def test_unchanged_game_list_stops_at_end(self):
        self.workflow.pages.inspect.side_effect = None
        self.workflow.pages.inspect.return_value = ("scroll", (("其他游戏", 306),), None)
        with self.assertRaisesRegex(RuntimeError, "未找到"):
            self.workflow.run()
        self.device.swipe.assert_called_once()
        self.device.tap.assert_not_called()

    def test_no_switch_during_live_or_unknown_page(self):
        self.package = GAME
        self.login.matches = Mock(return_value=True)
        with self.assertRaisesRegex(RuntimeError, "游戏主页"):
            self.workflow.run()
        self.assertFalse(any(call.args[0].startswith("monkey") for call in self.device.checked_shell.call_args_list))
        self.device.tap.assert_not_called()

    def test_interruption_and_permission_dialog_prevent_taps(self):
        self.login.stop_requested = lambda: self.clock > .2
        with self.assertRaises(InterruptedError):
            self.workflow.run()
        self.login.stop_requested = lambda: False
        self.package = "com.android.vpndialogs"
        with patch.object(self.workflow, "check_start"), self.assertRaises(TimeoutError):
            self.workflow.run()
        self.device.tap.assert_not_called()
        self.login.run.assert_not_called()

    def test_app_not_installed_never_launches_or_taps(self):
        self.device.checked_shell.side_effect = ["Physical density: 240", ""]
        with self.assertRaisesRegex(RuntimeError, "安装"):
            self.workflow.run()
        self.device.tap.assert_not_called()


class UuAgentTests(unittest.TestCase):
    def test_first_optional_entry_and_registered_pipeline(self):
        task = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))["task"][0]
        self.assertFalse(task["default_check"])
        self.assertEqual(task["entry"], "UuGameStart")
        pipeline = json.loads((ROOT / "resource/pipeline/uu_game_start.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline[task["entry"]]["custom_action"], "ProjectSekaiUuGameStart")
        self.assertIn("import uu_game_start", (ROOT / "agent/server.py").read_text(encoding="utf-8"))
        launcher = (ROOT / "scripts/launch-mfa.ps1").read_text(encoding="utf-8-sig")
        self.assertIn(r"agent\uu_game_start.py", launcher)

    def test_incomplete_login_or_cancellation_is_not_success(self):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        action = agent.ProjectSekaiUuGameStart()
        with patch.object(agent, "load_policy"), patch.object(agent, "create_workflow") as create:
            for phase in ("already_running", "home_confirmed"):
                create.return_value.run.return_value = {"phase": phase, "completed": True}
                self.assertEqual(action.run(context, None), phase == "home_confirmed")
            context.tasker.stopping = True
            self.assertFalse(action.run(context, None))
            self.assertEqual(create.call_count, 2)
