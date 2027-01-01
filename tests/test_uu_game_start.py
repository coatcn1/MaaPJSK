import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent import uu_game_start as agent
from project_sekai.device import DeviceReadError
from project_sekai.game_login import GameLogin
from project_sekai.ocr import Reading
from project_sekai.uu_game_start import GAME, UU, UuGameStart, UuPages, focused_app, uu_acceleration_running


ROOT = Path(__file__).resolve().parents[1]
MAIN = "MainActivity"
DETAIL = "BoostDetailActivity2"
TITLE = "世界计划 彩色舞台! feat. 初音未来"
SERVICE = """* ServiceRecord{abc u0 com.netease.uu/.vpn.UUVpnService3}
    isForeground=true foregroundId=11 foregroundNoti=Notification(channel=accelerate flags=0x62)
    startRequested=true delayedStop=false
"""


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
    def test_active_vpn_service_must_own_the_acceleration_notification(self):
        self.assertTrue(uu_acceleration_running(SERVICE))
        self.assertTrue(uu_acceleration_running(SERVICE.replace("/.vpn", "/com.netease.uu.vpn")))
        for invalid in ("", SERVICE.replace("true", "false"), SERVICE.replace("accelerate", "other"),
                        SERVICE.replace("accelerate", "accelerate-other"),
                        SERVICE.replace("isForeground=true", "isForeground=false"),
                        SERVICE.replace("startRequested=true", "startRequested=false"),
                        SERVICE.replace("com.netease.uu/", "com.netease.uu.copy/"),
                        SERVICE.replace("UUVpnService3", "OtherService"),
                        SERVICE.replace("isForeground", "* ServiceRecord{x u0 other/.Service}\n isForeground")):
            with self.subTest(invalid=invalid):
                self.assertFalse(uu_acceleration_running(invalid))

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
        self.service = ""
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
        if command == "dumpsys activity services com.netease.uu":
            return self.service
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
        self.login.run.assert_called_once_with(wait_for_home=True, uu_start=self.workflow)
        self.device.back.assert_not_called()

    def interrupted_start(self, directory, *, reason="stop com.google.android.gms due to installPackageLI",
                          exit_pid=4419, running=False, lost_ack=False, stuck=False):
        self.clock = 0.
        self.device.reset_mock()
        self.package, self.activity, self.service = UU, DETAIL, SERVICE
        self.launches = 0
        self.login = GameLogin(self.device, SimpleNamespace(templates={"home": None}), directory,
                               startup=True, clock=lambda: self.clock, sleeper=self.advance, log_message=Mock())
        self.login.popup = Mock(return_value=None)
        self.login.known_tips = Mock(return_value=False)
        self.login.matches = lambda frame, name: name == "home" and self.launches and not stuck
        self.workflow = UuGameStart(self.login)
        self.workflow.pages.inspect = Mock(return_value=("open", 951, 659))
        self.device.screenshot.return_value = active_game()

        def shell(command):
            if self.clock >= 16 and not self.launches:
                self.package, self.activity = UU, DETAIL
            if command == "pidof com.sega.pjsekai":
                return "4419"
            if command.startswith("pidof "):
                return "0" if running else "1"
            if command.startswith("dumpsys activity exit-info "):
                return (f"ApplicationExitInfo #0:\n  pid=5118\n  process=com.android.webview\n"
                        f"  description=stop com.google.android.gms due to installPackageLI\n"
                        f"ApplicationExitInfo #1:\n  pid={exit_pid}\n  process={GAME}\n"
                        f"  reason=10 (USER REQUESTED)\n  description={reason}\n")
            if command == "monkey -p com.sega.pjsekai -c android.intent.category.LAUNCHER 1":
                self.launches += 1
                if not stuck:
                    self.package, self.activity = GAME, "UnityPlayerActivity"
                if lost_ack:
                    raise DeviceReadError("启动回执丢失")
                return "Events injected: 1"
            return self.shell(command)

        self.device.shell.side_effect = self.device.checked_shell.side_effect = shell

    def test_android_update_killed_this_launch_returns_to_verified_uu_then_home(self):
        for lost_ack in (False, True):
            with self.subTest(lost_ack=lost_ack), tempfile.TemporaryDirectory() as directory:
                self.interrupted_start(directory, lost_ack=lost_ack)
                report = self.workflow.run()
                self.assertEqual((report["phase"], report["restart_requests"]), ("home_confirmed", 1))
                self.assertEqual(self.launches, 1)
                self.device.tap.assert_called_once_with(951, 659)
                self.device.preflight.assert_called_once()
                self.assertLess(self.clock, 25)

    def test_verified_system_exit_allows_one_full_cold_login_without_repeating_uu(self):
        with tempfile.TemporaryDirectory() as directory:
            self.interrupted_start(directory)
            self.login.matches = lambda _, name: name == "home" and self.launches and self.clock >= 70.
            report = self.workflow.run()
            self.assertEqual((report["phase"], report["restart_requests"]), ("home_confirmed", 1))
            self.assertEqual(self.launches, 1)
            self.assertLess(self.clock, 77.)
            self.device.tap.assert_called_once_with(951, 659)

    def test_background_without_matching_exit_and_uu_proof_never_starts_again(self):
        for case, options in (("manual", {"reason": "remove task"}), ("stale", {"exit_pid": 99}),
                              ("alive", {"running": True}), ("vpn", {}), ("changed", {})):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                self.interrupted_start(directory, **options)
                if case == "vpn":
                    self.service = ""
                if case == "changed":
                    self.workflow.pages.inspect.side_effect = lambda *_: (
                        ("open", 951, 659) if self.workflow.pages.inspect.call_count <= 3 else None)
                with self.assertRaises(TimeoutError):
                    self.workflow.run()
                self.assertEqual(self.launches, 0)
                self.assertLess(self.clock, 61.)
                self.device.tap.assert_called_once_with(951, 659)

    def test_update_relaunch_cannot_loop_on_missing_ack_or_bypass_cancellation(self):
        for stop in (False, True):
            with self.subTest(stop=stop), tempfile.TemporaryDirectory() as directory:
                self.interrupted_start(directory, lost_ack=True, stuck=True)
                self.login.stop_requested = lambda: stop and self.workflow.pages.inspect.call_count >= 4
                with self.assertRaises(InterruptedError if stop else TimeoutError):
                    self.workflow.run()
                self.assertEqual(self.launches, 0 if stop else 1)
                if not stop:
                    self.assertLess(self.clock, 78.)
                self.device.tap.assert_called_once_with(951, 659)

    def test_unavailable_process_probe_does_not_block_a_normal_uu_login(self):
        with tempfile.TemporaryDirectory() as directory:
            self.interrupted_start(directory)
            shell = self.device.shell.side_effect

            def unavailable(command):
                if command.startswith("pidof "):
                    raise DeviceReadError("无法查询进程")
                return shell(command)

            self.device.shell.side_effect = self.device.checked_shell.side_effect = unavailable
            self.login.matches = lambda _, name: name == "home"
            self.assertEqual(self.workflow.run()["phase"], "home_confirmed")
            self.assertEqual(self.launches, 0)
            self.device.tap.assert_called_once_with(951, 659)

    def test_already_boosted_only_opens_game(self):
        self.package, self.activity = UU, DETAIL
        self.workflow.run()
        self.device.tap.assert_called_once_with(951, 659)

    def test_game_with_active_acceleration_only_checks_login_and_home(self):
        self.package, self.activity, self.service = GAME, "UnityPlayerActivity", SERVICE
        self.login.matches = Mock(side_effect=lambda frame, name: name == "home")
        self.login.popup = Mock(return_value=None)
        self.assertEqual(self.workflow.run()["phase"], "home_confirmed")
        self.login.run.assert_called_once_with(wait_for_home=True)
        self.assertFalse(any(c.args[0].startswith("monkey") for c in self.device.checked_shell.call_args_list))
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()

    def test_active_uu_never_takes_over_live_or_obscures_login_failure(self):
        self.package, self.activity, self.service = GAME, "UnityPlayerActivity", SERVICE
        self.login.matches = Mock(side_effect=lambda frame, name: name == "life_hud")
        self.login.popup = Mock(return_value=None)
        with self.assertRaisesRegex(RuntimeError, "演奏"):
            self.workflow.run()
        self.login.run.assert_not_called()
        self.login.matches.side_effect = lambda frame, name: name == "home"
        self.login.run.side_effect = TimeoutError("没有回到主页")
        with self.assertRaises(TimeoutError):
            self.workflow.run()
        self.device.tap.assert_not_called()

    def test_active_service_stalled_live_menu_uses_home_recovery_without_repeating_boost(self):
        self.package, self.activity, self.service = GAME, "UnityPlayerActivity", SERVICE
        self.workflow._live_menu = Mock(return_value=True)
        self.login.playing = Mock(return_value=False)
        self.login.popup = Mock(return_value=None)
        self.login.matches = Mock(return_value=False)
        self.login.navigator.templates = {}
        self.device.screenshot.return_value = np.full((720, 1280, 3), 100, np.uint8)
        self.assertTrue(self.workflow.run()["completed"])
        self.login.run.assert_called_once_with(return_home=True)
        self.assertEqual(self.device.checked_back.call_count, 2)
        self.device.tap.assert_not_called()

    def test_live_menu_requires_a_fresh_confirmation_before_return(self):
        self.package, self.activity, self.service = GAME, "UnityPlayerActivity", SERVICE
        menu = np.full((720, 1280, 3), 70, np.uint8)
        home = menu.copy()
        self.login.navigator.templates = {}
        self.login.popup = Mock(return_value=None)
        self.login.matches = Mock(side_effect=lambda frame, name:
                                  (frame is menu and name == "live_menu") or (frame is home and name == "home"))
        self.device.screenshot.side_effect = [menu, home, home]
        self.assertTrue(self.workflow.run()["completed"])
        self.device.checked_back.assert_not_called()
        self.device.screenshot.side_effect = [np.zeros_like(menu), menu, menu, home]
        self.assertTrue(self.workflow.run()["completed"])
        self.device.checked_back.assert_called_once()
        self.device.tap.assert_not_called()

    def test_initial_focus_and_boost_can_become_ready_during_game_transition(self):
        self.package, self.activity = GAME, "UnityPlayerActivity"
        self.login.navigator.templates = {}
        unknown = np.zeros((720, 1280, 3), np.uint8)
        home = unknown.copy()
        self.device.screenshot.side_effect = [unknown, home]
        self.login.matches = Mock(side_effect=lambda frame, name: frame is home and name == "home")
        self.login.known_notice = Mock(return_value=False)
        self.workflow.acceleration_active = Mock(side_effect=[False, True])
        focus = self.package, self.activity
        self.workflow.focus = Mock(side_effect=[("", ""), focus, focus, focus, focus])
        self.assertTrue(self.workflow.run()["completed"])
        self.assertGreaterEqual(self.clock, .8)
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()
        self.assertFalse(any(c.args[0].startswith("monkey") for c in self.device.checked_shell.call_args_list))

    def test_transient_unidentified_game_frame_waits_before_opening_uu(self):
        self.package, self.activity = GAME, "UnityPlayerActivity"
        unknown = np.full((720, 1280, 3), 70, np.uint8)
        home = unknown.copy()
        self.login.navigator.templates = {}
        self.login.matches = Mock(side_effect=lambda frame, name: frame is home and name == "home")
        self.login.known_notice = Mock(return_value=False)
        self.device.screenshot.side_effect = [unknown, unknown, home] + ["uu"] * 4
        self.assertTrue(self.workflow.run()["completed"])
        self.assertGreaterEqual(self.clock, .8)
        self.device.checked_back.assert_not_called()
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(988, 221), (951, 659)])

    def test_persistent_unknown_game_page_does_not_switch_or_send_back(self):
        self.package, self.activity = GAME, "UnityPlayerActivity"
        self.login.navigator.templates = {}
        self.login.known_notice = Mock(return_value=False)
        self.device.screenshot.return_value = np.zeros((720, 1280, 3), np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            self.login.report_root = Path(directory) / "game-login-runs"
            with self.assertRaisesRegex(TimeoutError, "多次复查"):
                self.workflow.run()
            self.assertEqual(len(list(Path(directory).glob("uu-game-start-runs/*/last-frame.png"))), 1)
        self.assertGreaterEqual(self.clock, 12.)
        self.login.run.assert_not_called()
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()
        self.assertFalse(any(c.args[0].startswith("monkey") for c in self.device.checked_shell.call_args_list))

    def test_reward_left_on_screen_is_cleared_before_rechecking_uu(self):
        self.package, self.activity = GAME, "UnityPlayerActivity"
        self.login.matches = Mock(side_effect=lambda frame, name: frame == "home" and name == "home")
        self.login.popup = Mock(return_value=object())
        self.device.screenshot.side_effect = ["reward", "home"] + ["uu"] * 4
        self.assertTrue(self.workflow.run()["completed"])
        self.assertEqual(self.login.run.call_count, 2)
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(988, 221), (951, 659)])

    def test_login_recovery_cannot_switch_away_from_live(self):
        self.package, self.activity = GAME, "UnityPlayerActivity"
        self.login.matches = Mock(side_effect=lambda frame, name: frame == "hud" and name == "playing")
        self.login.popup = Mock(return_value=object())
        self.device.screenshot.side_effect = ["reward", "hud"]
        with self.assertRaisesRegex(RuntimeError, "游戏主页"):
            self.workflow.run()
        self.device.tap.assert_not_called()
        self.assertFalse(any(c.args[0].startswith("monkey") for c in self.device.checked_shell.call_args_list))

    def test_uu_temporary_read_failure_does_not_reissue_boost_or_open(self):
        self.device.screenshot.side_effect = [DeviceReadError(), "uu", "uu", DeviceReadError(), "uu", "uu"]
        self.assertTrue(self.workflow.run()["completed"])
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(988, 221), (951, 659)])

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
        with patch.object(self.workflow, "check_start", return_value=None), self.assertRaises(TimeoutError):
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
