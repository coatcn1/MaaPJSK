from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from project_sekai.device import DeviceReadError
from project_sekai.game_login import GameLogin
from project_sekai.ocr import Reading


class LoginDevice:
    def __init__(self, state=1, *, foreground=True, destination=2):
        self.state, self.is_foreground = state, foreground
        self.destination = destination
        self.preflight, self.events = Mock(), []
        self.shell = Mock(side_effect=self._shell)

    def _shell(self, command):
        if command == 'wm density':
            return 'Physical density: 240'
        if command == 'dumpsys window':
            return 'mCurrentFocus=' + ('com.sega.pjsekai/.Main' if self.is_foreground else 'com.other.app/.Main')
        if command.startswith('monkey '):
            self.events.append(('launch', command))
            self.is_foreground, self.state = True, 1
            return 'Events injected: 1'
        raise AssertionError('登录服务不得关闭其他应用')

    def screenshot(self):
        frame = np.full((720, 1280, 3), 255, np.uint8)
        frame[0, 0] = self.state
        if self.state == 6:
            for y in (32, 43, 54):
                frame[y:y + 3, 1226:1248] = 70
        if self.state == 5:
            for x1, y1, x2, y2 in ((1049, 31, 1053, 49), (1055, 25, 1063, 56), (1070, 20, 1082, 62)):
                frame[y1:y2, x1:x2] = (226, 176, 8)
            frame[26:51, 1116:1144] = (170, 95, 34)
        return frame

    def tap(self, x, y):
        self.events.append(('tap', (x, y)))
        self.state = self.destination

    def back(self):
        self.events.append(('back', ()))
        self.state = 2


class GameLoginTests(unittest.TestCase):
    def test_stop_poll_cannot_pass_negative_sleep_time(self):
        login = GameLogin(None, None, ".", clock=Mock(side_effect=[0., .099, .101, .102]), sleeper=Mock())
        login.pause(.1)
        login.sleeper.assert_called_once()
        self.assertAlmostEqual(login.sleeper.call_args.args[0], .001)

    def workflow(self, root, **options):
        device = LoginDevice(**options)
        clock = SimpleNamespace(now=0.)
        navigator = SimpleNamespace(templates={name: None for name in ('title_screen', 'home', 'playing', 'life_hud')}, threshold=.83)
        def match(frame, name, area=None):
            state = int(frame[0, 0, 0])
            return (float((state == 1 and name == 'title_screen') or (state == 2 and name == 'home')
                          or (state == 3 and name in {'playing', 'life_hud'})), (0, 0))
        navigator.match = match
        ocr = Mock()
        titles = {(174, 29, 299, 59): 'お知らせ', (491, 33, 550, 60): '一覧',
                  (729, 33, 791, 60): '不具合', (930, 34, 1054, 61): '関連サイト'}
        ocr.read.side_effect = lambda frame, box: Reading(titles[box] if frame[0, 0, 0] == 4 else '', .99)
        workflow = GameLogin(device, navigator, root, clock=lambda: clock.now,
                             sleeper=lambda seconds: setattr(clock, 'now', clock.now + seconds), ocr=ocr)
        return workflow, device, clock

    def reward_setup(self, directory, *, header=True):
        login, device, clock = self.workflow(Path(directory), state=7)
        capture = device.screenshot

        def screenshot():
            frame = capture()
            if device.state in (7, 8):
                frame[271:450] = (118, 96, 82)
                frame[409:428, 530:749] = 255
                frame[288:390, 590:690] = 210 if device.state == 7 else 40
            return frame

        def read(frame, box):
            if box == (512, 402, 766, 437):
                return Reading("報酬を獲得しました。", .99)
            if header and box == (123, 176, 692, 255):
                return Reading("ログインキャンペーン", .99)
            return Reading("", .99)

        device.screenshot = screenshot
        login.ocr.read.side_effect = read
        return login, device, clock

    def tips_setup(self, directory, *, state=1):
        login, device, clock = self.workflow(Path(directory), state=state, destination=9)
        login.startup = True
        card = np.full((720, 1280, 3), 222, np.uint8)
        card[0, 0] = 9
        card[299:302, 370:910] = 167
        for y in (350, 393, 436):
            card[y, 370:910:2] = 167
        capture = device.screenshot
        device.screenshot = lambda: card if device.state == 9 else capture()
        login.ocr.read.side_effect = lambda _, box: Reading("TIPS" if box == (383, 265, 453, 298) else "", .99)
        device.checked_back = lambda: device.events.append(("back", ()))

        def shell(command):
            if command.startswith("am force-stop"):
                device.events.append(("stop", command))
                device.is_foreground = False
                return ""
            if command.startswith("pidof"):
                return "1"
            return device.shell(command)
        device.checked_shell = Mock(side_effect=shell)
        return login, device, clock

    def entry_setup(self, directory):
        login, device, clock = self.tips_setup(directory, state=2)
        login.startup = False
        device.destination = 2
        device.shell.side_effect = lambda cmd: device._shell(cmd).replace("/.Main", "/.UnityPlayerActivity")
        login.navigator.live_entry_visible = Mock(side_effect=lambda f, name: login.matches(f, name))
        return login, device, clock

    def test_entry_restart_stops_only_the_game_and_waits_for_login_and_home(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, clock = self.entry_setup(directory)
            self.assertTrue(login.restart_stalled_entry("home", lambda: True))
            self.assertEqual(device.events, [
                ("stop", "am force-stop com.sega.pjsekai"),
                ("launch", "monkey -p com.sega.pjsekai -c android.intent.category.LAUNCHER 1"),
                ("tap", (640, 620))])
            self.assertEqual(login.report["phase"], "home_confirmed")
            self.assertEqual((login.report["restart_requests"], login.report["launch_requests"]), (1, 1))
            self.assertEqual(login.navigator.live_entry_visible.call_count, 2)
            device.preflight.assert_called_once()

    def test_entry_restart_rechecks_page_foreground_eligibility_and_remaining_time(self):
        for case in ("changed", "background", "joined", "deadline", "popup"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                login, device, clock = self.entry_setup(directory)
                if case == "changed":
                    login.navigator.live_entry_visible.side_effect = [True, False]
                if case == "background":
                    login._game_window = Mock(side_effect=[True, True, False])
                if case == "popup":
                    login.popup = Mock(side_effect=[None, True])
                eligible = Mock(side_effect=[True, True, case != "joined"])
                self.assertFalse(login.restart_stalled_entry("home", eligible, deadline=60 if case == "deadline" else None))
                device.checked_shell.assert_not_called()
                self.assertFalse(device.events)

    def test_entry_restart_honors_stop_and_does_not_launch_over_unconfirmed_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, clock = self.entry_setup(directory)
            login.stop_requested = lambda: clock.now >= .2
            with self.assertRaises(InterruptedError):
                login.restart_stalled_entry("home", lambda: True)
            device.checked_shell.assert_not_called()
            login.stop_requested = lambda: False
            device.checked_shell.side_effect = ["", "0", "0", "0"]
            with self.assertRaisesRegex(RuntimeError, "未确认退出"):
                login.restart_stalled_entry("home", lambda: True)
            self.assertEqual(device.checked_shell.call_count, 4)
            self.assertFalse(any(c.args[0].startswith("monkey") for c in device.checked_shell.call_args_list))

    def test_tips_recovery_restarts_only_game_once_then_verifies_home(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, clock = self.tips_setup(directory)
            original = device.tap
            def tap(x, y):
                if not device.is_foreground:
                    self.fail("后台不得点击游戏")
                if any(action == "launch" for action, _ in device.events):
                    device.destination = 2
                original(x, y)
            device.tap = tap
            result = login.run(resume=True)
            self.assertEqual(result["phase"], "home_confirmed")
            self.assertEqual(result["restart_requests"], 1)
            self.assertEqual([e["action"] for e in result["recovery_actions"]], ["tap", "back", "restart"])
            self.assertEqual([e[0] for e in device.events], ["tap", "tap", "back", "stop", "launch", "tap"])
            self.assertEqual(device.events[3][1], "am force-stop com.sega.pjsekai")
            self.assertGreaterEqual(clock.now, 40.)
            device.preflight.assert_called_once()

    def download_setup(self, directory, *, state=1):
        login, device, clock = self.tips_setup(directory, state=state)
        device.destination = 8
        dialog = np.full((720, 1280, 3), 140, np.uint8)
        dialog[0, 0] = 8
        dialog[131:589, 251:1029] = (235, 235, 240)
        dialog[515:569, 414:626] = 255
        dialog[515:569, 654:866] = (220, 240, 120)
        capture = device.screenshot
        device.screenshot = lambda: dialog if device.state == 8 else capture()
        shell = device._shell
        device.shell.side_effect = lambda command: (
            "mCurrentFocus=Window{ab u0 com.sega.pjsekai/.MessagingUnityPlayerActivity}"
            if command == "dumpsys window" and device.is_foreground else shell(command))
        labels = {(683, 521, 835, 558): "ダウンロード", (457, 522, 590, 559): "キャンセル",
                  (413, 254, 874, 293): "追加データ426.5ＭＢをダウンロードします。",
                  (523, 282, 757, 319): "よろしいですか？", (383, 265, 453, 298): "TIPS"}
        login.ocr.read.side_effect = lambda frame, box: Reading(labels.get(box, ""), .99)
        return login, device, clock, labels

    def test_login_download_once_then_wait_through_long_tips_without_esc_or_restart(self):
        for after_update in (False, True):
            with self.subTest(after_update=after_update), tempfile.TemporaryDirectory() as directory:
                login, device, clock, _ = self.download_setup(directory)
                tap, capture = device.tap, device.screenshot

                def send(x, y):
                    tap(x, y)
                    if (x, y) == (760, 541):
                        device.state = 9

                def receive():
                    if device.state == 9:
                        clock.now += 18.
                        if clock.now > 90.:
                            device.state = 2
                    return capture()

                device.tap, device.screenshot = send, receive
                result = login.run(wait_for_home=after_update, after_data_update=after_update)
                self.assertEqual(result["phase"], "home_confirmed")
                self.assertEqual(result["data_download_requests"], 1)
                self.assertIn("426.5MB", result["popup_actions"][0]["resource"])
                self.assertTrue(result["popup_actions"][0]["acknowledged"])
                self.assertEqual(device.events, [("tap", (640, 620)), ("tap", (760, 541))])
                self.assertFalse(result["restart_requests"])
                self.assertGreater(clock.now, 90.)

    def test_login_download_only_observes_game_window_until_home(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, clock, _ = self.download_setup(directory)
            tap, capture, shell = device.tap, device.screenshot, device.shell.side_effect
            external_until = 0.

            def send(x, y):
                nonlocal external_until
                tap(x, y)
                if (x, y) == (760, 541):
                    external_until = clock.now + 75.
                    device.state = 2

            def focus(command):
                if command == "dumpsys window" and clock.now < external_until:
                    return "mCurrentFocus=Window{ab u0 com.sega.pjsekai/.AdActivity}"
                return shell(command)

            def receive():
                self.assertGreaterEqual(clock.now, external_until)
                return capture()

            device.tap, device.screenshot, device.shell.side_effect = send, receive, focus
            report = login.run()
            self.assertEqual(report["phase"], "home_confirmed")
            self.assertEqual(device.events, [("tap", (640, 620)), ("tap", (760, 541))])
            self.assertGreaterEqual(clock.now, 75.)

    def test_login_download_rejects_unrelated_entry_external_deadline_and_changed_confirmation(self):
        for case in ("no_title", "settlement", "deadline", "amount_changed", "no_cancel", "purchase",
                     "wrong_window", "wrong_button", "zero_size", "stop"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                login, device, clock, labels = self.download_setup(directory, state=8 if case == "no_title" else 1)
                login.startup = case != "settlement"
                if case == "purchase":
                    labels[(683, 521, 835, 558)] = "購入"
                elif case == "no_cancel":
                    labels.pop((457, 522, 590, 559))
                elif case == "zero_size":
                    labels[(413, 254, 874, 293)] = "追加データ0.0MBをダウンロードします。"
                if case == "wrong_window":
                    device.shell.side_effect = lambda cmd: (
                        "mCurrentFocus=com.sega.pjsekai/.AdActivity" if cmd == "dumpsys window" else device._shell(cmd))
                capture = device.screenshot
                count = 0

                def change():
                    nonlocal count
                    if device.state == 8:
                        count += 1
                        if count == 2 and case == "amount_changed":
                            labels[(413, 254, 874, 293)] = "追加データ600MBをダウンロードします。"
                        if case == "wrong_button":
                            capture()[515:569, 654:866] = 255
                    return capture()

                device.screenshot = change
                # 只覆盖第一次确认及其复核。后续新弹窗不属于这一轮。
                login.stop_requested = lambda: count >= (1 if case == "stop" else 3)
                with self.assertRaises((InterruptedError, TimeoutError)):
                    login.run(wait_for_home=True, deadline=5. if case == "deadline" else None)
                self.assertNotIn(("tap", (760, 541)), device.events)
                self.assertEqual(login.report["data_download_requests"], 0)

    def test_login_download_timeout_and_lost_receipt_do_not_reissue_or_extend_again(self):
        for lost in (False, True):
            with self.subTest(lost=lost), tempfile.TemporaryDirectory() as directory:
                login, device, clock, _ = self.download_setup(directory)
                tap, capture = device.tap, device.screenshot

                def send(x, y):
                    tap(x, y)
                    if lost and (x, y) == (760, 541):
                        raise OSError("回执丢失")

                def receive():
                    if device.events.count(("tap", (760, 541))):
                        clock.now += 10.
                    return capture()

                device.tap, device.screenshot = send, receive
                with patch("project_sekai.game_login.DATA_DOWNLOAD_TIMEOUT", 70.):
                    for _ in range(2):
                        with self.assertRaises(TimeoutError):
                            login.run(resume=True)
                self.assertEqual(device.events.count(("tap", (760, 541))), 1)
                self.assertEqual(login.report["data_download_requests"], 1)
                self.assertEqual("error" in login.report["popup_actions"][0], lost)
                self.assertLess(clock.now, 120.)

    def test_received_item_list_requires_confirmed_receipt_and_ok_before_dismissal(self):
        for case in ("received", "selection", "other_button", "wrong_window", "settlement"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                login, device, clock, labels = self.download_setup(directory, state=8)
                login.startup = case != "settlement"
                device.destination = 2
                dialog = np.full((720, 1280, 3), 140, np.uint8)
                dialog[16:704, 251:1029] = (235, 235, 240)
                dialog[630:682, 534:746] = 255
                capture = device.screenshot
                device.screenshot = lambda: dialog if device.state == 8 else capture()
                labels[(446, 53, 830, 95)] = ("アイテムを選択してください。" if case == "selection"
                                            else "以下のアイテムを受け取りました。")
                labels[(608, 638, 672, 675)] = "購入" if case == "other_button" else "OK"
                if case == "wrong_window":
                    device.shell.side_effect = device._shell
                if case == "received":
                    result = login.run()
                    self.assertEqual(result["phase"], "home_confirmed")
                    self.assertEqual(device.events, [("back", ()), ("tap", (640, 656))])
                else:
                    with self.assertRaises(TimeoutError):
                        login.run(wait_for_home=True, deadline=2.)
                    self.assertFalse(device.events)

    def test_tips_retry_exhaustion_and_resumption_cannot_loop_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, clock = self.tips_setup(directory)
            for _ in range(2):
                with self.assertRaises(TimeoutError):
                    login.run(resume=True)
            self.assertEqual(sum(k == "stop" for k, _ in device.events), 1)
            self.assertLess(clock.now, 103.)

    def test_tips_cleared_after_tap_or_back_does_not_restart(self):
        for via in ("tap", "back"):
            with self.subTest(via=via), tempfile.TemporaryDirectory() as directory:
                login, device, _ = self.tips_setup(directory, state=9)
                if via == "tap":
                    device.destination = 2
                else:
                    device.checked_back = device.back
                result = login.run(return_home=True)
                self.assertEqual(result["phase"], "home_confirmed")
                self.assertEqual(device.events[-1][0], via)
                self.assertEqual(device.events[0], ("tap", (1100, 535)))
                device.checked_shell.assert_not_called()

    def test_startup_recovery_does_not_expand_settlement_or_touch_unrelated_loading(self):
        for mode in ("settlement", "unrelated", "explicit_deadline"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                login, device, _ = self.tips_setup(directory, state=9)
                login.startup = mode != "settlement"
                with self.assertRaises(TimeoutError):
                    login.run(wait_for_home=mode != "unrelated", deadline=45. if mode == "explicit_deadline" else None)
                self.assertFalse(device.events)
                device.checked_shell.assert_not_called()

    def test_return_home_recovers_existing_notice_without_entering_live(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.workflow(Path(directory), state=4)
            login.startup = True
            result = login.run()
            self.assertEqual(result["phase"], "home_confirmed")
            self.assertEqual(device.events, [("back", ())])

    def test_unverified_restart_probe_cannot_trigger_a_new_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.tips_setup(directory, state=9)
            device.checked_shell.side_effect = ["", "127"]
            with self.assertRaisesRegex(RuntimeError, "未确认退出"):
                login.run(return_home=True)
            self.assertEqual(device.checked_shell.call_count, 2)
            self.assertEqual(login.report["launch_requests"], 0)

    def test_tips_fresh_frame_change_and_stop_veto_recovery(self):
        for mode in ("home", "stop", "background"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                login, device, clock = self.tips_setup(directory, state=9)
                capture = device.screenshot
                def screenshot():
                    if clock.now > 10.1:
                        if mode == "home":
                            device.state = 2
                        elif mode == "background":
                            device.is_foreground = False
                    return capture()
                device.screenshot = screenshot
                login.stop_requested = lambda: mode == "stop" and clock.now > 10.1
                if mode == "home":
                    self.assertTrue(login.run(return_home=True)["completed"])
                else:
                    with self.assertRaises(InterruptedError if mode == "stop" else TimeoutError):
                        login.run(return_home=True)
                self.assertFalse(device.events)
                device.checked_shell.assert_not_called()

    def test_stop_before_game_relaunch_and_missing_exit_proof(self):
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled), tempfile.TemporaryDirectory() as directory:
                login, device, _ = self.tips_setup(directory, state=9)
                device.checked_shell.side_effect = ["", "0", "0", "0"]
                login.stop_requested = lambda: cancelled and device.checked_shell.called
                with self.assertRaises(InterruptedError if cancelled else RuntimeError):
                    login.run(return_home=True)
                self.assertEqual(device.checked_shell.call_count, 1 if cancelled else 4)
                self.assertEqual(login.report["launch_requests"], 0)

    def test_return_home_does_not_accept_play_or_unknown_page(self):
        for state in (3, 6):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                login, device, _ = self.workflow(Path(directory), state=state)
                with self.assertRaises(RuntimeError if state == 3 else TimeoutError):
                    login.run(return_home=True)
                self.assertFalse(device.events)

    def test_menu_back_is_cancelled_when_the_confirmation_frame_is_home(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.workflow(Path(directory), state=6)
            first = device.screenshot()
            device.state = 2
            home = device.screenshot()
            device.screenshot = Mock(side_effect=[first, home, home, home])
            login._menu = lambda frame: "live_menu" if frame is first else None
            result = login.run(return_home=True)
            self.assertEqual(result["phase"], "home_confirmed")
            self.assertFalse(device.events)

    def test_menu_back_has_a_shared_limit_even_on_lost_ack(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.workflow(Path(directory), state=6)
            login._menu = Mock(return_value="live_menu")
            device.checked_back = Mock(side_effect=RuntimeError("回执失败"))
            with self.assertRaisesRegex(RuntimeError, "六次"):
                login.run(return_home=True)
            self.assertEqual(device.checked_back.call_count, 6)
            self.assertTrue(all("error" in event for event in login.report["recovery_actions"]))
            self.assertFalse(device.events)

    def test_stalled_verified_live_menu_restarts_once_then_confirms_actual_home(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.entry_setup(directory)
            device.state = 6
            login._menu = lambda frame: "live_menu" if frame[0, 0, 0] == 6 else None
            login.navigator.live_entry_visible = lambda frame, page: login._menu(frame) == page
            device.checked_back = Mock()
            result = login.run(return_home=True)
            self.assertEqual(result["phase"], "home_confirmed")
            self.assertEqual(device.checked_back.call_count, 6)
            self.assertEqual([e[0] for e in device.events], ["stop", "launch", "tap"])
            self.assertEqual(result["restart_requests"], 1)

    def test_restarting_on_received_login_rewards_confirms_each_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.reward_setup(directory)
            device.checked_back = Mock(side_effect=lambda: setattr(device, "state", 8 if device.state == 7 else 2))
            report = login.run()
        self.assertEqual(report["phase"], "home_confirmed")
        self.assertEqual([a["attempt"] for a in report["popup_actions"]], [1, 1])
        self.assertEqual(device.checked_back.call_count, 2)
        self.assertFalse(device.events)

    def test_non_login_reward_is_left_to_existing_task(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.reward_setup(directory, header=False)
            report = login.run()
        self.assertEqual(report["phase"], "already_running")
        self.assertFalse(device.events)

    def test_persistent_reward_rechecks_before_corner_tap_even_if_back_ack_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.reward_setup(directory, header=False)
            device.checked_back = Mock(side_effect=RuntimeError("BACK 输入失败"))
            report = login.run(wait_for_home=True)
        self.assertIn("error", report["popup_actions"][0])
        self.assertEqual(report["popup_requests"], 2)
        self.assertEqual(device.events, [("tap", (1100, 535))])

    def test_reward_changes_after_unconfirmed_input_does_not_get_a_stale_tap(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.reward_setup(directory)
            def late_ack():
                device.state = 2
                raise OSError("回执丢失")
            device.checked_back = Mock(side_effect=late_ack)
            report = login.run()
        self.assertEqual(report["phase"], "home_confirmed")
        self.assertEqual(report["popup_requests"], 1)
        self.assertFalse(device.events)

    def test_reward_close_respects_stop_foreground_content_and_deadline(self):
        for change in ("stop", "background", "home", "deadline", "hud"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                login, device, clock = self.reward_setup(directory)
                if change == "stop":
                    login.stop_requested = lambda clock=clock: clock.now >= .2
                if change == "background":
                    device.shell.side_effect = lambda command, clock=clock, device=device: (
                        "mCurrentFocus=com.sega.pjsekai.copy/.Main" if command == "dumpsys window" and clock.now > 0
                        else device._shell(command))
                if change in ("home", "hud"):
                    capture = device.screenshot
                    def changed(clock=clock, device=device, change=change, capture=capture):
                        if clock.now > 0:
                            device.state = 2 if change == "home" else 3
                        return capture()
                    device.screenshot = changed
                if change == "home":
                    self.assertTrue(login.run(wait_for_home=True)["completed"])
                else:
                    with self.assertRaises(InterruptedError if change == "stop" else TimeoutError):
                        login.run(wait_for_home=True, deadline=.2 if change == "deadline" else 2.)
                self.assertFalse(device.events)

    def test_stuck_reward_is_bounded_and_timeout_has_evidence_only_if_logging_enabled(self):
        for logging in (True, False):
            with self.subTest(logging=logging), tempfile.TemporaryDirectory() as directory, \
                    patch("project_sekai.diagnostics.enabled", return_value=logging), \
                    patch("project_sekai.game_login.enabled", return_value=logging):
                login, device, _ = self.reward_setup(directory)
                device.checked_back, device.tap = Mock(), Mock()
                with self.assertRaises(TimeoutError):
                    login.run(wait_for_home=True, deadline=6.)
                self.assertEqual(login.report["popup_requests"], 3)
                self.assertEqual(device.checked_back.call_count, 2)
                device.tap.assert_called_once_with(1100, 535)
                self.assertEqual(bool(list(Path(directory).glob("*/last-frame.png"))), logging)
                if not logging:
                    self.assertFalse(list(Path(directory).iterdir()))

    def test_notice_still_open_after_back_uses_only_verified_cross(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.workflow(Path(directory), state=4)
            device.checked_back = Mock()
            capture = device.screenshot
            def screenshot():
                frame = capture()
                if device.state == 4:
                    cv2.line(frame, (1139, 36), (1155, 52), (80, 60, 60), 3)
                    cv2.line(frame, (1155, 36), (1139, 52), (80, 60, 60), 3)
                return frame
            device.screenshot = screenshot
            report = login.run(wait_for_home=True, deadline=6.)
        self.assertEqual(report["notice_requests"], 2)
        device.checked_back.assert_called_once()
        self.assertEqual(device.events, [("tap", (1147, 44))])

    def test_transient_capture_failure_retries_with_new_job(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.workflow(Path(directory), state=2)
            home = device.screenshot()
            device.screenshot = Mock(side_effect=[DeviceReadError("MFA 截图作业失败"), home, OSError(), home])
            report = login.run(wait_for_home=True)
        self.assertEqual(report["capture_retries"], 2)
        self.assertEqual(device.screenshot.call_count, 4)
        self.assertFalse(device.events)

    def test_communication_error_over_title_retries_only_the_confirmed_button_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.workflow(Path(directory))
            dialog = device.screenshot()
            dialog[1:] = 90
            dialog[248:472, 251:1029] = (242, 235, 235)
            dialog[401:443, 665:855] = (215, 225, 102)
            device.screenshot = Mock(return_value=dialog)
            labels = {(680, 403, 840, 441): "リトライ", (346, 269, 934, 311): "通信エラー"}
            login.ocr.read.side_effect = lambda frame, box: Reading(labels.get(box, ""), .99)
            with self.assertRaises(TimeoutError):
                login.run(wait_for_home=True, deadline=7.)
        self.assertEqual(device.events, [("tap", (760, 422))] * 2)
        self.assertEqual(login.report["title_requests"], 0)
        self.assertEqual(login.report["network_requests"], 2)

    def date_update_setup(self, directory):
        login, device, _ = self.workflow(Path(directory), state=7, destination=1)
        dialog = np.full((720, 1280, 3), 75, np.uint8)
        dialog[248:472, 251:1029] = (242, 235, 235)
        dialog[398:450, 534:746] = 255
        capture = device.screenshot
        device.screenshot = lambda: dialog if device.state == 7 else capture()
        labels = {(510, 306, 778, 337): "日付が更新されました。", (520, 335, 774, 365): "タイトルに戻ります。",
                  (608, 406, 672, 443): "OK"}
        login.ocr.read.side_effect = lambda frame, box: Reading(labels.get(box, ""), .99)
        return login, device, labels

    def test_new_data_once_at_startup_or_already_confirmed_on_ad_return(self):
        for after_update in (True, False):
            with self.subTest(after_update=after_update), tempfile.TemporaryDirectory() as directory:
                login, device, labels = self.date_update_setup(directory)
                login.startup = True
                labels[(510, 306, 778, 337)] = "新しいデータがあります。"
                labels[(520, 335, 774, 365)] = "タイトルへ戻ります。"
                device.shell.side_effect = lambda command: (
                    "mCurrentFocus=Window{ab u0 com.sega.pjsekai/.MessagingUnityPlayerActivity}"
                    if command == "dumpsys window" else device._shell(command))
                original = device.tap

                def send(x, y):
                    original(x, y)
                    device.destination = 2

                device.tap = send
                if after_update:
                    login.stop_requested = lambda: login.clock() >= 2.
                    with self.assertRaises(InterruptedError):
                        login.run(wait_for_home=True, after_data_update=True)
                    self.assertEqual(device.events, [])
                else:
                    self.assertEqual(login.run()["phase"], "home_confirmed")
                    self.assertEqual(device.events, [("tap", (640, 424)), ("tap", (640, 620))])
                self.assertEqual(login.report["new_data_requests"], int(not after_update))
                self.assertEqual(login.report["date_update_requests"], 0)

    def test_game_left_running_over_reset_confirms_one_ok_then_logs_in(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.date_update_setup(directory)
            original = device.tap
            def tap(x, y):
                original(x, y)
                device.destination = 2
            device.tap = tap
            report = login.run()
        self.assertEqual(report["date_update_requests"], 1)
        self.assertEqual(report["phase"], "home_confirmed")
        self.assertEqual(device.events, [("tap", (640, 424)), ("tap", (640, 620))])

    def test_date_update_only_clicks_once_and_never_confirms_a_different_or_unreadable_dialog(self):
        for changed in (None, (520, 335, 774, 365), (608, 406, 672, 443)):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                login, device, labels = self.date_update_setup(directory)
                if changed:
                    labels[changed] = "購入"
                device.tap = Mock()
                with self.assertRaises(TimeoutError):
                    login.run(wait_for_home=True, deadline=4.)
                self.assertEqual(device.tap.call_count, 0 if changed else 1)
                self.assertEqual(device.events, [])

    def test_unrecognized_dialog_blocks_underlying_home_and_title(self):
        for state in (1, 2):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                login, device, _ = self.workflow(Path(directory), state=state)
                dialog = device.screenshot()
                dialog[1:] = 90
                dialog[248:472, 251:1029] = (242, 235, 235)
                dialog[401:443, 530:750] = 255
                device.screenshot = Mock(return_value=dialog)
                login.ocr.read.side_effect = lambda frame, box: Reading("OK", .99)
                with self.assertRaises(TimeoutError):
                    login.run(wait_for_home=True, deadline=2.)
                self.assertEqual(login.report["last_page"], "blocked")
                self.assertFalse(device.events)
                device.preflight.assert_not_called()

    def test_focus_read_failure_cannot_trigger_a_second_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            login, device, _ = self.workflow(Path(directory), state=2)
            responses = iter([DeviceReadError("读取窗口失败"), "mCurrentFocus=com.sega.pjsekai/.Main"])
            def shell(command):
                if command == "dumpsys window":
                    response = next(responses, device._shell(command))
                    if isinstance(response, Exception):
                        raise response
                    return response
                return device._shell(command)
            device.shell.side_effect = shell
            report = login.run(wait_for_home=True)
        self.assertEqual(report["read_retries"], 1)
        self.assertEqual(report["phase"], "home_confirmed")
        self.assertFalse(device.events)

    def test_title_and_ready_menu_login_once_then_confirm_home(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            report = workflow.run()
        self.assertTrue(report['completed'])
        self.assertEqual(report['title_requests'], 1)
        self.assertEqual(device.events, [('tap', (640, 620))])

    def test_title_with_hud_on_initial_or_fresh_frame_never_taps(self):
        for fresh_only in (False, True):
            for hud in ('playing', 'life_hud'):
                with self.subTest(fresh_only=fresh_only, hud=hud), tempfile.TemporaryDirectory() as directory:
                    workflow, device, clock = self.workflow(Path(directory))
                    original = workflow.navigator.match
                    frames = [0]
                    screenshot = device.screenshot
                    def capture():
                        frames[0] += 1
                        return screenshot()
                    device.screenshot = capture
                    workflow.navigator.match = lambda frame, name: ((1., (0, 0))
                        if name == hud and (not fresh_only or frames[0] >= 2) else original(frame, name))
                    with self.assertRaises(TimeoutError):
                        workflow.run(wait_for_home=True)
                    self.assertEqual(device.events, [])
                    self.assertEqual(workflow.report['title_requests'], 0)

    def test_existing_game_pages_including_playing_are_handed_back_without_login_input(self):
        for state in (0, 2, 3, 4):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                workflow, device, _ = self.workflow(Path(directory), state=state)
                report = workflow.run()
                self.assertEqual(report['phase'], 'already_running')
                self.assertEqual(device.events, [])

    def test_other_foreground_app_only_launches_game_and_is_never_force_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), state=0, foreground=False)
            report = workflow.run()
        self.assertEqual(report['launch_requests'], 1)
        self.assertEqual(report['title_requests'], 1)
        self.assertTrue(all('force-stop' not in call.args[0] for call in device.shell.call_args_list))

    def test_unconfirmed_page_or_managed_blank_times_out_without_any_click(self):
        for state in (6, 0):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory), state=state)
                with self.assertRaisesRegex(TimeoutError, '60 秒'):
                    workflow.run(wait_for_home=True)
                self.assertEqual(device.events, [])
                self.assertGreaterEqual(clock.now, 60.)
                self.assertFalse(workflow.report['completed'])

    def test_stalled_title_has_three_request_budget_and_waits_without_blind_input(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), destination=1)
            with self.assertRaises(TimeoutError):
                workflow.run()
        self.assertEqual(workflow.report['title_requests'], 3)
        self.assertEqual(len(device.events), 3)

    def test_user_stop_interrupts_loading_promptly(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), state=0)
            workflow.stop_requested = lambda: clock.now >= 2.
            with self.assertRaises(InterruptedError):
                workflow.run(wait_for_home=True)
        self.assertLessEqual(clock.now, 2.1)
        self.assertEqual(device.events, [])
        self.assertTrue(workflow.report['cancelled'])

    def test_failed_title_ack_is_counted_and_never_claims_login_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            device.tap = Mock(side_effect=OSError('登录点击回执失败'))
            with self.assertRaises(TimeoutError):
                workflow.run(deadline=13.)
        self.assertEqual(workflow.report['title_requests'], 3)
        self.assertEqual(len(workflow.report['title_input_errors']), 3)
        self.assertFalse(workflow.report['completed'])

    def test_lost_title_ack_only_retries_if_title_is_still_present(self):
        for changed in (True, False):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                login, device, _ = self.workflow(Path(directory))
                def press(x, y, device=device, changed=changed):
                    if device.tap.call_count == 1:
                        if changed:
                            device.state = 2
                        raise OSError("回执丢失")
                    device.state = 2
                device.tap = Mock(side_effect=press)
                report = login.run()
                self.assertEqual(report["phase"], "home_confirmed")
                self.assertEqual(report["title_requests"], 1 if changed else 2)

    def test_known_notice_is_closed_only_in_managed_login_context(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), destination=4)
            report = workflow.run()
        self.assertTrue(report['completed'])
        self.assertEqual(report['notice_requests'], 1)
        self.assertEqual(device.events, [('tap', (640, 620)), ('back', ())])

    def test_notice_with_wrong_tab_or_playing_hud_does_not_get_back(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), state=4)
            workflow.ocr.read.return_value = Reading('', .99)
            workflow.ocr.read.side_effect = lambda frame, box: Reading('購入', .99)
            with self.assertRaises(TimeoutError):
                workflow.run(wait_for_home=True)
            self.assertEqual(device.events, [])

    def test_title_branding_recognizes_login_without_old_template_or_menu_icon(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), state=5)
            report = workflow.run()
        self.assertEqual(report['phase'], 'home_confirmed')
        self.assertEqual(device.events, [('tap', (640, 620))])

    def test_in_game_menu_with_three_bars_never_starts_login(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), state=6)
            report = workflow.run()
        self.assertEqual(report['phase'], 'already_running')
        self.assertEqual(device.events, [])

    def test_resumed_service_keeps_title_request_budget_and_original_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory))
            original_tap = device.tap
            device.tap = Mock(side_effect=OSError('登录回执连接失败'))
            with self.assertRaises(OSError):
                workflow.run(resume=True)
            first_report = workflow.report
            self.assertEqual(first_report['title_requests'], 1)
            device.tap = original_tap
            clock.now = 6.
            report = workflow.run(resume=True)
            self.assertIs(report, first_report)
            self.assertEqual(report['title_requests'], 2)
            self.assertEqual(len(list(Path(directory).glob('*/report.json'))), 1)

        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory))
            device.tap = Mock(side_effect=OSError('登录点击失败'))
            with self.assertRaises(OSError):
                workflow.run(resume=True)
            clock.now = 61.
            with self.assertRaises(TimeoutError):
                workflow.run(resume=True)
            self.assertEqual(device.tap.call_count, 1)

    def test_expired_login_can_read_only_accept_user_home_without_new_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), state=0)
            with self.assertRaises(TimeoutError):
                workflow.run(wait_for_home=True, resume=True)
            self.assertGreaterEqual(clock.now, 60.)
            device.state = 2
            report = workflow.run(resume=True)
            self.assertEqual(report['phase'], 'home_confirmed_after_deadline')
            self.assertEqual(device.events, [])
            self.assertEqual(report['title_requests'], 0)


if __name__ == '__main__':
    unittest.main()
