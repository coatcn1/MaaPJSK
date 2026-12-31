from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from project_sekai.game_login import GameLogin
from project_sekai.navigator import Navigator
from project_sekai.ocr import LineOcr
from project_sekai.virtual_live import JST, NEXT_HOUR, VirtualLive, parse_time, resolve_time
from project_sekai.virtual_live_pages import VirtualPages, seconds

ROOT = Path(__file__).resolve().parents[1]
LOCAL = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 27, 20, 19, 54, tzinfo=LOCAL)


class Times(unittest.TestCase):
    def test_default_even_on_exact_hour_is_next_hour(self):
        self.assertEqual(resolve_time(NEXT_HOUR, NOW).hour, 21)
        t = NOW.replace(hour=23, minute=0, second=0)
        self.assertEqual(resolve_time(NEXT_HOUR, t), t + timedelta(hours=1))

    def test_time_zone_and_rollover(self):
        self.assertEqual(resolve_time("20:30", NOW).astimezone(JST).strftime("%m%d %H:%M"), "1227 21:30")
        self.assertEqual(resolve_time("23:45", NOW).astimezone(JST).strftime("%m%d %H:%M"), "1228 00:45")
        self.assertEqual(resolve_time("0：05", NOW).strftime("%m%d %H:%M"), "1228 00:05")
        self.assertEqual(resolve_time("19:00", NOW).day, 28)

    def test_invalid_time_and_countdown(self):
        for value in (None, False, 30, {}, "", "20", "20:3", "24:00", "7:60", "今天20:30", "20:30\n"):
            with self.assertRaises(ValueError):
                parse_time(value)
        self.assertEqual(seconds("00:07:38"), 458)
        self.assertEqual(seconds("06:27"), 387)
        self.assertEqual(seconds("00:00"), 0)
        for value in ("60:01", "00:60", "6:22", "00:03:01:01", "不明"):
            self.assertIsNone(seconds(value))

    def test_entry_and_packaging(self):
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        task = next(item for item in interface["task"] if item["entry"] == "VirtualLive")
        self.assertFalse(task["default_check"])
        option = interface["option"][task["option"][0]]
        entry = option["inputs"][0]
        self.assertEqual(entry["default"], NEXT_HOUR)
        for value in (NEXT_HOUR, "20:30", "0：00", "23:59"):
            self.assertRegex(value, entry["verify"])
        self.assertIsNone(re.fullmatch(entry["verify"], "20:60"))
        pipeline = json.loads((ROOT / "resource/pipeline/virtual_live.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline["VirtualLive"]["custom_action_param"], {"time": NEXT_HOUR})
        agent = (ROOT / "agent/virtual_live.py").read_text(encoding="utf-8")
        self.assertIn(pipeline["VirtualLive"]["custom_action"], agent)
        self.assertIn("with TaskWakeScope()", agent)
        self.assertIn("import virtual_live", (ROOT / "agent/server.py").read_text(encoding="utf-8"))
        launcher = (ROOT / "scripts/launch-mfa.ps1").read_text(encoding="utf-8-sig")
        for name in ("virtual_live.py", "task_wake.py"):
            self.assertIn(name, launcher)


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.elapsed = 0.
        self.cancel = float("inf")
        self.device = Mock()
        self.device.checked_shell.return_value = "mCurrentFocus=Window{a u0 com.sega.pjsekai/.UnityPlayerActivity}"
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.device.screenshot.return_value = self.frame
        self.login = GameLogin(self.device, Mock(), tmp.name, log_message=Mock(), clock=lambda: self.elapsed,
                               stop_requested=lambda: self.elapsed >= self.cancel, sleeper=self.advance)
        self.login.run = Mock(return_value={"completed": True})
        self.task = VirtualLive(self.login, tmp.name, now=lambda: NOW + timedelta(seconds=self.elapsed))
        self.p = self.task.pages = Mock()
        self.page = "home"
        self.history = []
        self.p.location.side_effect = lambda _: self.page
        self.p.live_menu.side_effect = lambda _: self.page == "menu"
        self.p.calendars.side_effect = lambda _: ((1182, 341), (1173, 527)) if self.page == "list" else ()
        self.p.scheduled.side_effect = lambda *args: self.page == "second"
        self.p.download.side_effect = lambda _: self.page == "download"
        self.p.lobby_time.side_effect = lambda _: round(self.task.remaining()) if self.page == "lobby" else None
        self.p.enter_prompt.side_effect = lambda _: self.page == "confirm"
        self.p.stage_hud.side_effect = lambda _: self.page == "stage"
        self.p.stage_time.side_effect = lambda _: round(self.task.remaining())
        self.p.performers.side_effect = lambda _: ((770, 338),) if self.task.remaining() < -7 else ()
        self.p.exit_prompt.side_effect = lambda _: self.page == "exit"
        self.p.lobby.side_effect = lambda _: self.page == "returned"
        self.p.leave_lobby_prompt.side_effect = lambda _: self.page == "leave"
        self.p.home.side_effect = lambda _: self.page == "receipt"
        self.p.listing.return_value = False
        self.device.tap.side_effect = self.click

    def advance(self, duration):
        self.elapsed += duration

    def click(self, x, y):
        self.history.append((self.page, (x, y), self.task.remaining()))
        self.page = {
            ("home", (1194, 649)): "menu", ("menu", (748, 587)): "list",
            ("list", (1182, 341)): "first", ("first", (638, 655)): "list",
            ("list", (1173, 527)): "second", ("second", (638, 655)): "list",
            ("list", (835, 472)): "download", ("download", (760, 541)): "lobby",
            ("lobby", (1185, 160)): "confirm", ("confirm", (760, 425)): "stage",
            ("stage", (58, 54)): "exit", ("exit", (760, 541)): "returned",
            ("returned", (42, 42)): "leave", ("leave", (760, 425)): "receipt",
        }[self.page, (x, y)]

    def test_swallowed_live_menu_taps_are_retried_without_repeating_confirmation(self):
        missed = []
        def send(x, y):
            if self.page == "menu" and len(missed) < 3:
                missed.append((x, y))
                return
            self.click(x, y)
        self.device.tap.side_effect = send
        self.assertTrue(self.task.run("20:30")["completed"])
        self.assertEqual(missed, [(748, 587)] * 3)
        self.assertEqual(len(self.history), 14)

    def test_full_visit_waits_for_actors_and_never_counts_previous_reward(self):
        report = self.task.run("20:30")
        self.assertTrue(report["completed"] and report["left_stage"])
        self.assertFalse(report["reward_confirmed"])
        self.assertEqual(self.page, "receipt")
        self.assertLessEqual(self.history[0][2], 480)
        self.assertLess(self.history[10][2], -7)
        self.assertEqual(len(self.history), 14)
        self.assertEqual([e["match"] for e in report["events"] if e["kind"] == "schedule"], [False, True])

    def test_story_popups_do_not_end_scheduled_home_navigation(self):
        def click(x, y):
            if self.page == "home" and self.device.tap.call_count <= 3:
                return
            self.click(x, y)
        self.device.tap.side_effect = click
        report = self.task.run("20:30")
        self.assertTrue(report["completed"])
        self.assertEqual(sum(event["kind"] == "open_live" for event in report["events"]), 4)
        self.login.navigator.restart_stalled_entry.assert_not_called()

    def test_wait_cancel_has_no_device_activity(self):
        self.cancel = .35
        with self.assertRaises(InterruptedError):
            self.task.run("20:30")
        self.login.run.assert_not_called()
        self.device.screenshot.assert_not_called()
        self.assertFalse(self.history)

    def test_wrong_session_never_enters(self):
        self.page = "lobby"
        self.p.lobby_time.side_effect = lambda _: 12
        with self.assertRaisesRegex(RuntimeError, "不符"):
            self.task.run("20:30")
        self.assertFalse(self.history)

    def test_missing_schedule_does_not_choose_randomly(self):
        self.page = "list"
        self.p.scheduled.side_effect = lambda *args: False
        with self.assertRaisesRegex(RuntimeError, "未找到"):
            self.task.run("20:30")
        self.assertEqual(self.page, "list")
        self.assertEqual(len(self.history), 4)

    def test_foreground_loss(self):
        self.device.checked_shell.return_value = "mCurrentFocus=Window{a u0 com.android.vending/.Main}"
        with self.assertRaisesRegex(RuntimeError, "前台"):
            self.task.run("20:30")
        self.assertFalse(self.history)

    def test_no_blind_exit(self):
        self.page = "stage"
        self.p.performers.side_effect = lambda _: ()
        with self.assertRaisesRegex(TimeoutError, "角色登场"):
            self.task.run("20:30")
        self.assertFalse(self.history)

    def test_unconfirmed_reward_notice_stays_on_prompt(self):
        self.page = "stage"
        self.p.exit_prompt.side_effect = lambda _: False
        with self.assertRaisesRegex(TimeoutError, "奖励"):
            self.task.run("20:30")
        self.assertEqual(self.page, "exit")
        self.assertEqual(len(self.history), 1)

    def test_changed_screen_is_not_clicked(self):
        self.p.location.side_effect = iter(("home", "home", "unknown"))
        with self.assertRaisesRegex(RuntimeError, "界面已变化"):
            self.task.run("20:30")
        self.assertFalse(self.history)


PROBE = ROOT / ".local/mysekai-probe"


@unittest.skipUnless((PROBE / "virtual-203010.png").is_file() and
                     (ROOT / ".local/mfa-generic/config/maapjsk-templates.json").is_file(),
                     "本机日服虚拟演出实测帧不随源码分发")
class RealPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nav = Navigator(None, ROOT / ".local/mfa-generic/config/maapjsk-templates.json")
        cls.p = VirtualPages(GameLogin(None, nav, PROBE, ocr=LineOcr(ROOT / "resource/models/song_title_ocr")))

    def image(self, name):
        return cv2.imdecode(np.fromfile(PROBE / f"virtual-{name}.png", np.uint8), cv2.IMREAD_COLOR)

    def test_schedule_and_download(self):
        self.assertTrue(self.p.live_menu(self.image("refresh-live")))
        self.assertFalse(self.p.live_menu(self.image("list-2020")))
        self.assertEqual(self.p.calendars(self.image("list-2020")), ((1182, 341), (1173, 527)))
        f = self.image("len-schedule")
        self.assertTrue(self.p.scheduled(f, resolve_time("20:30", NOW).astimezone(JST)))
        self.assertFalse(self.p.scheduled(f, NOW.replace(hour=20, minute=30)))
        self.assertFalse(self.p.scheduled(f, NOW.replace(day=28, hour=21, minute=30)))
        self.assertTrue(self.p.download(self.image("len-enter-2020")))

    def test_real_entry_stage_and_exit(self):
        self.assertEqual(self.p.lobby_time(self.image("after-load")), 458)
        self.assertTrue(self.p.enter_prompt(self.image("entry-result")))
        self.assertEqual(self.p.stage_time(self.image("inside-2023")), 387)
        for name in ("202955", "203000", "inside-2023", "exit-confirm", "exit-lobby", "entry-result"):
            self.assertFalse(self.p.performers(self.image(name)), name)
        self.assertGreaterEqual(len(self.p.performers(self.image("203010"))), 2)
        self.assertTrue(self.p.exit_prompt(self.image("exit-confirm")))
        self.assertTrue(self.p.lobby(self.image("exit-lobby")))
        self.assertTrue(self.p.leave_lobby_prompt(self.image("lobby-exit-confirm")))
        self.assertTrue(self.p.reward(self.image("after-lobby-exit")))
        self.assertTrue(self.p.reward(self.image("len-reward-refreshed")))
