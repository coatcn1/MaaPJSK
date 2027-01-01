from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from agent import mysekai as agent
from project_sekai import diagnostics
from project_sekai.game_login import GameLogin
from project_sekai.maa_device import MaaDevice
from project_sekai.mysekai import MODES, MySekai, PageWaitTimeout
from project_sekai.mysekai_motion import MapMemoryError
from project_sekai.mysekai_atlas import NORMAL, Pose, TerrainAtlas, TerrainCamera
from project_sekai.mysekai_navigation import FieldNavigator
from project_sekai.mysekai_harvest import Harvest
from project_sekai.mysekai_patrol import PATROLS, MappedPatrol
from project_sekai.mysekai_chest import RuinsRoute
from project_sekai.mysekai_motion import Motion, PatrolPath
from project_sekai.mysekai_vision import Target
from project_sekai.mysekai_report import _recoveries, patrol_progress, progress_text, write_route
from project_sekai.mysekai_visitors import VisitorPatrol
from project_sekai.navigator import Navigator
from project_sekai.ocr import LineOcr


ROOT = Path(__file__).resolve().parents[1]


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = 0.
        self.stopped = False
        self.device = Mock()
        self.device.screenshot.return_value = np.full((720, 1280, 3), 108, np.uint8)
        self.device.checked_shell.return_value = "mCurrentFocus=Window{a u0 com.sega.pjsekai/.UnityPlayerActivity}"
        self.login = GameLogin(self.device, Mock(), self.tmp.name, log_message=Mock(), clock=lambda: self.now,
                               stop_requested=lambda: self.stopped, sleeper=self.advance)
        self.login.run = Mock(return_value={"completed": True})
        self.task = MySekai(self.login, self.tmp.name)
        self.task.pages = Mock()
        self.task.pages.check_safe.return_value = True
        self.task.on_site = Mock(return_value=True)
        self.task.started, self.task.deadline = 0., 90.
        self.task.report = {"events": []}
        self.task.directory = Path(self.tmp.name)
        self.task.path = PatrolPath()
        self.task.site = "meadow"

    def advance(self, seconds):
        self.now += seconds

    def test_observations_do_not_write_to_disk_while_the_joystick_is_down(self):
        with patch.object(self.task, "save") as save:
            self.task.event("observed", resource="漂流桶", point=[8, 11], deferred=True)
            save.assert_not_called()
            self.task.event("route", released=True)
            save.assert_called_once_with()
        self.assertEqual([x["kind"] for x in self.task.report["events"]], ["observed", "route"])
        self.assertNotIn("deferred", self.task.report["events"][0])

    def test_only_stable_coordinates_on_fresh_screenshots(self):
        self.task.click(Mock(side_effect=[(1, 2), None, (4, 5), (6, 7), (6, 7)]), "打开地图")
        self.device.tap.assert_called_once_with(6, 7)
        self.assertEqual(self.device.screenshot.call_count, 5)

    def test_stuck_stick_only_centers_once_then_requires_two_clear_frames(self):
        frame = self.device.screenshot.return_value
        with patch("project_sekai.mysekai.field_hud", return_value=True), \
                patch("project_sekai.mysekai.held_joystick",
                      side_effect=[(260, 412), (259, 412), None, None]):
            self.task.wait(self.task.on_site, "松杆", verify_stick=True)
        self.assertEqual(self.device.screenshot.call_count, 4)
        self.device.joystick_down.assert_called_once()
        self.device.joystick_up.assert_called_once()
        self.device.joystick_move.assert_not_called()
        self.device.tap.assert_not_called()
        self.assertEqual(self.task.report["events"][-1]["kind"], "stick_reset")
        self.assertIs(self.task.last_frame, frame)

    def test_stick_must_be_stable_on_the_field_and_release_errors_abort(self):
        with patch("project_sekai.mysekai.field_hud", return_value=True), \
                patch("project_sekai.mysekai.held_joystick") as stick:
            stick.side_effect = [(260, 412), (270, 420), None, None]
            self.task.wait(self.task.on_site, "松杆", verify_stick=True)
            self.device.joystick_down.assert_not_called()
            stick.side_effect = None
            stick.return_value = (260, 412)
            self.task.wait(self.task.on_site, "主动行走")
            self.device.joystick_down.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "复位后仍未消失"):
                self.task.wait(self.task.on_site, "松杆", verify_stick=True)
            self.device.joystick_down.assert_called_once()
            self.device.joystick_up.assert_called_once()
            self.device.reset_mock()
            self.device.joystick_up.side_effect = RuntimeError("松杆失败")
            with self.assertRaisesRegex(RuntimeError, "松杆失败"):
                self.task.wait(self.task.on_site, "松杆", verify_stick=True)
            self.device.joystick_down.assert_called_once()
            self.device.joystick_up.assert_called_once()
            self.device.tap.assert_not_called()

    def test_stuck_navigation_rechecks_the_exact_source_button_once(self):
        point = (48, 48)
        button = Mock(return_value=point)
        arrived = lambda _: "meadow" if self.device.tap.call_count == 2 else None
        self.device.tap.side_effect = [RuntimeError("回执丢失"), None]
        value, _ = self.task.navigate(button, "打开家园地图", arrived, "地图定位", timeout=7)
        self.assertEqual(value, "meadow")
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [point, point])
        self.assertEqual(button.call_count, 4)
        self.assertEqual(sum(e["kind"] == "navigation_retry" for e in self.task.report["events"]), 1)

    def test_two_missed_map_taps_can_recover_within_the_original_deadline(self):
        target = lambda _: "meadow" if self.device.tap.call_count >= 3 else None
        value, _ = self.task.navigate(lambda _: (48, 48), "家园地图", target, "地图", timeout=10)
        self.assertEqual(value, "meadow")
        self.assertEqual(self.device.tap.call_count, 3)

    def test_home_story_notices_cannot_exhaust_garden_entry(self):
        self.task.pages.return_panel.return_value = None
        point = (990, 649)
        arrived = lambda _: "garden" if self.device.tap.call_count == 4 else None
        value, _ = self.task.navigate(lambda _: point, "进入 MySEKAI", arrived, "庭院",
                                      timeout=60, confirmed=point, destination="garden", from_home=True)
        self.assertEqual(value, "garden")
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [point] * 4)
        self.login.navigator.restart_stalled_entry.assert_not_called()

    def test_lost_navigation_receipt_never_repeats_on_changed_page_or_button(self):
        self.device.tap.side_effect = RuntimeError("回执丢失")
        self.task.navigate(lambda _: (48, 48), "地图", lambda _: "meadow", "地图定位", timeout=5)
        self.device.tap.assert_called_once_with(48, 48)
        self.device.tap.reset_mock()
        button = lambda _: (48, 48) if not self.device.tap.called else (42, 42)
        with self.assertRaises(TimeoutError):
            self.task.navigate(button, "地图", lambda _: None, "地图定位", timeout=4)
        self.device.tap.assert_called_once_with(48, 48)
        self.device.checked_back.assert_not_called()

    def test_unresponsive_navigation_retries_only_within_one_shared_deadline(self):
        with self.assertRaises(TimeoutError):
            self.task.navigate(lambda _: (1232, 48), "菜单", lambda _: None, "体力环", timeout=5)
        self.assertLess(self.now, 6.)
        self.assertEqual(self.device.tap.call_count, 3)
        self.device.checked_back.assert_not_called()

    def test_launch_can_resume_a_drop_banner_without_attributing_it_to_a_new_chest(self):
        self.task.site = None
        pages = self.task.pages
        pages.garden.return_value = pages.home.return_value = False
        pages.talk_page.return_value = pages.return_panel.return_value = None
        pages.reward_banner.return_value = "レコードを獲得しました。"
        pages.current_site.return_value = "ruins"
        pages.map_back.return_value = (42, 42)
        with patch("project_sekai.mysekai.field_hud", side_effect=lambda _: self.device.tap.called):
            self.task.enter()
        self.assertEqual(self.task.site, "ruins")
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(243, 348), (48, 48), (42, 42)])
        self.assertNotIn("record_obtained", self.task.report)
        self.assertEqual([e["kind"] for e in self.task.report["events"] if "reward" in e["kind"]],
                         ["reward_resumed"])

    def test_banner_retry_does_not_duplicate_the_receipt(self):
        self.task.pages.reward_banner.return_value = "「鏡台の設計図」を獲得しました。"
        self.task.wait(lambda _: self.device.tap.call_count == 2, "野外", timeout=6, receipts=True)
        self.assertEqual(self.device.tap.call_count, 2)
        self.assertEqual([e["kind"] for e in self.task.report["events"]], ["reward", "reward_retry"])

    def obscured_walk(self, *frames):
        nav = FieldNavigator(self.task, TerrainAtlas("meadow"))
        nav.tracker.pose = Pose(0., 0., 0.)
        nav.tracker.source = "map"
        nav.tracker.update = Mock(return_value=nav.pose)
        field = self.device.screenshot.return_value
        self.task.on_site.side_effect = lambda frame: frame is field
        self.device.screenshot.side_effect = [field, field, *frames, field, field]
        self.task.pages.return_panel.return_value = self.task.pages.reward_banner.return_value = None
        return nav

    def test_obscured_walk_needs_two_fresh_receipts_then_two_clear_frames(self):
        field = self.device.screenshot.return_value
        fade, unknown, banner, fresh = (field.copy() for _ in range(4))
        nav = self.obscured_walk(fade, unknown, banner, fresh)
        self.task.pages.check_safe.side_effect = lambda frame: frame is not fade
        message = "設計図を獲得しましたが、すでに所持していたため「余った設計図」として獲得しました。"

        def read(frame):
            self.device.joystick_up.assert_called_once()
            self.device.tap.assert_not_called()
            return None if frame is unknown else message

        self.task.pages.reward_banner.side_effect = read
        self.assertEqual(nav.travel([(150., 0.)], picking_up=True), "receipt")
        self.assertEqual(self.device.screenshot.call_count, 8)
        self.assertEqual(self.task.pages.reward_banner.call_count, 3)
        self.device.joystick_up.assert_called_once()
        self.device.tap.assert_called_once_with(243, 348)
        self.device.checked_back.assert_not_called()
        self.assertIs(nav.tracker.update.call_args.args[0], field)
        self.assertEqual([e["kind"] for e in self.task.report["events"]], ["scene_recheck", "reward", "route"])
        self.assertNotIn("record_obtained", self.task.report)

    def test_unexpected_menu_only_sends_back_after_release_and_two_new_observations(self):
        field = self.device.screenshot.return_value
        old, first, second = (field.copy() for _ in range(3))
        nav = self.obscured_walk(old, first, second)

        def menu(frame, site):
            self.device.joystick_up.assert_called_once()
            self.device.checked_back.assert_not_called()
            self.assertIsNot(frame, old)
            return "menu", site, (1253, 26)

        self.task.pages.return_panel.side_effect = menu
        self.assertEqual(nav.travel([(150., 0.)]), "recovered")
        self.assertEqual(self.task.pages.return_panel.call_count, 2)
        self.device.checked_back.assert_called_once()
        self.device.tap.assert_not_called()

    def test_in_motion_or_unconfirmed_banner_is_not_a_receipt(self):
        field = self.device.screenshot.return_value
        old, fleeting = field.copy(), field.copy()
        nav = self.obscured_walk(old, fleeting, field)
        self.task.pages.reward_banner.side_effect = lambda f: "レコードを獲得しました。" if f is not field else None
        self.assertEqual(nav.travel([(150., 0.)]), "recovered")
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()
        self.assertNotIn("record_obtained", self.task.report)
        self.assertFalse(any(e["kind"] == "reward" for e in self.task.report["events"]))

    def test_foreground_change_after_release_never_closes_the_receipt(self):
        banner = self.device.screenshot.return_value.copy()
        nav = self.obscured_walk(banner, banner, banner)
        self.task.pages.reward_banner.return_value = "レコードを獲得しました。"
        focus = self.device.checked_shell.return_value
        self.device.checked_shell.side_effect = lambda _: (
            "mCurrentFocus=Window{b u0 other.app/.Activity}" if self.device.joystick_up.called else focus)
        with self.assertRaisesRegex(RuntimeError, "离开前台"):
            nav.travel([(150., 0.)])
        self.device.joystick_up.assert_called_once()
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()
        self.assertNotIn("record_obtained", self.task.report)

    def test_local_ruins_walk_closes_both_blueprint_banners_and_relocates(self):
        # 这组本机采样依次为出发、移动、设计图获得、重复转换和收起后的遗迹。
        names = ("dropwalk_0", "dropwalk_1_ready", "dropwalk_1", "drop_after_wait_before",
                 "drop_after_wait_after", "drop_dismiss_after", "drop_dismiss2_before",
                 "drop_dismiss2_after", "trackdown_0")
        paths = [ROOT / ".local/mysekai-probe" / (name+".png") for name in names]
        templates = ROOT / ".local/mfa-generic/config/maapjsk-templates.json"
        if not all(p.is_file() for p in [templates, *paths]):
            self.skipTest("缺少可选的遗迹拾取实机采样或模板")
        frames = [cv2.imread(str(path)) for path in paths]
        self.device.screenshot.side_effect = frames
        self.login.navigator = Navigator(self.device, templates)
        self.login.ocr = LineOcr(ROOT / "resource/models/song_title_ocr")
        task = MySekai(self.login, self.tmp.name)
        task.site, task.started, task.deadline = "ruins", 0., 90.
        task.directory, task.report = Path(self.tmp.name), {"events": []}
        atlas = TerrainAtlas.load(ROOT / "resource/mysekai/ruins.npz", "ruins")
        nav = FieldNavigator(task, atlas, camera=TerrainCamera(NORMAL))
        start = nav.tracker.anchor(frames[0], landing=False)
        self.assertIsNotNone(start)
        self.assertEqual(nav.travel([(0., 223.)], radius=33., seconds=2., picking_up=True), "receipt")
        self.assertEqual(nav.tracker.source, "map")
        self.assertGreater(start.distance(nav.pose), 70.)
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(243, 348), (243, 348)])
        self.device.joystick_up.assert_called_once()
        self.device.checked_back.assert_not_called()
        messages = [e["text"] for e in task.report["events"] if e["kind"] == "reward"]
        self.assertEqual(len(messages), 2)
        self.assertIn("草の生えた石", messages[0])
        self.assertIn("余った設計図", messages[1])

    def test_unknown_scene_after_release_has_a_bounded_wait_and_no_blind_inputs(self):
        unknown = self.device.screenshot.return_value.copy()
        nav = self.obscured_walk(*([unknown] * 40))
        with self.assertRaisesRegex(PageWaitTimeout, "松开摇杆"):
            nav.travel([(150., 0.)])
        self.assertLess(self.now, 8.)
        self.assertGreater(self.device.screenshot.call_count, 5)
        self.device.joystick_up.assert_called_once()
        self.device.joystick_move.assert_called_once()
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()
        self.assertEqual(nav.tracker.update.call_count, 1)

    def test_entry_needs_the_home_button_after_foreground_check(self):
        self.task.pages.garden.return_value = False
        self.task.pages.home.side_effect = [True, True, False]
        with self.assertRaisesRegex(RuntimeError, "家园入口已变化"):
            self.task.enter()
        self.device.tap.assert_not_called()
        self.device.back.assert_not_called()
        self.assertFalse((self.task.directory / "entry.png").exists())
        self.task.pages.home.side_effect = [True, True, True]
        self.task.enter()
        self.device.tap.assert_called_once_with(990, 649)
        self.assertEqual(self.task.site, "garden")

    def test_never_click_when_stop_or_foreground_changes(self):
        self.device.checked_shell.return_value = "mCurrentFocus=Window{a u0 com.sega.pjsekai.other/.MainActivity}"
        with self.assertRaisesRegex(RuntimeError, "前台"):
            self.task.click(lambda f: (640, 415), "采集")
        self.device.tap.assert_not_called()
        self.stopped = True
        with self.assertRaises(InterruptedError):
            self.task.move(-60, 100, 500)
        self.device.checked_swipe.assert_not_called()

    def test_swipe_requires_receipt_and_has_limits(self):
        for args in [(0, 0, 500), (150, 150, 300), (90, 110, 2000)]:
            with self.assertRaises(ValueError):
                self.task.move(*args)
        self.device.checked_swipe.assert_not_called()
        controller = Mock()
        controller.post_swipe.return_value.succeeded = False
        with self.assertRaisesRegex(RuntimeError, "移动失败"):
            MaaDevice(controller).checked_swipe(260, 500, 400, 520, 680)

    def test_wrong_arrival_does_not_continue_route(self):
        self.task.pages.current_site.side_effect = ["meadow"] * 4 + ["beach"] * 2
        self.task.pages.destination.return_value = (157, 500)
        self.task.pages.weather.return_value = "雨"
        with self.assertRaisesRegex(RuntimeError, "当前位置"):
            self.task.travel("ruins")
        self.assertEqual([x.args for x in self.device.tap.call_args_list], [(48, 48), (157, 500), (48, 48)])
        self.device.checked_swipe.assert_not_called()
        self.task.pages.map_back.assert_not_called()

    def test_loss_of_hud_stops_before_next_action(self):
        self.task.on_site.return_value = False
        with self.assertRaises(TimeoutError):
            self.task.move(120, 0, 800)
        self.device.checked_swipe.assert_not_called()
        self.device.tap.assert_not_called()
        self.device.back.assert_not_called()

    def test_action_requires_energy_and_clear_field_and_is_not_retried(self):
        harvest = Harvest(self.task)
        with patch("project_sekai.mysekai_harvest.energy", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "不重试"):
                harvest.interact(lambda f: (1063, 540), "徒手采集")
        self.device.tap.assert_called_once_with(1063, 540)
        self.assertEqual(harvest.actions, 0)
        self.device.back.assert_not_called()

    def test_depletion_ends_even_if_more_targets_remain(self):
        harvest = Harvest(self.task)
        with patch("project_sekai.mysekai_harvest.energy", side_effect=[None, None, .05, 0., 0., None, None]):
            harvest.interact(Mock(side_effect=[(1063, 540), (1063, 540), None, None]), "徒手采集")
        self.assertTrue(harvest.empty)
        self.assertEqual(harvest.actions, 1)
        patrol = MappedPatrol(self.task, harvest)
        self.assertFalse(patrol.ready())
        patrol.survey("beach")
        self.device.joystick_down.assert_not_called()
        self.device.tap.assert_called_once_with(1063, 540)
        self.device.checked_swipe.assert_not_called()

    def test_pink_field_ring_must_disappear_before_pickup_and_still_needs_menu(self):
        self.task.report.update(mode="gather", energy_percent=2)
        field = self.device.screenshot.return_value
        pink = field.copy()
        bolt = np.array([(-1, -10), (6, -7), (1, -2), (5, 0), (-5, 8), (-2, 1), (-7, -1)])
        cv2.circle(pink, (734, 327), 31, (102, 68, 68), 16)
        cv2.fillPoly(pink, [bolt + (734, 327)], (135, 85, 255))
        self.device.screenshot.side_effect = [field, field, pink, pink, pink, field, field]
        harvest = Harvest(self.task)
        harvest.interact(Mock(side_effect=[(1063, 540), (1063, 540), None, None]), "徒手采集")
        self.assertEqual(self.device.screenshot.call_count, 7)
        self.device.tap.assert_called_once_with(1063, 540)
        self.assertEqual(harvest.pending_energy, 0)
        self.assertNotIn("energy_depleted", self.task.report)
        self.assertTrue(self.task.report["events"][-1]["energy_check_pending"])

    def test_energy_fade_to_zero_rechecks_menu_after_pickup_before_ending_route(self):
        self.task.report.update(mode="daily", energy_percent=93)
        harvest = Harvest(self.task)
        with patch("project_sekai.mysekai_harvest.energy", side_effect=[None, None, .88, 0., None, None]):
            harvest.interact(Mock(side_effect=[(1063, 540), (1063, 540), None, None]), "徒手采集")
        self.device.tap.assert_called_once_with(1063, 540)
        self.assertEqual(harvest.pending_energy, 0)
        self.task.menu_energy = Mock(return_value=87)
        harvest.verify_energy()
        harvest.verify_energy()
        self.task.menu_energy.assert_called_once()
        self.assertFalse(harvest.end_search)
        self.assertEqual(self.task.report["events"][-1]["energy_percent"], 87)
        self.assertEqual(harvest.actions, 1)
        self.device.tap.assert_called_once_with(1063, 540)

    def test_finished_actions_are_preserved_even_if_later_pickup_times_out(self):
        harvest = Harvest(self.task)
        harvest._finished("开启遗迹白箱", [.95])
        harvest._finished("徒手采集", [.9])
        report = json.loads((self.task.directory / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["field_actions"], 2)
        self.assertEqual(report["energy_percent"], 90)
        self.assertEqual([e["kind"] for e in report["events"]], ["action_finished", "action_finished"])

    def test_menu_confirmed_zero_or_reserve_ends_search_without_another_harvest(self):
        for mode, remaining in (("daily", 0), ("gather_reserve", 12)):
            with self.subTest(mode=mode):
                self.task.report.update(mode=mode, energy_percent=16)
                harvest = Harvest(self.task)
                harvest._finished("徒手采集", [remaining/100])
                self.task.menu_energy = Mock(return_value=remaining)
                harvest.verify_energy()
                self.task.menu_energy.assert_called_once()
                self.assertTrue(harvest.end_search)
                self.assertEqual(harvest.empty, remaining == 0)
        self.device.tap.assert_not_called()

    def test_reserving_stamina_is_optional_and_does_not_report_depletion(self):
        harvest = Harvest(self.task)
        self.task.report.update(mode="gather", energy_percent=11)
        self.assertFalse(harvest.end_search)
        self.task.report["mode"] = "gather_reserve"
        self.assertTrue(harvest.end_search)
        self.assertFalse(harvest.empty)
        self.task.deadline = 1000.
        patrol = MappedPatrol(self.task, harvest)
        self.assertFalse(patrol.ready())
        patrol.survey("meadow")
        self.device.joystick_down.assert_not_called()
        self.device.checked_swipe.assert_not_called()
        self.task.report["energy_percent"] = 16
        self.assertFalse(harvest.end_search)
        self.assertTrue(patrol.ready())

    def test_invalid_mode_rejected_before_login(self):
        with self.assertRaises(ValueError):
            self.task.run("refill")
        self.login.run.assert_not_called()

    def test_pickup_patrol_runs_on_empty_energy_and_never_opens_a_box(self):
        self.task.report.update(mode="pickup", weather="雨")
        self.task.site = "beach"
        self.task.deadline = 800.
        self.task.menu_energy = Mock(return_value=0)
        with patch("project_sekai.mysekai.MappedPatrol") as mapped, patch("project_sekai.mysekai.RuinsRoute") as station:
            self.task.patrol("pickup")
        self.assertEqual([c.args[0] for c in mapped.return_value.survey.call_args_list],
                         ["beach", "meadow", "flowers", "ruins"])
        station.assert_not_called()
        self.assertIn("未到达", self.task.outcome("pickup"))
        self.task.event("waypoint", reason="arrived", goal=(20, 30))
        self.assertIsNone(self.task.outcome("pickup"))
        harvest = Harvest(self.task)
        with self.assertRaisesRegex(RuntimeError, "仅拾取"):
            harvest.interact(Mock(), "错误交互")
        with self.assertRaisesRegex(RuntimeError, "仅拾取"):
            harvest.wait_in_ring()
        self.device.tap.assert_not_called()

    def test_stopped_frames_can_read_two_batches_without_extra_sampling(self):
        row = (("花びら", 1),)
        self.task.previous_frame = self.task.last_frame = self.device.screenshot.return_value
        self.task.pages.materials.side_effect = [row, row, row, row, (), (), row, row]
        for _ in range(4):
            self.task.note_materials(sample_more=False)
        self.assertEqual([e["amount"] for e in self.task.report["events"]], [1, 1])
        self.device.screenshot.assert_not_called()

    def test_near_empty_requires_distinct_stops_and_a_fresh_menu_check(self):
        self.task.menu_energy = Mock(side_effect=[6, 1])
        harvest = Harvest(self.task)
        self.task.report.update(mode="gather", energy_percent=1)
        harvest.missing_hand((50., 50.))
        harvest.missing_hand((70., 50.))
        self.task.menu_energy.assert_not_called()
        harvest.missing_hand((250., 50.))
        self.assertFalse(harvest.end_search)
        harvest.missing_hand((440., 50.))
        harvest.missing_hand((650., 50.))
        self.assertTrue(harvest.end_search)
        self.assertFalse(harvest.empty)
        self.assertEqual(self.task.report["events"][-1]["kind"], "low_energy_stop")
        self.assertEqual(self.task.menu_energy.call_count, 2)

    def test_full_energy_misses_do_not_end_survey_or_open_a_menu(self):
        self.task.menu_energy = Mock()
        self.task.report.update(mode="daily", energy_percent=42)
        harvest = Harvest(self.task)
        for i in range(10):
            harvest.missing_hand((i*300., 20.))
        self.assertFalse(harvest.end_search)
        self.task.menu_energy.assert_not_called()

    def test_returning_home_without_the_requested_box_is_not_success(self):
        self.task.enter = Mock()
        self.task.leave = Mock()
        self.task.patrol = Mock()
        result = self.task.run("record")
        self.task.leave.assert_called_once()
        self.assertFalse(result["completed"])
        self.assertFalse(result.get("skipped"))
        self.assertIn("未能确认开启", result["error"])
        self.assertIsNotNone(self.task.outcome("gather"))
        self.task.report.update(energy_depleted=True, ruins_chest_action=True)
        self.assertIsNone(self.task.outcome("gather"))
        self.assertIn("未能确认获得", self.task.outcome("record"))
        self.task.report["record_obtained"] = True
        self.assertIsNone(self.task.outcome("record"))

    def test_only_a_confirmed_return_can_skip_an_unavailable_objective(self):
        self.task.enter = Mock()
        self.task.patrol = Mock()
        self.task.menu_energy = Mock(return_value=5)
        self.task.pages.exit_home.return_value = (1177, 621)
        self.task.pages.home.return_value = True
        result = self.task.run("record")
        self.assertTrue(result["home_confirmed"])
        self.assertTrue(result["skipped"])
        self.assertFalse(result["completed"])
        self.assertIn("未能确认开启", result["error"])
        self.assertEqual(self.task.pages.home.call_count, 2)

    def test_persistent_map_memory_failure_leaves_only_from_verified_field(self):
        self.task.enter = lambda: setattr(self.task, "site", "beach")
        self.task.patrol = Mock(side_effect=MapMemoryError("分块提取地标仍然内存不足"))
        self.task.menu_energy = Mock(return_value=31)
        self.task.pages.exit_home.return_value = (1177, 621)
        self.task.pages.home.return_value = True
        self.task.on_site = Mock(return_value=True)
        result = self.task.run("gather")
        self.assertTrue(result["home_confirmed"])
        self.assertFalse(result["completed"])
        self.assertTrue(result["skipped"])
        self.assertIn("内存", result["error"])
        self.assertEqual(self.task.on_site.call_count, 2)
        self.task.patrol.assert_called_once()
        self.device.tap.assert_called_once_with(1177, 621)
        self.device.reset_mock()
        self.task.on_site.return_value = False
        self.task.pages.reward_banner.return_value = self.task.pages.return_panel.return_value = None
        with self.assertRaises(PageWaitTimeout):
            self.task.run("gather")
        self.assertNotIn("skipped", self.task.report)
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()

    def test_game_returning_home_on_its_own_is_rechecked_without_any_navigation(self):
        self.task.enter = Mock()
        self.task.leave = Mock()
        self.task.patrol = lambda mode: self.task.wait(lambda _: None, "传送完成", timeout=1.)
        self.task.pages.home.return_value = True
        result = self.task.run("daily")
        self.assertTrue(result["home_confirmed"])
        self.assertTrue(result["skipped"])
        self.assertFalse(result["completed"])
        self.assertIn("传送完成", result["error"])
        self.assertEqual(self.task.pages.home.call_count, 3)
        self.assertEqual(result["events"][-1]["kind"], "home")
        self.task.leave.assert_not_called()
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()

    def test_changed_home_or_release_timeout_does_not_continue_queue(self):
        self.task.enter = Mock()
        self.task.leave = Mock()
        self.task.patrol = lambda mode: self.task.wait(lambda _: None, "传送完成", timeout=1.)
        self.task.pages.home.side_effect = [True, True, False]
        with self.assertRaisesRegex(PageWaitTimeout, "传送完成"):
            self.task.run("daily")
        self.assertNotIn("skipped", self.task.report)
        self.task.pages.home.reset_mock()
        self.task.patrol = Mock(side_effect=TimeoutError("松杆超时"))
        with self.assertRaisesRegex(TimeoutError, "松杆超时"):
            self.task.run("daily")
        self.task.pages.home.assert_not_called()
        self.assertNotIn("skipped", self.task.report)
        self.task.leave.assert_not_called()
        self.device.tap.assert_not_called()

    def test_unreadable_energy_can_use_the_verified_home_button_without_reopening_menu(self):
        self.task.enter = lambda: setattr(self.task, "site", "garden")
        self.task.patrol = Mock()
        self.task.pages.home.side_effect = lambda _: self.device.tap.call_count == 2
        self.task.pages.exit_home.return_value = (1177, 621)
        self.task.on_site.side_effect = lambda _: not self.device.tap.called
        self.task.pages.menu.return_value = True
        with patch("project_sekai.mysekai.energy", return_value=None):
            result = self.task.run("talk")
        self.assertTrue(result["skipped"] and result["home_confirmed"])
        self.assertFalse(result["completed"])
        self.assertIn("体力环", result["error"])
        self.assertNotIn("energy_depleted", result)
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(1232, 48), (1177, 621)])
        self.assertEqual(self.task.pages.exit_home.call_count, 3)
        self.device.checked_back.assert_not_called()

    def test_empty_start_or_reserve_exits_from_the_same_menu_on_fresh_frames(self):
        self.task.enter = lambda: setattr(self.task, "site", "garden")
        self.task.travel = Mock()
        self.task.find_visitors = Mock()
        self.task.on_site.side_effect = lambda _: not self.device.tap.called
        self.task.pages.menu.side_effect = lambda _: self.device.tap.call_count == 1
        self.task.pages.exit_home.return_value = (1177, 621)
        self.task.pages.home.side_effect = lambda _: self.device.tap.call_count == 2
        for mode, level in (("daily", 0), ("gather", 0), ("gather_reserve", 13)):
            self.device.reset_mock()
            self.task.pages.reset_mock()
            with self.subTest(mode=mode), patch("project_sekai.mysekai.energy", side_effect=[None, level/100, level/100]):
                result = self.task.run(mode)
                self.assertTrue(result["completed"] and result["home_confirmed"])
                self.assertEqual(result["energy_depleted"], level == 0)
                self.assertEqual(result["energy_percent"], level)
                self.assertEqual(result["field_actions"], 0)
                self.assertEqual([c.args for c in self.device.tap.call_args_list], [(1232, 48), (1177, 621)])
                self.assertEqual(self.task.pages.exit_home.call_count, 2)
                self.assertEqual(self.task.pages.home.call_count, 2)
                self.task.pages.close_menu.assert_not_called()
                self.assertIsNone(self.task.exit_energy)
        self.task.find_visitors.assert_called_once()
        self.task.travel.assert_called_once_with("garden")

    def test_last_gather_rechecks_empty_menu_and_exits_without_closing_it_first(self):
        self.task.report.update(mode="gather", energy_percent=2)
        harvest = Harvest(self.task)
        harvest._finished("徒手采集工具箱", [0.])
        self.task.pages.menu.return_value = True
        self.task.pages.exit_home.return_value = (1177, 621)
        self.task.pages.home.side_effect = lambda _: self.device.tap.call_count == 2
        with patch("project_sekai.mysekai.energy", side_effect=[.02, 0., 0.]):
            harvest.verify_energy()
            self.assertTrue(harvest.end_search)
            self.task.leave()
        self.assertTrue(self.task.report["energy_depleted"] and self.task.report["home_confirmed"])
        self.assertEqual(self.task.report["field_actions"], 1)
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(1232, 48), (1177, 621)])
        self.assertEqual([e["kind"] for e in self.task.report["events"]],
                         ["action_finished", "tap", "energy", "energy_checked", "tap", "home"])
        self.task.pages.close_menu.assert_not_called()

    def test_zero_energy_pickup_and_record_still_close_the_menu_for_walking(self):
        self.task.close_panel = Mock()
        self.task.pages.menu.return_value = True
        for mode in ("pickup", "record", "gather"):
            self.task.report["mode"] = mode
            self.task.close_panel.reset_mock()
            level = 1 if mode == "gather" else 0
            with self.subTest(mode=mode), patch("project_sekai.mysekai.energy", return_value=level/100):
                self.assertEqual(self.task.menu_energy(), level)
                self.task.close_panel.assert_called_once()
                self.assertIsNone(self.task.exit_energy)

    def test_wait_timing_out_on_an_idle_field_can_leave_but_never_retries_the_objective(self):
        self.task.enter = lambda: setattr(self.task, "site", "flowers")
        self.task.patrol = Mock(side_effect=lambda mode: self.task.wait(lambda _: None, "采集点", timeout=1.))
        self.task.pages.home.side_effect = lambda _: self.device.tap.call_count == 2
        self.task.pages.exit_home.side_effect = lambda _: (1177, 621) if self.device.tap.called else None
        result = self.task.run("gather")
        self.assertTrue(result["skipped"] and result["home_confirmed"])
        self.assertFalse(result["completed"])
        self.assertIn("采集点", result["error"])
        self.task.patrol.assert_called_once()
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(1232, 48), (1177, 621)])
        self.device.checked_back.assert_not_called()

    def test_timeout_does_not_reset_menu_or_home_button_budgets(self):
        self.task.enter = lambda: setattr(self.task, "site", "garden")
        self.task.patrol = Mock()
        self.task.pages.home.return_value = False
        self.task.pages.exit_home.return_value = None
        self.task.pages.menu.return_value = False
        with self.assertRaisesRegex(PageWaitTimeout, "体力环"):
            self.task.run("talk")
        self.assertLess(self.now, 9)
        self.assertEqual([c.args for c in self.device.tap.call_args_list], [(1232, 48)] * 4)
        self.device.reset_mock()
        started = self.now
        self.task.menu_energy = Mock(return_value=29)
        self.task.pages.exit_home.return_value = (1177, 621)
        with self.assertRaisesRegex(PageWaitTimeout, "游戏主页"):
            self.task.run("talk")
        self.assertLess(self.now - started, 62)
        self.assertGreater(self.device.tap.call_count, 2)
        self.assertLessEqual(self.device.tap.call_count, 30)
        self.assertEqual({c.args for c in self.device.tap.call_args_list}, {(1177, 621)})
        self.assertNotIn("skipped", self.task.report)

    def test_timeout_requires_a_stable_page_and_neutral_stick_before_opening_menu(self):
        self.task.enter = lambda: setattr(self.task, "site", "beach")
        self.task.patrol = lambda mode: self.task.wait(lambda _: None, "定位", timeout=1.)
        self.task.pages.home.return_value = False
        self.task.pages.exit_home.return_value = None
        with patch("project_sekai.mysekai.held_joystick", return_value=(260, 395)):
            with self.assertRaisesRegex(PageWaitTimeout, "定位"):
                self.task.run("gather")
        self.task.on_site.side_effect = [True, True, False]
        with self.assertRaisesRegex(PageWaitTimeout, "定位"):
            self.task.run("gather")
        self.assertNotIn("skipped", self.task.report)
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()

    def test_cancellation_does_not_attempt_home_recovery(self):
        self.task.enter = Mock(side_effect=InterruptedError("停止"))
        self.task.leave = Mock()
        self.task.patrol = Mock()
        with self.assertRaises(InterruptedError):
            self.task.run("daily")
        self.task.leave.assert_not_called()
        self.task.patrol.assert_not_called()
        self.device.back.assert_not_called()
        self.assertFalse(self.task.report["completed"])

    def test_trajectory_is_local_escaped_and_respects_diagnostics(self):
        path = Path(self.tmp.name) / "route.html"
        report = {"weather": "雨<script>unsafe</script>", "started_at": "2026-01-01T00:00:00", "events": [
            dict(kind="arrived", site="meadow", t=1),
            dict(kind="move", position=[0, 0], delta=None, site="meadow", t=2),
            dict(kind="move", position=[47, -90], delta=[47, -90, 16], site="meadow", t=4),
            dict(kind="action_finished", action="徒手采集", site="meadow", energy_percent=80, t=9),
            dict(kind="waypoint", site="meadow", reason="blocked", t=10),
            dict(kind="priority_end", site="meadow", reached=2, planned=7, t=11),
            dict(kind="arrived", site="garden", t=12),
            dict(kind="talk_finished", site="garden", t=14),
        ]}
        with patch.object(diagnostics, "_disabled", True):
            write_route(path, report)
            self.assertFalse(path.exists())
        with patch.object(diagnostics, "_disabled", False):
            write_route(path, report)
        html = path.read_text(encoding="utf-8")
        self.assertEqual(html.count("<article>"), 2)
        self.assertIn("stroke-dasharray", html)
        self.assertIn("徒手采集", html)
        self.assertIn("角色对话", html)
        self.assertIn("到达 2/7 个观察点", html)
        self.assertIn("部分路线未走通", html)
        self.assertNotIn("<script>unsafe", html)
        self.assertNotIn("https://", html)

    def test_patrol_progress_keeps_unvisited_sites_and_counts_each_goal_only_once(self):
        goals = PATROLS["meadow"]
        events = [dict(kind="priority_order", areas=["meadow", "ruins"])]
        self.assertFalse(patrol_progress(events, PATROLS))
        self.assertEqual(progress_text({}), "")
        events.append(dict(kind="survey_deferred", site="meadow", planned=len(goals)))
        self.assertEqual(patrol_progress(events, PATROLS)["meadow"]["reached"], 0)
        events.extend(dict(kind="waypoint", reason="arrived", site="meadow", goal=list(goal))
                      for goal in (*goals[:-1], goals[0], (1, 2)))
        events.append(dict(kind="waypoint", reason="blocked", site="meadow", goal=goals[-1]))
        events.append(dict(kind="waypoint", reason="arrived", site="ruins", goal=goals[-1]))
        progress = patrol_progress(events, PATROLS)
        self.assertEqual(progress["meadow"], dict(planned=17, reached=16, missing=[17]))
        self.assertEqual(progress["ruins"]["reached"], 0)
        self.assertEqual(progress_text(progress), "野外观察点到达 16/25　原野 16/17（未到 17 号），遗迹 0/8")

    def test_deferred_rain_survey_uses_its_actual_waypoint_numbers(self):
        goals = PATROLS["meadow"]
        order = goals[10:]+goals[:10]
        events = [dict(kind="priority_order", areas=["meadow"]),
                  dict(kind="survey_deferred", site="meadow", planned=len(goals)),
                  dict(kind="itinerary", site="meadow", goals=order, resuming=True)]
        events.extend(dict(kind="waypoint", site="meadow", goal=p, reason="arrived") for p in order[1:])
        self.assertEqual(patrol_progress(events, PATROLS)["meadow"]["missing"], [1])

    def test_resumed_visit_keeps_the_original_number_and_updates_the_final_report(self):
        goals = PATROLS["meadow"]

        def partial(_):
            self.task.site = "meadow"
            self.task.event("priority_order", areas=["meadow"])
            self.task.event("arrived")
            self.task.event("itinerary", goals=goals, resuming=False)
            for goal in goals[:-1]:
                self.task.event("waypoint", reason="arrived", goal=goal)
            self.task.event("waypoint", reason="blocked", goal=goals[-1])
            self.task.event("arrived")
            self.task.event("itinerary", goals=goals[-1:], resuming=True)
            self.task.event("waypoint", reason="arrived", goal=goals[-1])

        self.task.enter = Mock()
        self.task.patrol = partial
        self.task.leave = Mock()
        self.task.log = Mock()
        with patch.object(diagnostics, "_disabled", False):
            result = self.task.run("pickup")
        self.assertEqual(result["patrol_progress"]["meadow"], dict(planned=17, reached=17, missing=[]))
        self.task.log.assert_any_call("野外观察点到达 17/17　原野 17/17")
        html = (self.task.directory / "route.html").read_text(encoding="utf-8")
        self.assertIn("野外观察点到达 17/17", html)
        first, second = html.split("<article>")[1:]
        self.assertIn("17 号观察点 · 未到达", first)
        self.assertIn("17 号观察点 · 已到达", second)
        self.assertNotIn("1 号观察点 · 已到达", second)

    def test_recovery_timeline_links_only_actual_attempts_and_escapes_text(self):
        events = [
            dict(kind="reward_resumed", t=1),
            dict(kind="navigation_retry", t=2, action="地图<script>"),
            dict(kind="itinerary", t=3, resuming=True, goals=[[10, 20]], site="beach"),
            dict(kind="energy_checked", t=4.25, estimate=0, energy_percent=91),
            dict(kind="dialogue", t=5, action="确认跳过", attempt=1),
            dict(kind="scene_recheck", t=6, released=True),
            dict(kind="landing_recheck", t=7),
            dict(kind="obstruction", t=8, lanes=[[93, 94], [205, 206]]),
        ]
        html = _recoveries(events)
        self.assertEqual(html.count("data-seek="), 7)
        self.assertIn("复核位置和朝向", html)
        self.assertIn("避开 2 段重叠道路", html)
        self.assertIn("松杆后重新检查", html)
        self.assertIn("海滩重新定位", html)
        self.assertIn("菜单约 91%", html)
        self.assertIn('data-seek="4.25"', html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("确认跳过", html)
        self.assertEqual(_recoveries([]), "")

    def test_moved_visitor_does_not_trigger_stale_tap(self):
        self.task.site = "garden"
        patrol = VisitorPatrol(self.task)
        frame = self.device.screenshot.return_value
        with patch("project_sekai.mysekai_visitors.active_visitor", side_effect=[(553, 200)]*3 + [None]):
            self.assertFalse(patrol.start_talk([frame, frame]))
        self.device.tap.assert_not_called()

    def test_garden_visit_limits_walk_and_keeps_known_furniture_out_of_the_path(self):
        patrol = VisitorPatrol(self.task)
        patrol.nav = Mock(pose=Pose(0., 0., 0.))
        patrol.targets = [(30., 0.), (1100., 0.)]
        self.assertEqual(patrol.next_leg(), (790., 0.))
        patrol.obstacles.remember((0., 0.), (1100., 0.))
        side = patrol.next_leg()
        self.assertGreater(abs(side[1]), 170.)
        self.assertLess(side[0], 0.)
        self.assertEqual(patrol.targets, [(1100., 0.)])
        self.assertEqual(VisitorPatrol(self.task).obstacles.centers, [])

    def test_garden_skips_blocked_destination_and_side_steps_do_not_reset_budget(self):
        patrol = VisitorPatrol(self.task)
        patrol.nav = Mock(pose=Pose(459.7, 401.6, 0.))
        patrol.targets = [(629., 390.), (1185., 307.), (-80., 190.)]
        patrol.obstacles.remember((459.7, 401.6), patrol.targets[0])
        side = patrol.next_leg()
        self.assertEqual(patrol.targets[0], (1185., 307.))
        self.assertLess(side[0], 459.)
        self.assertLess(side[1], 240.)
        patrol.stalled = 2
        patrol.nav.pose = Pose(*side, 0.)
        self.assertIsNotNone(patrol.next_leg())
        self.assertEqual(patrol.stalled, 2)
        patrol.stalled += 1
        self.assertEqual(patrol.next_leg(), (-80., 190.))
        self.assertEqual(patrol.stalled, 0)

    def test_garden_visitor_behind_fountain_uses_one_detour_and_requires_fresh_sighting(self):
        self.task.site = "garden"
        for recalled in (False, True):
            with self.subTest(recalled=recalled):
                patrol = VisitorPatrol(self.task)
                patrol.nav = Mock(pose=Pose(499., 634., 38.))
                patrol.obstacles.remember((485., 658.), (107., 486.))
                patrol.obstacles.remember((499., 634.), (650., 462.))
                point = (562., 317.)
                nearby = [(point, Target(520, 281, .82))]
                if recalled:
                    patrol.remember(point)
                    nearby = []
                side = patrol.visitor_leg(nearby)
                self.assertGreater(side[1], 750.)
                self.assertLess(np.linalg.norm(np.subtract(side, (499., 634.))), 411.)
                self.assertFalse(patrol.available(point))
                events = self.task.report["events"][-2:]
                self.assertEqual([e["kind"] for e in events], ["visitor", "garden_detour"])
                self.assertEqual(bool(events[0].get("recalled")), recalled)
                self.assertIn("先绕行再找人", _recoveries(events))
                patrol.nav.pose = Pose(*side, 38.)
                patrol.tries += 1
                self.assertTrue(patrol.available(point))
                self.assertIsNone(patrol.visitor_leg([]))
        self.device.tap.assert_not_called()

    def test_garden_skips_unreachable_guest_and_uses_other_visible_guest(self):
        self.task.site = "garden"
        patrol = VisitorPatrol(self.task)
        patrol.nav = Mock(pose=Pose(0., 0., 0.))
        blocked, clear = (209., 0.), (-440., 125.)
        patrol.obstacles.remember((0., 0.), blocked)
        hints = [(blocked, Target(818, 390, .9)), (clear, Target(166, 450, .82))]
        self.assertEqual(patrol.visitor_leg(hints), clear)
        self.assertEqual(patrol.cooldown, [(clear, 2)])
        self.assertEqual(len(self.task.report["events"]), 1)
        self.assertEqual(self.task.report["events"][0]["point"], list(clear))
        patrol.remember(blocked)
        self.assertIsNone(patrol.visitor_leg([]))
        self.assertFalse(patrol.other_visitors)
        self.device.tap.assert_not_called()

    def test_garden_visitor_detour_keeps_walk_budget_and_records_actual_obstacle(self):
        self.task.site = "garden"
        self.task.deadline = 300.
        patrol = VisitorPatrol(self.task)
        patrol.nav = Mock(pose=Pose(499., 634., 38.))
        patrol.obstacles.remember((499., 634.), (650., 462.))
        frame = self.device.screenshot.return_value
        self.task.previous_frame, self.task.last_frame = frame.copy(), frame
        point = (562., 317.)
        with patch.object(self.task, "wait", return_value=(True, frame)), \
                patch.object(self.task, "read_still", return_value=frame), \
                patch.object(patrol, "start_talk", return_value=False), \
                patch.object(patrol, "nearby", return_value=[(point, Target(520, 281, .82))]):
            patrol.nav.travel.return_value = "blocked"
            self.assertFalse(patrol.seek(max_steps=1))
        patrol.nav.travel.assert_called_once()
        actual, = patrol.nav.travel.call_args.args[0]
        self.assertNotEqual(actual, point)
        self.assertEqual(self.task.report["events"][-1]["goal"], actual)
        self.assertEqual(patrol.tries, 1)
        self.assertIn("庭院受阻", _recoveries(self.task.report["events"]))
        self.device.tap.assert_not_called()

    def test_second_guest_is_remembered_in_ground_coordinates_only_once(self):
        patrol = VisitorPatrol(self.task)
        patrol.nav = Mock(pose=Pose(50., 80., 0.))
        for p in [(210., 200.), (220., 210.), (472., 80.)]:
            patrol.remember(p)
        self.assertEqual(len(patrol.other_visitors), 2)
        patrol.forget_near((218., 206.))
        self.advance(9.)
        patrol.nav.pose = Pose(82., 120., 105.)
        self.assertEqual(patrol.recall(), (472., 80.))
        self.assertIsNone(patrol.recall())
        patrol.remember((540., 280.))
        self.advance(25.)
        self.assertIsNone(patrol.recall())
        self.device.tap.assert_not_called()

    def test_only_one_click_on_known_character_and_no_furniture(self):
        self.task.site = "garden"
        patrol = VisitorPatrol(self.task)
        frame = self.device.screenshot.return_value
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=(553, 200)), \
                patch("project_sekai.mysekai_visitors.talk_button", return_value=(1058, 535)):
            self.assertTrue(patrol.start_talk([frame, frame]))
            self.assertFalse(patrol.start_talk([frame, frame]))
        self.device.tap.assert_called_once_with(1058, 535)
        self.task.site = "flowers"
        with self.assertRaises(RuntimeError):
            patrol.seek()

    def test_other_guests_visible_during_first_talk_are_remembered_after_the_click(self):
        self.task.site = "garden"
        frame = self.device.screenshot.return_value
        patrol = VisitorPatrol(self.task)
        patrol.nav = Mock(pose=Pose(50., 80., 41.))
        expected = patrol.nav.pose.project(359, 365)

        def observe(frames):
            self.device.tap.assert_called_once_with(1058, 535)
            self.assertIs(frames[-1], frame)
            return [Target(496, 482, .8), Target(359, 365, .98), Target(1000, 455, .59)]

        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=(496, 348)), \
                patch("project_sekai.mysekai_visitors.talk_button", return_value=(1058, 535)), \
                patch("project_sekai.mysekai_visitors.visitors", side_effect=observe):
            self.assertTrue(patrol.start_talk([frame, frame]))
        self.assertEqual(patrol.recall(), expected)
        self.assertIsNone(patrol.recall())
        self.device.tap.assert_called_once_with(1058, 535)

    def test_side_by_side_guest_is_saved_without_chasing_the_current_guest_or_bypassing_cooldown(self):
        self.task.site = "garden"
        frame = self.device.screenshot.return_value
        patrol = VisitorPatrol(self.task)
        pose = Pose(1440., 114., 40.)
        patrol.nav = Mock(pose=pose)
        patrol.cooldown = [((1449., 108.), 2)]
        neighbour = pose.project(722, 464)
        targets = [Target(722, 464, .8), Target(637, 420, .9), Target(705, 348, .82)]
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=(637, 291)), \
                patch("project_sekai.mysekai_visitors.talk_button", return_value=(1058, 535)), \
                patch("project_sekai.mysekai_visitors.visitors", return_value=targets):
            self.assertFalse(list(patrol.nearby([frame, frame], (637, 291))))
            self.assertTrue(patrol.start_talk([frame, frame]))
        self.assertEqual([p for p, _ in patrol.other_visitors], [neighbour])
        self.assertFalse(patrol.completed_contacts)
        patrol.nav.pose = Pose(1193., 80., 40.)
        self.assertIsNone(patrol.recall())
        patrol.tries = 3
        self.assertEqual(patrol.recall(), neighbour)
        self.device.tap.assert_called_once_with(1058, 535)

    def test_turning_visitor_at_same_spot_does_not_trigger_a_second_dialogue(self):
        self.task.site = "garden"
        patrol = VisitorPatrol(self.task)
        patrol.nav = Mock(pose=Pose(710., 715., 40.5))
        patrol.last_contact = (Pose(708., 714., 40.5), (625, 278))
        frame = self.device.screenshot.return_value
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=(583, 264)), \
                patch("project_sekai.mysekai_visitors.talk_button", return_value=(1058, 535)):
            self.assertFalse(patrol.start_talk([frame, frame]))
            self.device.tap.assert_not_called()
            patrol.nav.pose = Pose(397., 770., 40.5)
            self.assertTrue(patrol.start_talk([frame, frame]))
        self.device.tap.assert_called_once_with(1058, 535)

    def test_receipts_need_two_identical_observations_and_no_repeat(self):
        self.task.pages.reward_banner.side_effect = ["A", "B", "A", "A", "A", "B", "B"]
        matched = Mock(side_effect=[False] * 4 + [True, True])
        self.task.wait(matched, "野外", receipts=True)
        self.assertEqual(self.device.tap.call_count, 2)
        self.assertEqual([e["text"] for e in self.task.report["events"]], ["A", "B"])

    def test_waits_for_memoria_to_slide_in_and_rejects_single_reading(self):
        visitor = VisitorPatrol(self.task)
        frame = self.task.sample()
        item = ("イエローグリーンメモリア", 1)
        self.task.pages.material.side_effect = [None, None, item, item]
        self.assertEqual(visitor.check_memoria(frame), item[0])
        self.task.pages.material.side_effect = [None, item, None, None, None, None, None]
        self.assertIsNone(visitor.check_memoria(frame))

    def test_memoria_uses_the_last_frame_without_extending_the_wait(self):
        visitor = VisitorPatrol(self.task)
        frame = self.task.sample()
        item = ("ブルーグリーンメモリア", 1)
        for prior, expected in ((item, item[0]), (None, None), ((item[0], 2), None)):
            with self.subTest(prior=prior):
                self.device.screenshot.reset_mock()
                self.task.pages.material.side_effect = [None] * 5 + [prior, item]
                self.assertEqual(visitor.check_memoria(frame), expected)
                self.assertEqual(self.device.screenshot.call_count, 5)
        self.device.tap.assert_not_called()

    def test_materials_must_repeat_and_are_counted_once_per_visible_banner(self):
        self.task.sample()
        self.task.sample()
        wood, fragment = ("おもたい木材", 1), ("設計図のきれはし", 1)
        both = (wood, fragment)
        self.task.pages.materials.side_effect = [(wood,), both, both, both, both, (), (), both, both]
        self.assertTrue(self.task.note_materials())
        self.assertFalse(self.task.note_materials())
        self.assertFalse(self.task.note_materials())
        self.assertTrue(self.task.note_materials())
        self.assertEqual([(e["name"], e["amount"]) for e in self.task.report["events"]], list(both*2))
        self.task.pages.materials.side_effect = [(), (("雪の結晶", 2),), (), ()]
        self.assertFalse(self.task.note_materials())
        self.assertEqual(len(self.task.report["events"]), 4)

    def test_two_equal_material_rows_count_both_items_and_not_their_fade(self):
        self.task.sample()
        self.task.sample()
        row = ("流れ星のかけら", 1)
        self.task.pages.materials.side_effect = [(row, row), (row, row), (row, row), (row,), (row,)]
        self.assertTrue(self.task.note_materials())
        self.assertFalse(self.task.note_materials())
        self.assertEqual([e["amount"] for e in self.task.report["events"]], [2])

    def test_chest_does_not_use_hand_alone_or_stale_prediction(self):
        self.task.site = "ruins"
        self.task.path.x, self.task.path.y = 1450., 655.
        harvest = Mock(empty=False)
        self.task.move = Mock(return_value=(None, None))
        nav = Mock(pose=Pose(1628., 1208., 0.))
        nav.tracker.unit = .70
        with patch.object(RuinsRoute, "approach", return_value=nav), \
                patch("project_sekai.mysekai_chest.station_target", return_value=None), \
                patch("project_sekai.mysekai_chest.hand_button", return_value=(1063, 540)):
            self.assertFalse(RuinsRoute(self.task, harvest).find())
        harvest.interact.assert_not_called()
        harvest.pickup.assert_not_called()

    def test_empty_record_visit_only_looks_for_a_previous_drop(self):
        self.task.menu_energy = Mock(return_value=0)
        self.task.travel = Mock()
        with patch("project_sekai.mysekai.RuinsRoute") as station:
            station.return_value.find.return_value = False
            self.task.patrol("record")
            station.return_value.find.assert_called_once_with(pickup_only=True)
        self.assertFalse(self.task.report["ruins_chest_action"])
        self.assertEqual(self.task.report["field_actions"], 0)
        self.device.tap.assert_not_called()

    def test_station_drop_needs_fresh_location_and_receipt_without_opening_the_box(self):
        self.task.site = "ruins"
        self.task.report.update(mode="record", energy_percent=0)
        nav = Mock(pose=Pose(1659., 1157., 0.))
        nav.tracker.unit = .716
        box = Target(702, 494, .90)
        drop = Target(831, 585, .84)
        harvest = Mock(empty=False)
        station = RuinsRoute(self.task, harvest)
        station.approach = Mock(return_value=nav)
        with patch("project_sekai.mysekai_chest.station_target", return_value=box), \
                patch("project_sekai.mysekai_chest.hand_button", return_value=(1063, 540)), \
                patch("project_sekai.mysekai_chest.chest_glows", return_value=[drop]):
            self.assertFalse(station.find(pickup_only=True))
            harvest.pickup.assert_called_once_with(None, chest=True)
            self.assertFalse(self.task.report["record_recovered"])
            self.assertIsNotNone(self.task.outcome("record"))

            def receive(*args, **kwargs):
                self.task.report["record_obtained"] = True
                self.task.event("reward", text="レコードを獲得しました。")

            harvest.pickup.side_effect = receive
            self.assertFalse(station.find(pickup_only=True))
            self.assertTrue(self.task.report["record_recovered"])
            self.assertIsNone(self.task.outcome("record"))
        harvest.interact.assert_not_called()
        self.device.tap.assert_not_called()

    def test_ambiguous_or_distant_station_drop_cannot_start_pickup(self):
        self.task.site = "ruins"
        nav = Mock(pose=Pose(1659., 1157., 0.))
        nav.tracker.unit = .716
        harvest = Mock(empty=False)
        station = RuinsRoute(self.task, harvest)
        near, far = Target(831, 585, .84), Target(391, 328, .84)
        frame = self.device.screenshot.return_value
        with patch("project_sekai.mysekai_chest.chest_glows", side_effect=[[near], [], [far], [far]]):
            self.assertFalse(station.recover_drop(nav, frame, frame))
            self.assertFalse(station.recover_drop(nav, frame, frame))
        harvest.pickup.assert_not_called()
        harvest.interact.assert_not_called()

    def test_record_picked_up_while_approaching_the_roof_ends_the_search_without_opening(self):
        self.task.site = "ruins"
        self.task.report.update(mode="record", energy_percent=29)
        nav = Mock(pose=Pose(1502.7, 1086.8, .01))
        nav.tracker.unit = .861
        harvest = Mock(empty=False)
        station = RuinsRoute(self.task, harvest)
        station.approach = Mock(return_value=nav)

        def walk(*args, **kwargs):
            self.task.event("reward", text="レコードを獲得しました。")
            self.task.report["record_obtained"] = True
            self.task.event("route", reason="arrived", released=True)
            return "arrived"

        nav.travel.side_effect = walk
        with patch("project_sekai.mysekai_chest.station_target", return_value=None), \
                patch.object(station, "recover_drop", return_value=False):
            self.assertFalse(station.find())
        self.assertTrue(self.task.report["record_recovered"])
        self.assertEqual(self.task.report["ruins_receipts"], ["レコードを獲得しました。"])
        self.assertIsNone(self.task.outcome("record"))
        self.assertFalse(self.task.report.get("ruins_chest_action"))
        self.assertEqual(self.device.screenshot.call_count, 2)
        nav.travel.assert_called_once()
        harvest.interact.assert_not_called()
        harvest.pickup.assert_not_called()
        self.device.tap.assert_not_called()

    def test_station_receipt_scope_does_not_include_old_other_or_unverified_rewards(self):
        self.task.site = "ruins"
        station = RuinsRoute(self.task, Mock(empty=False))
        self.task.report["record_obtained"] = True
        self.task.event("reward", text="レコードを獲得しました。")

        def approach():
            self.task.event("reward_resumed", text="レコードを獲得しました。")
            self.task.site = "flowers"
            self.task.event("reward", text="レコードを獲得しました。")
            self.task.site = "ruins"
            self.task.event("reward", text="「棚の設計図」を獲得しました。")

        station.approach = approach
        self.assertFalse(station.find())
        self.assertFalse(self.task.report["record_recovered"])
        self.assertIsNotNone(self.task.outcome("record"))
        self.task.report["record_obtained"] = False
        station.approach = lambda: self.task.event("reward", text="レコードを獲得しました。")
        self.assertFalse(station.find())
        self.assertIsNotNone(self.task.outcome("record"))
        self.task.report["record_obtained"] = True
        self.assertFalse(station.find())
        self.assertTrue(self.task.report["record_recovered"])
        self.assertIsNone(self.task.outcome("record"))
        self.device.tap.assert_not_called()

    def test_flicker_at_station_waits_for_fresh_frames_within_original_budget(self):
        self.task.site = "ruins"
        nav = Mock(pose=Pose(1546., 1178., .01))
        nav.tracker.unit = .776
        harvest = Mock(empty=False)
        station = RuinsRoute(self.task, harvest)
        station.approach = Mock(return_value=nav)
        with patch("project_sekai.mysekai_chest.station_target", return_value=None), \
                patch.object(station, "recover_drop", return_value=False) as check:
            self.assertFalse(station.find(pickup_only=True))
            self.assertEqual(check.call_count, 4)
            self.assertGreaterEqual(self.device.screenshot.call_count, 8)
        nav.travel.assert_not_called()
        harvest.pickup.assert_not_called()
        harvest.interact.assert_not_called()
        self.device.tap.assert_not_called()

    def test_station_compares_steady_views_only_until_position_or_zoom_changes(self):
        self.task.site = "ruins"
        for drift, scale, reuse in ((0., .776, True), (13., .776, False), (0., .817, False)):
            frames = [np.full((720, 1280, 3), 80+i, np.uint8) for i in range(4)]
            self.device.screenshot.side_effect = frames
            nav = Mock(pose=Pose(1546., 1178., .01))
            nav.tracker.unit = .776

            def update(frame, *args, nav=nav, drift=drift, scale=scale, frames=frames, **kwargs):
                if frame is frames[3]:
                    nav.pose = Pose(1546.+drift, 1178., .01)
                    nav.tracker.unit = scale
                return nav.pose

            nav.tracker.update.side_effect = update
            station = RuinsRoute(self.task, Mock(empty=False))
            station.approach = Mock(return_value=nav)
            with patch("project_sekai.mysekai_chest.station_target", return_value=None) as target, \
                    patch.object(station, "recover_drop", side_effect=[False, True]) as check:
                self.assertFalse(station.find(pickup_only=True))
                self.assertIs(check.call_args.args[1], frames[1 if reuse else 2])
                self.assertIs(check.call_args.args[2], frames[3])
                self.assertIs(target.call_args.args[0], frames[2])
        self.device.tap.assert_not_called()

    def test_drop_behind_dash_only_authorizes_a_short_step_and_new_verification(self):
        frame = self.device.screenshot.return_value
        for visible in (True, False):
            self.task.site = "ruins"
            nav = Mock(pose=Pose(1552., 1186., .01))
            nav.tracker.unit = .767
            nav.travel.return_value = "arrived"
            harvest = Mock(empty=False)
            station = RuinsRoute(self.task, harvest)
            hint = Target(911, 618, .84), (1717., 1399.)
            nearby = (Target(779, 493, .84), (1715., 1399.)) if visible else None
            with patch.object(station, "_station_item", side_effect=[None, hint, nearby, None]), \
                    patch("project_sekai.mysekai_chest.dash_state", return_value=False):
                self.assertTrue(station.recover_drop(nav, frame, frame))
            nav.travel.assert_called_once()
            x, y = nav.travel.call_args.args[0][0]
            self.assertLess(np.hypot(x-1552., y-1186.), 175.)
            self.assertGreater(np.hypot(x-1715., y-1270.), 90.)
            self.assertEqual(harvest.pickup.call_count, int(visible))
            harvest.interact.assert_not_called()
            self.device.tap.assert_not_called()

    def test_chest_guided_last_step_under_roof(self):
        self.task.site = "ruins"
        self.task.path.x, self.task.path.y = 1450., 655.
        harvest = Mock(empty=False)
        nav = Mock(pose=Pose(1542., 1182., 0.))
        nav.tracker.unit = .77
        def closer(*_args):
            nav.pose = Pose(1628., 1208., 0.)
            return None, Motion(180., 0., 36)
        self.task.move = Mock(side_effect=closer)
        with patch.object(RuinsRoute, "approach", return_value=nav), \
                patch("project_sekai.mysekai_chest.station_target", side_effect=[Target(875, 401, .91), None]), \
                patch("project_sekai.mysekai_chest.hand_button", return_value=(1063, 540)):
            self.assertTrue(RuinsRoute(self.task, harvest).find())
        self.task.move.assert_called_once()
        harvest.interact.assert_called_once()
        harvest.pickup.assert_called_once()

    def test_chest_cannot_open_if_remote_or_station_route_lost(self):
        self.task.site = "ruins"
        harvest = Mock(empty=False)
        far = Mock(pose=Pose(1210., 1150., 0.))
        far.tracker.unit = 1.
        with patch.object(RuinsRoute, "approach", side_effect=[None, far]), \
                patch("project_sekai.mysekai_chest.station_target", return_value=Target(750, 436, .93)), \
                patch("project_sekai.mysekai_chest.hand_button", return_value=(1063, 540)):
            for _ in range(2):
                self.assertFalse(RuinsRoute(self.task, harvest).find())
        harvest.interact.assert_not_called()
        self.device.checked_swipe.assert_not_called()


class InterfaceTests(unittest.TestCase):
    def test_queue_continues_only_after_home_proof_or_completion(self):
        context = Mock()
        context.tasker.stopping = False
        args = SimpleNamespace(custom_action_param='{"mode":"record"}')
        with patch.object(agent, "load_policy"), patch.object(agent, "create_workflow") as create:
            for returned, skipped, expected in ((True, True, True), (True, False, False), (False, True, False)):
                create.return_value.run.return_value = dict(completed=False, home_confirmed=returned, skipped=skipped)
                self.assertIs(agent.ProjectSekaiMySekai().run(context, args), expected)
            create.return_value.run.return_value = dict(completed=False, home_confirmed=True, skipped=True)
            context.tasker.stopping = True
            self.assertFalse(agent.ProjectSekaiMySekai().run(context, args))

    def test_entry_is_opt_in_and_mode_passes_without_unrelated_settings(self):
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        entry = next(item for item in interface["task"] if item["name"] == "MySekai")
        self.assertFalse(entry["default_check"])
        self.assertEqual(entry["option"], ["MySekaiMode"])
        modes = interface["option"]["MySekaiMode"]["cases"]
        self.assertEqual(tuple(c["pipeline_override"]["MySekai"]["custom_action_param"]["mode"]
                               for c in modes), MODES)
        pipeline = json.loads((ROOT / "resource/pipeline/mysekai.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline["MySekai"]["custom_action"], "ProjectSekaiMySekai")
        self.assertEqual(pipeline["MySekai"]["custom_action_param"], {"mode": "daily"})
        self.assertIn("import mysekai", (ROOT / "agent/server.py").read_text(encoding="utf-8"))
        self.assertIn("mysekai.py", (ROOT / "scripts/launch-mfa.ps1").read_text(encoding="utf-8-sig"))
        context = Mock()
        context.tasker.stopping = False
        with patch.object(agent, "load_policy"), patch.object(agent, "create_workflow") as create:
            create.return_value.run.return_value = {"completed": True}
            for mode in MODES:
                args = SimpleNamespace(custom_action_param=json.dumps({"mode": mode}))
                self.assertTrue(agent.ProjectSekaiMySekai().run(context, args))
                create.return_value.run.assert_called_with(mode)
            create.reset_mock()
            with patch.object(agent.traceback, "print_exc"), patch.object(agent, "visible_log"):
                for invalid in ["{}", "null", '{"mode":"daily","refill":true}', '{"mode":"buy"}']:
                    self.assertFalse(agent.ProjectSekaiMySekai().run(context, SimpleNamespace(custom_action_param=invalid)))
                create.assert_not_called()
