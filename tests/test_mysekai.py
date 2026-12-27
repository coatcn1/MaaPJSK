from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent import mysekai as agent
from project_sekai import diagnostics
from project_sekai.game_login import GameLogin
from project_sekai.maa_device import MaaDevice
from project_sekai.mysekai import MODES, MySekai
from project_sekai.mysekai_atlas import Pose
from project_sekai.mysekai_harvest import Harvest
from project_sekai.mysekai_patrol import MappedPatrol
from project_sekai.mysekai_chest import RuinsRoute
from project_sekai.mysekai_motion import Motion, PatrolPath
from project_sekai.mysekai_vision import Target
from project_sekai.mysekai_report import write_route
from project_sekai.mysekai_visitors import VisitorPatrol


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
        controller.post_swipe.return_value.wait.return_value.succeeded = False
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
        self.assertIn("未能确认开启", result["error"])
        self.assertIsNotNone(self.task.outcome("gather"))
        self.task.report.update(energy_depleted=True, ruins_chest_action=True)
        self.assertIsNone(self.task.outcome("gather"))
        self.assertIn("未能确认获得", self.task.outcome("record"))
        self.task.report["record_obtained"] = True
        self.assertIsNone(self.task.outcome("record"))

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
        self.task.pages.material.side_effect = [None, item, None, None, None, None]
        self.assertIsNone(visitor.check_memoria(frame))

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
