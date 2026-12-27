from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from project_sekai.mysekai_atlas import NORMAL, OVERHEAD, Features, Fix, Pose, TerrainAtlas, TerrainCamera, register, rotation
from project_sekai.mysekai_navigation import FieldNavigator, TerrainTracker, dash_lever, long_stretch


class MapTests(unittest.TestCase):
    @staticmethod
    def sample(seed=7):
        rng = np.random.default_rng(seed)
        positions = rng.uniform(-350, 350, (200, 2)).astype(np.float32)
        vectors = rng.random((200, 128), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return Features(positions, vectors)

    def test_rotated_camera_and_projected_ground_round_trip(self):
        for projection in (NORMAL, OVERHEAD):
            for angle in (-173., -76., 0., 37.1, 96.2):
                pose = Pose(410., 275., angle)
                for point in ((213, 364), (991, 129), (760, 629)):
                    pos = pose.project(*point, projection)
                    np.testing.assert_allclose(pose.screen(*pos, projection), point, atol=.005)

    def test_ground_registration_rejects_repeated_ambiguous_and_unphysical_steps(self):
        reference = self.sample()
        new = Features((reference.points - (155., 21.)) @ rotation(37.), reference.vectors)
        new = Features(new.points.astype(np.float32), new.vectors)
        fix = register(reference, new)
        self.assertGreater(fix.support, 170)
        np.testing.assert_allclose(fix.pose.data(), [155., 21., 37.], atol=.1)
        self.assertIsNone(register(reference, new, heading=0., max_shift=300))
        self.assertIsNone(register(reference, new, heading=37., max_shift=42))
        self.assertIsNone(register(reference, self.sample(seed=8)))
        self.assertIsNone(register(Features(reference.points*.04, reference.vectors),
                                   Features(new.points*.04, new.vectors)))
        self.assertIsNone(register(reference, Features(new.points*.55, new.vectors)))

    def test_stationary_avatar_rejects_weak_long_jump_but_allows_confirmed_fix(self):
        view = self.sample()
        atlas = TerrainAtlas("meadow")
        tracker = TerrainTracker(atlas)
        tracker.pose, tracker.last = Pose(0., 0., 0.), view
        tracker.camera.extract = Mock(return_value=view)
        jump = Pose(62., -45., 0.)
        atlas.locate = Mock(return_value=Fix(jump, 17, 375., 2., 1.))
        self.assertLess(tracker.update(None, 125., settle=True).distance(Pose(0., 0., 0.)), 1.)
        self.assertEqual(tracker.source, "tracking")
        atlas.locate.return_value = Fix(jump, 96, 660., 1., 1.)
        self.assertEqual(tracker.update(None, 125., settle=True), jump)
        self.assertEqual(tracker.source, "map")

    def test_flow_needs_real_texture_consistent_shift_and_direction(self):
        camera = TerrainCamera(OVERHEAD)
        camera.top = lambda frame: frame
        rng = np.random.default_rng(183)
        texture = rng.integers(0, 255, (416, 510, 3), dtype=np.uint8)
        frame = cv2.GaussianBlur(texture, (5, 5), .85)
        moved = cv2.warpAffine(frame, np.float32([[1, 0, -16], [0, 1, 7]]), (510, 416))
        fix = camera.ground_flow(frame, moved, 120., (1., 0.))
        self.assertIsNotNone(fix)
        np.testing.assert_allclose(fix.pose.data(), [60.4, -26.4, 0.], atol=1.5)
        self.assertIsNone(camera.ground_flow(frame, moved, 39., (1., 0.)))
        self.assertIsNone(camera.ground_flow(frame, moved, 120., (-1., 0.)))
        self.assertIsNone(camera.ground_flow(frame, texture[::-1].copy(), 120., (1., 0.)))
        self.assertIsNone(camera.ground_flow(frame*0, moved, 120., (1., 0.)))
        self.assertIsNone(TerrainCamera(NORMAL).ground_flow(frame, moved, 120., (1., 0.)))

    def test_flow_rebuilds_actual_last_frame_before_full_registration(self):
        tracker = TerrainTracker(TerrainAtlas("meadow"))
        tracker.pose, tracker.last, tracker.last_frame = Pose(8., 10., 90.), self.sample(), object()
        view = self.sample(seed=16)
        tracker.camera.extract = Mock(return_value=view)
        tracker.camera.ground_flow = Mock(return_value=Fix(Pose(47., 0., 0.), 42, 631., .96, 1.))
        frames = [object() for _ in range(6)]
        for f in frames[:5]:
            tracker.follow(f, 160., (1., 0.))
            self.assertEqual(tracker.source, "flow")
        tracker.camera.extract.assert_not_called()
        tracker.follow(frames[5], 160., (1., 0.))
        self.assertEqual(tracker.camera.ground_flow.call_count, 5)
        self.assertIs(tracker.camera.extract.call_args_list[0].args[0], frames[4])
        self.assertIs(tracker.camera.extract.call_args_list[1].args[0], frames[5])
        self.assertEqual(tracker.flow_steps, 0)
        self.assertLess(tracker.pose.distance(Pose(8., 245., 90.)), .02)
        tracker.since_fix = 614.
        tracker.follow(object(), 120., (1., 0.))
        self.assertEqual(tracker.camera.ground_flow.call_count, 5)

    def test_saved_map_round_trip_rejects_wrong_region_and_far_shortcut(self):
        atlas = TerrainAtlas("meadow")
        view = self.sample()
        atlas.add(Pose(0., 0., 37.1), view)
        atlas.add(Pose(145., 53., 37.1), self.sample(seed=8), 0)
        with self.assertRaises(ValueError):
            atlas.add(Pose(2000., 53., 37.1), view, 1)
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td)/"meadow.npz"
            atlas.save(dst)
            current = TerrainAtlas.load(dst, "meadow")
            self.assertEqual(current.edges, {(0, 1)})
            self.assertAlmostEqual(current.locate(view, landing=True).pose.yaw, 37.1, places=2)
            with self.assertRaises(ValueError):
                TerrainAtlas.load(dst, "flowers")
        current.add(Pose(1920., 0., 37.1), view)
        self.assertIsNone(current.locate(view))
        self.assertEqual(current.locate(view, landing=True).reference, 0)

    def test_station_zoom_is_local_and_requires_explicit_normal_camera(self):
        ref = self.sample()
        near = Pose(1500., 1100., 0.)
        magnified = Features((ref.points/.72).astype(np.float32), ref.vectors)
        for site, anchor, expected in (("ruins", near, True), ("ruins", Pose(0., 0., 0.), False),
                                        ("meadow", near, False)):
            atlas = TerrainAtlas(site)
            atlas.add(anchor, ref)
            self.assertIsNone(atlas.locate(magnified, prior=anchor))
            zoom = atlas.locate(magnified, prior=anchor, station_zoom=True)
            self.assertEqual(zoom is not None, expected)
            self.assertFalse(TerrainTracker(atlas, TerrainCamera(OVERHEAD)).station_zoom)
            if expected:
                self.assertAlmostEqual(zoom.scale, .72, places=3)
                self.assertIsNone(atlas.locate(Features(ref.points*.72, ref.vectors),
                                               prior=anchor, station_zoom=True))


class DrivingTests(unittest.TestCase):
    def setUp(self):
        self.time = 0.
        self.task = t = Mock(site="meadow", started=0., deadline=90.)
        t.clock.side_effect = lambda: self.time
        t.pause.side_effect = self.tick
        self.frame = np.zeros((720,1280,3), np.uint8)
        t.wait.return_value = True, self.frame
        t.sample.return_value = self.frame
        self.nav = FieldNavigator(t, TerrainAtlas("meadow"))
        self.nav.tracker.pose = Pose(0., 0., 0.)
        self.nav.tracker.update = Mock(return_value=self.nav.pose)
        hud = patch("project_sekai.mysekai_navigation.field_hud", return_value=True)
        self.hud = hud.start()
        self.addCleanup(hud.stop)

    def tick(self, duration):
        self.time += duration

    def test_only_long_direct_routes_start_running(self):
        self.assertTrue(long_stretch((0, 0), [(540, 43), (1320, 0)], running=False))
        self.assertFalse(long_stretch((0, 0), [(390, 480), (1230, 0)], running=False))
        self.assertFalse(long_stretch((0, 0), [(735, 0)], running=False))
        self.assertTrue(long_stretch((0, 0), [(735, 0)], running=True))
        self.assertFalse(long_stretch((0, 0), [(435, 0)], running=True))

    def test_sticky_dash_slows_for_turns_and_turns_off_before_collecting(self):
        self.assertEqual(dash_lever(900., straight=True, precise=False, final=True), 135)
        self.assertEqual(dash_lever(293., straight=True, precise=False, final=False), 47)
        self.assertEqual(dash_lever(244., straight=True, precise=False, final=True), 47)
        self.assertEqual(dash_lever(804., straight=True, precise=False, final=True, sparse=True), 47)
        self.assertEqual(dash_lever(102., straight=False, precise=True, final=True), 25)
        self.nav.allow_dash = self.nav.temporary_dash = True
        self.nav._pace = Mock(return_value=(True, self.frame))
        self.nav.tracker.follow = Mock(return_value=self.nav.pose)
        self.nav.travel([(364., 0.)], radius=112., observe_target=lambda *args: True)
        self.assertTrue(self.nav._pace.call_args.args[0])
        self.task.device.joystick_move.assert_called_once_with(47, 0)
        event = self.task.event.call_args.kwargs
        self.assertEqual(event["path"][1]["lever"], 47)
        self.assertEqual(event["path"][1]["joystick"], [47, 0])
        self.assertGreater(event["path"][1]["interval"], 0)
        self.assertTrue(event["released"])
        self.nav.travel([(113., 0.)], radius=37., seconds=.21, picking_up=True)
        self.assertFalse(self.nav._pace.call_args.args[0])

    @patch("project_sekai.mysekai_navigation.dash_state", side_effect=lambda f: f)
    def test_temporary_run_rechecks_fresh_frame_and_restores_only_own_toggle(self, state):
        t = self.task
        t.previous_frame = False
        t.sample.return_value = False
        t.wait.return_value = True, True
        self.assertTrue(self.nav._pace(True, False)[0])
        self.assertTrue(self.nav.temporary_dash)
        t.device.tap.assert_called_once_with(952, 629)
        t.previous_frame = True
        t.sample.return_value = True
        t.wait.side_effect = [(True, True), (True, False)]
        self.nav.walk_again()
        self.assertFalse(self.nav.temporary_dash)
        self.assertTrue(self.nav._pace(False, True)[0])
        self.nav.walk_again()
        self.assertEqual(t.device.tap.call_count, 2)
        self.assertEqual(t.foreground.call_count, 2)

    @patch("project_sekai.mysekai_navigation.dash_state", side_effect=lambda f: f)
    def test_uncertain_or_changed_dash_state_never_toggles(self, state):
        t = self.task
        t.previous_frame = True
        self.assertFalse(self.nav._pace(True, False)[0])
        self.nav.temporary_dash = True
        with self.assertRaises(RuntimeError):
            self.nav._pace(False, False)
        self.assertTrue(self.nav.temporary_dash)
        t.sample.return_value = False
        with self.assertRaises(RuntimeError):
            self.nav._pace(False, True)
        t.sample.return_value = True
        t.check.side_effect = InterruptedError()
        with self.assertRaises(InterruptedError):
            self.nav._pace(False, True)
        t.device.tap.assert_not_called()

    def test_long_route_does_not_trigger_dash_in_precision_or_garden_mode(self):
        self.nav.allow_dash = True
        self.nav._pace = Mock(return_value=(False, self.frame))
        self.nav.tracker.follow = Mock(return_value=self.nav.pose)
        self.nav.travel([(1300., 0.)], radius=112., observe_target=lambda *args: True)
        self.assertTrue(self.nav._pace.call_args.args[0])
        self.nav.travel([(1300., 0.)], seconds=.25, picking_up=True)
        self.assertFalse(self.nav._pace.call_args.args[0])
        self.task.site = "garden"
        nav = FieldNavigator(self.task, None)
        nav.tracker.pose = Pose(0., 0., 0.)
        nav.tracker.update = Mock(return_value=nav.pose)
        nav.allow_dash = True
        nav._pace = Mock()
        nav.travel([(1300., 0.)], radius=112., observe_target=lambda *args: True)
        nav._pace.assert_not_called()

    def test_nearby_drop_uses_short_step_and_rechecks_actual_arrival(self):
        self.assertEqual(self.nav.travel([(54., 0.)], radius=33., picking_up=True), "overshoot")
        self.assertEqual(self.task.sample.call_count, 1)
        self.task.device.joystick_up.assert_called_once()
        self.assertTrue(self.nav.tracker.update.call_args.kwargs["settle"])

    def test_only_open_field_patrol_uses_flow_and_rechecks_after_release(self):
        tracker = self.nav.tracker
        tracker.follow = Mock(return_value=tracker.pose)
        self.nav.travel([(700., 0.)], radius=112., observe_target=lambda *args: True)
        tracker.follow.assert_called_once()
        self.assertTrue(tracker.update.call_args.kwargs["settle"])
        self.nav.travel([(700., 0.)], radius=37., seconds=.3)
        tracker.follow.assert_called_once()

    def test_delayed_frame_never_recovers_on_a_repeating_patch_of_grass(self):
        self.nav.allow_dash = True
        self.nav._pace = Mock(return_value=(True, self.frame))
        self.nav.tracker.follow = Mock(return_value=self.nav.pose)

        def late():
            self.tick(1.11)
            return self.frame

        self.task.sample.side_effect = late
        reason = self.nav.travel([(1180., 0.)], radius=112., observe_target=lambda *args: False)
        self.assertEqual(reason, "lost")
        self.nav.tracker.follow.assert_not_called()
        self.assertEqual(self.nav.tracker.update.call_count, 1)
        self.assertEqual(self.task.event.call_args_list[-2].args[0], "tracking_gap")
        self.assertTrue(self.task.event.call_args.kwargs["released"])
        self.task.device.joystick_up.assert_called_once()

    def test_overdue_recognition_does_not_issue_another_direction_or_accept_a_target(self):
        self.nav.tracker.follow = Mock(return_value=self.nav.pose)

        def slow(frame, pose):
            self.tick(.92)
            return True

        self.assertEqual(self.nav.travel([(980., 0.)], radius=112., observe_target=slow), "lost")
        self.task.device.joystick_move.assert_called_once()
        self.task.device.joystick_up.assert_called_once()
        self.task.device.tap.assert_not_called()

    def test_small_radius_does_not_change_long_route_or_visitor_stops(self):
        self.nav.travel([(56., 0.)], radius=37., observe_target=lambda *args: False)
        self.assertGreater(self.task.sample.call_count, 1)
        self.task.device.joystick_up.assert_called_once()

    def test_stall_stops_one_continuous_touch(self):
        reason = self.nav.travel([(800., 0.)])
        self.assertEqual(reason, "blocked")
        self.assertLess(self.time, 1.5)
        self.task.device.joystick_down.assert_called_once()
        self.task.device.joystick_move.assert_called_once_with(135, 0)
        self.task.device.joystick_up.assert_called_once()
        self.task.device.tap.assert_not_called()

    def test_garden_map_is_per_visit_and_turn_uses_observed_yaw(self):
        self.task.site = "garden"
        with self.assertRaises(ValueError):
            FieldNavigator(self.task, TerrainAtlas("garden"))
        nav = FieldNavigator(self.task, None)
        view = MapTests.sample()
        rotated = Features(view.points @ rotation(38.), view.vectors)
        nav.tracker.camera.extract = Mock(side_effect=[view, rotated, MapTests.sample(seed=16)])
        self.assertEqual(nav.locate().data(), [0., 0., 0.])
        self.assertAlmostEqual(nav.locate(landing=False).yaw, 38., places=2)
        self.assertIsNone(nav.locate(landing=False))
        self.assertEqual(len(nav.tracker.atlas.poses), 2)
        self.assertEqual(FieldNavigator(self.task, None).tracker.atlas.poses, [])
        self.task.device.joystick_down.assert_not_called()

    def test_stopping_capture_and_down_failures_always_release(self):
        for failure in ("down", "screenshot", "interrupt", "scene"):
            with self.subTest(failure=failure):
                self.task.device.joystick_down.side_effect = RuntimeError() if failure == "down" else None
                self.hud.return_value = failure != "scene"
                self.task.sample.side_effect = {"screenshot":RuntimeError(), "interrupt":InterruptedError()}.get(failure)
                self.task.device.joystick_up.reset_mock()
                with self.assertRaises((RuntimeError, InterruptedError)):
                    self.nav.travel([(0., 830.)])
                self.task.device.joystick_up.assert_called_once()
                self.task.device.tap.assert_not_called()

    def test_no_location_or_wrong_site_has_no_contact(self):
        self.nav.tracker.pose = None
        with self.assertRaises(RuntimeError):
            self.nav.travel([(835., -300.)])
        self.task.device.joystick_down.assert_not_called()
        with self.assertRaises(ValueError):
            FieldNavigator(self.task, TerrainAtlas("beach"))

    def test_pickup_banner_releases_before_verification_and_rejects_unknown_pages(self):
        self.hud.return_value = False

        def banner(frame):
            self.task.device.joystick_up.assert_called_once()
            return "「青い花」を獲得しました。"

        self.task.pages.reward_banner.side_effect = banner
        self.assertEqual(self.nav.travel([(150., 0.)], picking_up=True), "receipt")
        self.assertTrue(self.task.wait.call_args.kwargs["receipts"])
        self.task.pages.reward_banner.side_effect = None
        self.task.pages.reward_banner.return_value = None
        self.task.device.joystick_up.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "场景改变"):
            self.nav.travel([(150., 0.)], picking_up=True)
        self.task.device.joystick_up.assert_called_once()
        self.task.device.tap.assert_not_called()

    def test_failed_release_stops_before_further_inputs(self):
        self.task.device.joystick_up.side_effect = RuntimeError("释放失败")
        with self.assertRaisesRegex(RuntimeError, "释放失败"):
            self.nav.travel([(500., 0.)])
        self.task.wait.assert_called_once()
        self.task.device.tap.assert_not_called()


class LocalCameraTests(unittest.TestCase):
    def test_meadow_spawn_matching_with_different_yaws_and_pitch(self):
        root = Path(__file__).resolve().parents[1]/".local/mysekai-probe"
        def load(name):
            path = root/(name+".png")
            if not path.is_file():
                self.skipTest("缺少可选实机采样")
            return cv2.imread(str(path))
        atlas = TerrainAtlas("meadow")
        normal, high = TerrainCamera(), TerrainCamera(OVERHEAD)
        atlas.add(Pose(0., 0., 0.), normal.extract(load("pathsA/east-00b")))
        for image, camera, expected in (("meteorA/meadow-00a", normal, 37.1),
                                        ("tiltB/04camera", high, 0.), ("zoomA/02pinch", high, 0.)):
            with self.subTest(image=image):
                tracker = TerrainTracker(atlas, camera)
                pose = tracker.anchor(load(image))
                self.assertIsNotNone(pose)
                self.assertLess(pose.distance(Pose(0., 0., 0.)), 14.)
                self.assertAlmostEqual(pose.yaw, expected, delta=1.)
                self.assertEqual(tracker.source, "map")
