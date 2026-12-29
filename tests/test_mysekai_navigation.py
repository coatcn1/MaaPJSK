from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from project_sekai.mysekai_atlas import NORMAL, OVERHEAD, Features, Fix, Pose, TerrainAtlas, TerrainCamera, register, rotation
from project_sekai.mysekai_motion import GroundSift, MapMemoryError
from project_sekai.mysekai_navigation import FieldNavigator, TerrainTracker, dash_lever, long_stretch
from project_sekai.mysekai_pages import PageWaitTimeout


class MapTests(unittest.TestCase):
    def test_sift_allocation_failure_defers_tiling_until_after_release(self):
        gray = np.random.default_rng(123).integers(0, 256, (416, 510), np.uint8)
        mask = np.full_like(gray, 255)
        mask[:, :125] = 0
        detector = GroundSift(1900, contrastThreshold=.013)
        original = detector.detector
        sizes = []

        def limited(image, region):
            sizes.append(image.size)
            if image.size > 90000:
                error = cv2.error("allocation refused")
                error.code = cv2.Error.StsNoMem
                raise error
            return original.detectAndCompute(image, region)

        detector.detector = Mock()
        detector.detector.detectAndCompute.side_effect = limited
        with self.assertRaises(MapMemoryError):
            detector.extract(gray, mask, moving=True)
        self.assertEqual(sizes, [gray.size])
        points, vectors = detector.extract(gray, mask)
        self.assertEqual(vectors.shape, (len(points), 128))
        self.assertGreater(len(points), 80)
        self.assertTrue(np.all(points[:, 0] >= 124.5))
        self.assertTrue(np.any(points[:, 0] > 300))
        self.assertTrue(np.any(points[:, 1] > 300))
        self.assertLess(max(sizes[1:]), gray.size/3)
        detector.detector.detectAndCompute.side_effect = MemoryError()
        with self.assertRaisesRegex(MapMemoryError, "分块"):
            detector.extract(gray, mask)

    def test_sift_other_opencv_errors_never_switch_modes(self):
        feature = GroundSift(20)
        error = cv2.error("invalid image")
        error.code = cv2.Error.StsBadArg
        feature.detector = Mock()
        feature.detector.detectAndCompute.side_effect = error
        with self.assertRaises(cv2.error):
            feature.extract(None, None)
        self.assertFalse(feature.tiled)

    @staticmethod
    def sample(seed=7):
        rng = np.random.default_rng(seed)
        positions = rng.uniform(-350, 350, (200, 2)).astype(np.float32)
        vectors = rng.random((200, 128), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return Features(positions, vectors)

    def test_overhead_landing_can_match_another_view_of_the_same_spot(self):
        atlas = TerrainAtlas("beach")
        for i in range(5):
            atlas.add(Pose(float(i), 0., 0.), self.sample(10+i))
        view = self.sample()
        atlas.add(Pose(9., 2., 108.), view)
        self.assertIsNone(atlas.locate(view, landing=True))
        tracker = TerrainTracker(atlas)
        tracker.camera.extract = Mock(return_value=view)
        pose = tracker.anchor(object())
        self.assertAlmostEqual(pose.yaw, 108., delta=.1)
        self.assertAlmostEqual(pose.x, 9., delta=.2)
        tracker.camera = TerrainCamera(NORMAL)
        tracker.camera.extract = Mock(return_value=view)
        self.assertIsNone(tracker.anchor(object()))

    @patch("project_sekai.mysekai_atlas.register", return_value=None)
    def test_landing_limits_extra_angles_and_rejects_distant_references(self, align):
        view = self.sample()
        atlas = TerrainAtlas("beach")
        for i, (x, yaw) in enumerate(((0, 179), (6, -179), (9, 30), (11, 36), (20, 79), (25, 142),
                                      (105, 0))):
            atlas.add(Pose(x, 0., yaw), self.sample(i))
        atlas.locate(view, landing=True, limit=1, extra_headings=True)
        self.assertEqual([id(c.args[0]) for c in align.call_args_list], [id(atlas.features[i]) for i in (0, 2, 4)])
        align.reset_mock()
        atlas.locate(view, prior=Pose(0., 0., 0.), limit=1, extra_headings=True)
        self.assertEqual(align.call_count, 1)
        align.reset_mock()
        atlas.locate(view, landing=True, limit=6, extra_headings=True)
        self.assertEqual(align.call_count, 6)

    @patch("project_sekai.mysekai_atlas.register")
    def test_extra_view_cannot_override_a_conflicting_landing(self, align):
        atlas = TerrainAtlas("beach")
        view = self.sample()
        atlas.add(Pose(0., 0., 0.), view)
        atlas.add(Pose(5., 0., 90.), view)
        align.side_effect = [Fix(Pose(0., 0., 0.), n, 600., 1., 1.) for n in (60, 80)]
        self.assertIsNone(atlas.locate(view, landing=True, limit=1, extra_headings=True))
        align.reset_mock()
        align.side_effect = [Fix(Pose(0., 0., 0.), 80, 600., 1., 1.)]
        self.assertEqual(atlas.locate(view, landing=True, limit=1, extra_headings=True).reference, 0)
        align.assert_called_once()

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
        self.task = t = Mock(site="meadow", started=0., deadline=90., report={"events": []})
        t.clock.side_effect = lambda: self.time
        t.pause.side_effect = self.tick
        self.frame = np.zeros((720,1280,3), np.uint8)
        t.wait.return_value = True, self.frame
        t.sample.return_value = self.frame
        t.pages.reward_banner.return_value = None
        t.pages.return_panel.return_value = None
        self.nav = FieldNavigator(t, TerrainAtlas("meadow"))
        self.nav.tracker.pose = Pose(0., 0., 0.)
        self.nav.tracker.update = Mock(return_value=self.nav.pose)
        hud = patch("project_sekai.mysekai_navigation.field_hud", return_value=True)
        self.hud = hud.start()
        self.addCleanup(hud.stop)

    def tick(self, duration):
        self.time += duration

    def test_failed_overhead_landing_gets_one_fresh_pair_without_input(self):
        fresh = self.frame.copy()
        self.task.wait.side_effect = [(True, self.frame), (True, fresh)]
        anchor = self.nav.tracker.anchor = Mock(side_effect=[None, Pose(1., 2., 13.)])
        self.assertEqual(self.nav.locate(), Pose(1., 2., 13.))
        self.assertIs(anchor.call_args.args[0], fresh)
        self.assertEqual(self.task.wait.call_args.kwargs, {"timeout": 5.75})
        self.assertEqual([c.args[0] for c in self.task.event.call_args_list], ["landing_recheck", "position"])
        self.assertFalse(self.task.device.mock_calls)

    def test_failed_landing_recheck_does_not_loop_or_hide_stop(self):
        self.nav.tracker.anchor = Mock(return_value=None)
        for failure in [(True, self.frame.copy()), PageWaitTimeout(), InterruptedError(), TimeoutError()]:
            with self.subTest(failure=type(failure).__name__):
                self.task.wait.reset_mock()
                self.task.wait.side_effect = [(True, self.frame), failure]
                if type(failure) in (InterruptedError, TimeoutError):
                    with self.assertRaises(type(failure)):
                        self.nav.locate()
                else:
                    self.assertIsNone(self.nav.locate())
                self.assertEqual(self.task.wait.call_count, 2)
                self.assertFalse(self.task.device.mock_calls)

    def test_no_landing_recheck_after_camera_change_or_budget_exhaustion(self):
        self.nav.tracker.anchor = Mock(return_value=None)
        for landing, projection, deadline in ((False, OVERHEAD, 90.), (True, NORMAL, 90.), (True, OVERHEAD, .7)):
            self.task.deadline = deadline
            self.nav.tracker.camera = TerrainCamera(projection)
            self.task.wait.reset_mock()
            self.assertIsNone(self.nav.locate(landing=landing))
            self.task.wait.assert_called_once()
            self.task.pause.assert_not_called()

    def test_obstruction_remembers_actual_world_heading_only_until_the_next_move(self):
        self.nav.tracker.pose = Pose(0., 0., 90.)
        self.nav.tracker.update.return_value = self.nav.pose
        self.nav.tracker.follow = Mock(return_value=self.nav.pose)
        self.assertEqual(self.nav.travel([(0., -600.)]), "blocked")
        np.testing.assert_allclose(self.nav.blocked_heading, (0., -1.), atol=.001)
        self.assertEqual(self.nav.travel([(0., 0.)]), "arrived")
        self.assertIsNone(self.nav.blocked_heading)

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

    def test_memory_error_releases_before_recheck_and_preserves_location_gate(self):
        for source, result in (("tracking", "lost"), ("map", "recovered")):
            self.task.reset_mock()
            tracker = self.nav.tracker
            tracker.source = source

            def check_position(frame, limit, *, settle=False, direction=None, tracker=tracker):
                if not settle:
                    raise MapMemoryError("整帧失败")
                if direction is not None:
                    self.task.device.joystick_up.assert_called_once()
                return tracker.pose

            tracker.update = Mock(side_effect=check_position)
            self.assertEqual(self.nav.travel([(170., 0.)], radius=33., picking_up=True), result)
            self.task.device.joystick_move.assert_called_once()
            self.task.device.joystick_up.assert_called_once()
            self.task.event.assert_any_call("tracking_memory", released=True)
            self.assertEqual(tracker.update.call_count, 3)

    def test_release_error_blocks_memory_recovery(self):
        self.nav.tracker.update.side_effect = [self.nav.pose, MapMemoryError("整帧失败")]
        self.task.device.joystick_up.side_effect = RuntimeError("未能松杆")
        with self.assertRaisesRegex(RuntimeError, "未能松杆"):
            self.nav.travel([(170., 0.)], radius=33., picking_up=True)
        self.assertEqual(self.nav.tracker.update.call_count, 2)
        self.task.event.assert_not_called()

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
        for failure in ("down", "screenshot", "interrupt"):
            with self.subTest(failure=failure):
                self.task.device.joystick_down.side_effect = RuntimeError() if failure == "down" else None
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

    def test_scene_recovery_requires_a_new_position_and_never_reuses_an_old_receipt(self):
        self.hud.return_value = False
        self.task.report["events"].append(dict(kind="reward"))
        for source, expected in (("tracking", "lost"), ("edge", "recovered"), ("map", "recovered")):
            with self.subTest(source=source):
                self.nav.tracker.source = source
                self.nav.observe = Mock()
                self.task.device.joystick_up.reset_mock()
                self.assertEqual(self.nav.travel([(150., 0.)], picking_up=True), expected)
                self.assertEqual(self.nav.observe.call_count, 1 if expected == "lost" else 2)
                self.task.device.joystick_up.assert_called_once()
                self.assertTrue(self.task.wait.call_args.kwargs["receipts"])
                self.assertTrue(self.task.wait.call_args.kwargs["verify_stick"])
                self.assertTrue(self.nav.tracker.update.call_args.kwargs["settle"])
        self.task.pages.reward_banner.assert_not_called()
        self.task.device.tap.assert_not_called()
        self.task.device.checked_back.assert_not_called()

    def test_late_obscured_frame_rechecks_stick_but_cannot_resume_on_old_position(self):
        def late():
            self.tick(1.05)
            return None

        self.task.sample.side_effect = late
        self.nav.tracker.source = "map"
        self.assertEqual(self.nav.travel([(150., 0.)]), "lost")
        self.assertEqual(self.nav.tracker.update.call_count, 1)
        self.assertTrue(self.task.wait.call_args.kwargs["verify_stick"])
        self.assertTrue(self.task.wait.call_args.kwargs["dismiss_panels"])
        self.assertEqual(self.task.event.call_args_list[-2].args[0], "tracking_gap")
        self.task.device.joystick_up.assert_called_once()
        self.task.device.tap.assert_not_called()
        self.task.device.checked_back.assert_not_called()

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
