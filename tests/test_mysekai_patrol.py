from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from project_sekai.mysekai_atlas import (Features, OVERHEAD, Pose, TerrainAtlas, TerrainCamera,
                                          edge_translation, register, track_translation)
from project_sekai.mysekai_chest import station_camera
from project_sekai.mysekai_drops import loose_drops, overhead_drops
from project_sekai.mysekai_footprint import Footprint, route_visibility
from project_sekai.mysekai_patrol import (MAPS, PATROLS, MappedPatrol, batch_points, clear_sight,
                                          overhead_camera, revisit_stops, survey_camera, survey_goals)
from project_sekai.mysekai_report import write_route
from project_sekai.mysekai_resources import (cottons, luminous_plants, overhead_barrels,
                                            overhead_rings, overhead_spots, toolboxes)
from project_sekai.mysekai_routes import TerrainGraph, retreat_point, short_retreat, simplify
from project_sekai.mysekai_supplies import (FieldSupplies, Sightings, Supply, ground_kind, scan_supplies,
                                          settled_drops, supply_priority)
from project_sekai.mysekai_vision import dash_state
from scripts.check_mysekai_routes import inspect_route, visible_nodes


ROOT = Path(__file__).resolve().parents[1]


def make_map(points, roads):
    atlas = TerrainAtlas("meadow")
    for x, y in points:
        atlas.add(Pose(x, y, 0.), Features(np.empty((0, 2)), np.empty((0, 128))))
    atlas.edges.update(roads)
    return atlas


class GraphTests(unittest.TestCase):
    def test_replay_never_joins_single_observations_across_breaks_or_long_delays(self):
        points = [(0., 0.), (420., -160.), (160., 420.)]

        def leg(*rows):
            return {"t": rows[-1][0], "path": [{"pose": (0., 0., yaw), "t": t} for t, yaw in rows]}

        self.assertEqual(route_visibility([leg((0, 0), (.24, 0))], points).tolist(), [False, True, False])
        self.assertEqual(route_visibility([leg((0, 90), (.24, 90))], points).tolist(), [False, False, True])
        cases = [[leg((0, 0)), leg((.2, 0))], [leg((0, 0), (1.1, 0))], [leg((1, 0), (1, 0))]]
        for segments in cases:
            self.assertFalse(route_visibility(segments, points).any())

    def test_route_audit_counts_two_views_or_a_confirmed_stop_and_respects_controls(self):
        nodes = [OVERHEAD.ground(*p) for p in [(840, 234), (640, 385), (293, 422), (1124, 490)]]
        self.assertFalse(visible_nodes([(0., 0.)], [], nodes, 0.).any())
        expected = [True, False, False, False]
        self.assertEqual(visible_nodes([(0., 0.)], [0], nodes, 0.).tolist(), expected)
        self.assertEqual(visible_nodes([(0., 0.), (-33., 0.)], [], nodes, 0.).tolist(), expected)
        graph = TerrainGraph(make_map([(0, 0), (298, 0), (298, 290)], [(0, 1), (1, 2)]))
        trial = inspect_route(graph, [(298, 290)], 0.)
        self.assertEqual(trial["distance"], 588)
        self.assertEqual(trial["path"][-1], [298, 290])
        self.assertEqual(len(trial["missed"]) + trial["visible"], trial["nodes"])
        with self.assertRaisesRegex(ValueError, "不连通"):
            inspect_route(graph, [(4400, 3000)], 0.)

    def test_routes_keep_bridge_and_reject_disconnected_area(self):
        points = [(0, 0), (410, 0), (410, 300), (0, 300), (-360, 300)]
        graph = TerrainGraph(make_map(points, [(0, 1), (1, 2), (2, 3)]))
        self.assertEqual(graph.path(points[0], points[3]), points[1:4])
        self.assertEqual(graph.path(points[0], points[4]), [])
        self.assertEqual(graph.path((1500, 1500), points[1]), [])
        self.assertEqual(graph.path(points[0], (1800, -400)), [])
        self.assertFalse(graph.path(points[0], points[3], forbidden={(1, 2)}))
        self.assertFalse(graph.path((42, 0), points[3], forbidden={(0, 1)}))
        self.assertFalse(graph.path((42, 0), points[3], forbidden={(1, 0)}))
        self.assertTrue(graph.path((365, 0), points[3], forbidden={(0, 1)}))
        distance, joint, *_ = graph.nearest_lane((120, 41))
        self.assertAlmostEqual(distance, 41.)
        np.testing.assert_allclose(joint, (120., 0.))

    def test_meadow_tree_bend_stays_open_when_both_old_lanes_are_blocked(self):
        atlas = TerrainAtlas.load(MAPS/"meadow.npz", "meadow")
        original = len(atlas.poses)
        graph = TerrainGraph(atlas)
        self.assertEqual(len(atlas.poses), original)
        self.assertEqual(len(graph.points), original+3)
        self.assertEqual(len(graph.roads), len(atlas.edges)+4)
        self.assertTrue(all(len(graph.adjacency[i]) == 2 for i in range(original, original+3)))
        goal = (-1148., 1505.)
        bend = (-1208., 1690.)
        closed = {(69, 70), (187, 188)}
        for here in ((-858.4, 2044.6), (-897., 2067.), (-1034.4, 1916.8), (0., 0.)):
            with self.subTest(here=here):
                for blocked in (set(), closed):
                    path = graph.path(here, goal, forbidden=blocked)
                    self.assertIn(bend, path)
                    self.assertLess(math.dist(path[-1], goal), 5.)
                inner = {(original+1, original)}
                fallback = graph.path(here, goal, forbidden=inner)
                self.assertTrue(fallback)
                self.assertNotIn(bend, fallback)
                self.assertFalse(graph.path(here, goal, forbidden=closed | inner))

    def test_tree_bend_requires_matching_meadow_survey_and_complete_junctions(self):
        atlas = TerrainAtlas.load(MAPS/"meadow.npz", "meadow")
        atlas.site = "flowers"
        self.assertEqual(len(TerrainGraph(atlas).points), len(atlas.poses))
        atlas.site = "meadow"
        for edge in ((68, 69), (69, 70), (70, 71), (187, 188)):
            with self.subTest(edge=edge):
                atlas.edges.remove(edge)
                graph = TerrainGraph(atlas)
                self.assertEqual(len(graph.points), len(atlas.poses))
                self.assertFalse(graph.congested)
                atlas.edges.add(edge)

    def test_shortening_preserves_turns_and_avoids_long_touch(self):
        straight = [(0, 0), (320, 8), (630, -12), (940, 1)]
        self.assertEqual(simplify(straight), [straight[0], straight[-1]])
        self.assertEqual(len(simplify([(0, 0), (350, 0), (0, 0)])), 3)
        self.assertEqual(batch_points([(0, 0), (810, 0), (1440, 0), (2200, 0)]), [(810, 0), (1440, 0)])
        self.assertEqual(batch_points([(0, 0), (2200, 0)]), [(1830., 0.)])
        route = batch_points([(-2, 0), (0, 0), (1600, 0)], limit=1520.)
        self.assertEqual(route, [(0, 0), (1518., 0.)])

    def test_obstruction_closes_the_road_ahead_not_the_incoming_segment(self):
        points = [(0, 0), (200, 0), (400, 0), (600, 0), (200, 300), (600, 300)]
        roads = [(0, 1), (1, 2), (2, 3), (1, 4), (4, 5), (5, 3)]
        graph = TerrainGraph(make_map(points, roads))
        position = (175., 3.)
        self.assertEqual(graph.nearest_lane(position)[2:], (0, 1))
        self.assertEqual(graph.blocked_edge(position, points[3]), (1, 2))
        detour = graph.path(position, points[3], forbidden={(1, 2)})
        self.assertIn((200., 300.), detour)
        self.assertEqual(graph.blocked_edge((298., 0.), points[3]), (1, 2))
        self.assertIsNone(graph.blocked_edge(points[0], (3000., 0.)))

    def test_rain_beach_retreat_uses_measured_path_even_on_a_single_long_segment(self):
        graph = TerrainGraph(TerrainAtlas.load(MAPS/"beach.npz", "beach"))
        goal = PATROLS["beach"][0]
        history = [(598., -420.), (646., -455.), (694., -489.), (742., -523.), (790., -558.),
                   (848., -599.), (908., -642.), (922., -654.), (926., -664.), (912., -673.)]
        self.assertEqual(len(graph.path((2., 0.), goal)), 1)
        edge = graph.blocked_edge(history[-1], goal)
        back = retreat_point(history)
        self.assertEqual(back, (694., -489.))
        detour = graph.path(back, goal, forbidden={edge})
        self.assertLess(math.dist(detour[0], (944., -560.)), 4.)
        self.assertIsNone(retreat_point(history[-3:]))
        self.assertIsNone(retreat_point([(8., 50.), (740., 0.)]))
        self.assertIsNone(retreat_point([(0., 0.), (135., 0.), (135., 120.)]))

    def test_collision_only_groups_overlapping_roads_in_the_direction_of_motion(self):
        points = [(0, 0), (280, 0), (240, 18), (15, 18), (0, 72), (220, 72),
                  (100, -105), (100, 124), (99, 2), (270, 2), (-250, 0)]
        graph = TerrainGraph(make_map(points, [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (0, 10)]))
        for heading in (None, (0., 1.), (-1., 0.)):
            self.assertEqual(graph.blocked_lanes((0., 0.), (0, 1), heading), {(0, 1)})
        self.assertEqual(graph.blocked_lanes((0., 0.), (0, 1), (1., 0.)), {(0, 1), (2, 3)})
        self.assertEqual(graph.blocked_lanes((0., 0.), (6, 7), (1., 0.)), {(6, 7)})

    def test_short_retreat_uses_only_continuous_entry_in_the_new_road(self):
        history = [(0., 100.), (0., 58.), (3., 10.), (0., 0.)]
        self.assertEqual(short_retreat(history, [(0., 30.), (20., 301.)]), history[0])
        for road in ([], [(0., 100.)], [(0., 420.)], [(305., 0.)], [(0., -200.)]):
            self.assertIsNone(short_retreat(history, road))
        for trace in (history[::3], [(0., 135.), (0., 9.), (0., 0.)],
                      [(0., 123.), (80., 60.), (0., 0.)], [(0., 100.), (0., 151.), (0., 0.)],
                      [(0., 170.), (0., 80.), (0., 0.)]):
            self.assertIsNone(short_retreat(trace, [(0., 290.)]))

    def test_box_recalculates_only_connected_routes_and_never_forgets_a_blockage(self):
        points = [(0, 0), (410, 0), (820, 0), (0, 300), (410, 300), (820, 300)]
        graph = TerrainGraph(make_map(points, [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (2, 5)]))
        route = graph.path(points[0], points[2])
        self.assertEqual(route, [points[2]])
        alternate = graph.avoid_boxes(points[0], points[2], route, [points[1]])
        self.assertEqual(alternate, [points[3], points[5], points[2]])
        for boxes in ([points[2]], [points[3]], [points[1], points[4]], []):
            self.assertEqual(graph.avoid_boxes(points[0], points[2], route, boxes), route)
        self.assertEqual(graph.avoid_boxes(points[0], points[2], route, [points[1]], forbidden={(3, 4)}), route)

    def test_packed_map_reloads_without_images_and_preserves_geometry(self):
        rng = np.random.default_rng(10)
        atlas = TerrainAtlas("flowers")
        desc = rng.random((182, 128), dtype=np.float32)
        desc /= np.linalg.norm(desc, axis=1, keepdims=True)
        f = Features(rng.uniform(-325, 325, (182, 2)).astype(np.float32), desc)
        atlas.add(Pose(0., 0., 29.), f)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"packed.npz"
            atlas.save(path, compact=True)
            with np.load(path, allow_pickle=False) as stored:
                self.assertEqual(set(stored.files), {"version", "site", "poses", "lengths", "points", "vectors", "links"})
                self.assertEqual(stored["vectors"].shape, (182, 64))
            check = TerrainAtlas.load(path, "flowers")
            fix = check.locate(f, landing=True)
            self.assertIsNotNone(fix)
            self.assertAlmostEqual(fix.pose.yaw, 29., delta=.15)
            self.assertLess(math.hypot(fix.pose.x, fix.pose.y), 1.)

    def test_all_bundled_patrol_waypoints_are_reachable(self):
        for site, goals in PATROLS.items():
            with self.subTest(site=site):
                atlas = TerrainAtlas.load(MAPS/(site+".npz"), site)
                graph = TerrainGraph(atlas)
                self.assertGreater(len(atlas.poses), 10)
                position = (0., 0.)
                for goal in goals:
                    route = graph.path(position, goal)
                    self.assertTrue(route, goal)
                    self.assertLess(math.dist(route[-1], goal), 160.)
                    position = route[-1]

    def test_translation_uses_evidence_not_direction_for_displacement(self):
        rng = np.random.default_rng(33)
        points = rng.uniform(-295, 295, (92, 2)).astype(np.float32)
        feat = rng.random((92, 128), dtype=np.float32)
        ref = Features(points, feat)
        view = Features(points-(70, 85), feat)
        fixed = track_translation(ref, view, 160., (.6, .8))
        np.testing.assert_allclose(fixed.pose.data(), [70., 85., 0.])
        self.assertIsNone(track_translation(ref, view, 160., (-.6, -.8)))
        self.assertIsNone(track_translation(ref, view, 40.))
        self.assertEqual(track_translation(ref, ref, 220., (1., 0.)).pose.data(), [0., 0., 0.])
        other = points.copy()
        other[:46, 0] += 88
        other[46:, 0] -= 88
        self.assertIsNone(track_translation(ref, Features(other, feat), 120.))


class PatrolTests(unittest.TestCase):
    def test_luminous_plant_needs_individual_petals_not_a_mossy_stone(self):
        for flowers in (False, True):
            scene = np.full((360, 640, 3), (83, 170, 73), np.uint8)
            cv2.circle(scene, (245, 137), 19, (155, 179, 171) if flowers else (178, 214, 221), -1)
            if not flowers:
                cv2.circle(scene, (248, 139), 6, (97, 188, 143), -1)
            for angle in np.arange(8)*math.pi/4.:
                point = (245+round(math.cos(angle)*12), 137+round(math.sin(angle)*12))
                if flowers:
                    cv2.circle(scene, point, 5, (203, 208, 198), -1)
                cv2.circle(scene, point, 2, (243, 235, 200) if flowers else (189, 215, 219), -1)
            frame = cv2.resize(scene, (1280, 720), interpolation=cv2.INTER_NEAREST)
            self.assertEqual(bool(luminous_plants(frame)), flowers)

    def test_meadow_tree_on_two_surveys_is_one_obstruction_and_replans_from_last_entry(self):
        task = Mock(site="meadow")
        patrol = MappedPatrol(task, Mock())
        patrol.graph = graph = TerrainGraph(TerrainAtlas.load(MAPS/"meadow.npz", "meadow"))
        goal = PATROLS["meadow"][2]
        trace = [(-2500., 758.1), (-2499.5, 719.1), (-2499.2, 677.6), (-2500.6, 667.1),
                 (-2505.3, 661.8), (-2510.1, 661.1), (-2509.8, 668.2)]
        nav = patrol.nav = Mock(pose=Pose(*trace[0], 56.58), last_path=trace, blocked_heading=(.05, -.999))
        patrol.supplies = Mock()
        patrol.gather_nearby = Mock(return_value="clear")
        patrol.check_boxes = Mock()
        moves = []

        def travel(points, **kwargs):
            moves.append((points, kwargs["radius"]))
            if len(moves) == 1:
                nav.pose = Pose(*trace[-1], 56.58)
                return "blocked"
            nav.pose = Pose(*points[-1], 56.58)
            return "arrived"

        nav.travel.side_effect = travel
        self.assertEqual(patrol.navigate(goal), "arrived")
        self.assertEqual(patrol.forbidden, {(93, 94), (205, 206)})
        self.assertEqual(patrol.obstructions, {"meadow": 1})
        self.assertEqual(moves[1], ([trace[0]], 45.))
        self.assertLess(math.dist(moves[2][0][1], (-2232., 1054.)), 2.)
        self.assertFalse(nav.allow_dash)
        task.evidence.assert_called_once_with("meadow-blocked-1")

    def test_obstruction_budget_stays_with_the_site_and_cannot_trigger_a_third_retreat(self):
        patrol = MappedPatrol(Mock(site="flowers"), Mock())
        patrol.nav = Mock(pose=Pose(0., 0., 0.))
        patrol.nav.travel.return_value = "blocked"
        patrol.graph = TerrainGraph(make_map([(0, 0), (300, 0)], [(0, 1)]))
        patrol.obstructions["flowers"] = 2
        patrol.gather_nearby = Mock(return_value="clear")
        patrol.check_boxes = Mock()
        self.assertEqual(patrol.navigate((300., 0.)), "blocked")
        patrol.nav.travel.assert_called_once()
        self.assertFalse(patrol.forbidden)

    def test_overhead_glow_excludes_an_open_lid_in_sunset_but_not_the_closed_box(self):
        frame = np.full((720, 1280, 3), (83, 119, 107), np.uint8)
        cv2.rectangle(frame, (670, 278), (770, 363), (255, 223, 218), -1)
        cv2.rectangle(frame, (676, 301), (764, 347), (203, 109, 137), -1)
        target, = overhead_spots(frame)
        self.assertLess(math.hypot(target.x-720, target.y-320), 5)
        cv2.rectangle(frame, (676, 225), (764, 277), (203, 144, 161), -1)
        for angle, exposure in ((0, 1.), (7, 1.), (0, .90), (0, 1.05)):
            transform = cv2.getRotationMatrix2D((720, 320), angle, 1.)
            view = cv2.warpAffine(frame, transform, (1280, 720))
            view = np.clip(np.rint(view * exposure), 0, 255).astype(np.uint8)
            with self.subTest(angle=angle, exposure=exposure):
                self.assertEqual(overhead_spots(view), [])

    def test_sunset_glint_keeps_the_blue_rim_but_not_a_solid_purple_lid(self):
        frame = np.full((720, 1280, 3), (89, 153, 199), np.uint8)
        cv2.ellipse(frame, (820, 276), (53, 48), 0, 0, 360, (211, 145, 180), 7)
        self.assertFalse(overhead_spots(frame))
        memory = Sightings("ruins")
        self.assertFalse(memory.observe(frame, Pose(0, 0, 0), "夕焼け"))
        confirmed = memory.observe(frame.copy(), Pose(0, 0, 0), "夕焼け")
        self.assertEqual([s.name for s in confirmed], ["发光地面"])
        cv2.rectangle(frame, (784, 242), (856, 310), (203, 109, 137), -1)
        self.assertFalse(overhead_spots(frame, sunset=True))

    def test_pink_navigation_arrow_on_warm_sand_is_not_loot(self):
        frame = np.full((720, 1280, 3), (134, 156, 195), np.uint8)
        cv2.fillConvexPoly(frame, np.array([[864, 130], [840, 170], [887, 173]], np.int32), (247, 173, 213))
        self.assertFalse(loose_drops(frame))

    def test_arrival_reuses_only_the_registered_pair_for_observation(self):
        task = Mock(site="meadow", previous_frame=object(), last_frame=object())
        nav = Mock(pose=Pose(10., 50., 0.))
        nav.tracker.last_frame = task.last_frame
        field = FieldSupplies(task, nav, Mock())
        with patch.object(field, "watch") as watch:
            self.assertTrue(field.scan(after_move=True))
            self.assertEqual([c.args[0] for c in watch.call_args_list], [task.previous_frame, task.last_frame])
            task.wait.assert_not_called()
            nav.tracker.update.assert_not_called()
            task.wait.return_value = (True, object())
            self.assertTrue(field.scan())
            task.last_frame = object()
            self.assertTrue(field.scan(after_move=True))
            self.assertEqual(task.wait.call_count, 2)
            self.assertEqual(nav.tracker.update.call_count, 2)

    def test_low_energy_routes_only_to_affordable_objects_including_loose_drops(self):
        task = Mock(site="beach", report={"energy_percent": 1, "mode": "daily"})
        patrol = MappedPatrol(task, Mock())
        for site, name in (("ruins", "音色波纹"), ("beach", "漂流桶"),
                           ("flowers", "遗留掉落"), ("meadow", "工具箱")):
            memo = patrol.history[site] = Sightings(site)
            memo.pending.append(Supply(name, (120., 10.), .85))
        self.assertEqual(patrol.revisit_order(PATROLS), ["flowers", "meadow"])
        task.report.update(energy_percent=0)
        self.assertEqual(patrol.revisit_order(PATROLS), ["flowers"])
        task.report.update(energy_percent=15, mode="gather_reserve")
        self.assertNotIn("ruins", patrol.revisit_order(PATROLS))
        self.assertIn("beach", patrol.revisit_order(PATROLS))

    def test_odd_energy_can_pair_ground_light_with_a_plant_without_hiding_rare_items(self):
        report = {"energy_percent": 7}
        self.assertLess(supply_priority(report, "发光植株"), supply_priority(report, "发光地面"))
        self.assertLess(supply_priority(report, "发光地面"), supply_priority(report, "棉花"))
        report["energy_percent"] = 2
        self.assertTrue(math.isinf(supply_priority(report, "发光地面")))
        self.assertTrue(math.isfinite(supply_priority(report, "棉花")))

    def test_ground_hints_require_weather_and_never_create_supplies_by_themselves(self):
        report = {"weather": "満月", "energy_percent": 7}
        weather = ground_kind("ruins", (-966, -380), "満月")
        parts = ground_kind("ruins", (-85, 300), "満月")
        self.assertEqual(ground_kind("flowers", (10, 20), "雷"), weather)
        self.assertEqual(ground_kind("ruins", (-966, -380), "雨の夜"), "发光地面")
        self.assertEqual(ground_kind("ruins", (900, -500), "満月"), "发光地面")
        self.assertLess(supply_priority(report, weather), supply_priority(report, "发光地面"))
        self.assertLess(supply_priority(report, "发光地面"), supply_priority(report, parts))
        self.assertLess(supply_priority(report, weather), supply_priority(report, "漂流桶"))
        report.update(mode="gather_reserve", energy_percent=13)
        self.assertTrue(all(math.isinf(supply_priority(report, n)) for n in (weather, parts)))
        blank = np.zeros((720, 1280, 3), np.uint8)
        self.assertFalse(list(scan_supplies(blank, Pose(-966, -380, 0.), "ruins", "満月")))

    def test_rain_visits_clover_sectors_first_without_losing_fallback_or_changing_pickup(self):
        for site, start in (("meadow", (308, 1046)), ("flowers", (-60, -349))):
            plan = survey_goals(site, {"weather": "雨の夜", "mode": "daily"})
            self.assertEqual(plan[0], start)
            self.assertCountEqual(plan, PATROLS[site])
            self.assertEqual(survey_goals(site, {"weather": "雨", "mode": "pickup"}), PATROLS[site])
            self.assertEqual(survey_goals(site, {"weather": "水中"}), PATROLS[site])

    def test_only_new_clover_receipt_ends_priority_survey(self):
        for mode, expected in (("gather", 2), ("pickup", 3)):
            receipt = dict(kind="material", name="四葉のクローバー", amount=1)
            task = Mock(site="meadow", deadline=500., report=dict(weather="雨", mode=mode, events=[receipt]))
            task.clock.return_value = 12.
            patrol = MappedPatrol(task, Mock(actions=0, end_search=False))
            patrol.history["meadow"] = Sightings("meadow")
            patrol.nav = Mock(pose=Pose(0., 0., 0.))
            goals = PATROLS["meadow"][:3]

            def navigate(goal):
                if goal == goals[1]:
                    task.report["events"].append(receipt.copy())
                return "arrived"

            with patch.object(patrol, "enter", return_value=True), patch.object(patrol, "navigate", side_effect=navigate) as go:
                patrol.survey("meadow", goals=goals)
                self.assertEqual(go.call_count, expected)

    def test_late_receipt_on_return_to_road_never_repeats_the_interaction(self):
        task = Mock(site="meadow", deadline=500.)
        task.clock.return_value = 10.
        patrol = MappedPatrol(task, Mock(actions=0, end_search=False))
        patrol.nav = Mock(pose=Pose(0., 0., 0.))
        patrol.nav.travel.return_value = "arrived"
        patrol.graph = Mock()
        patrol.graph.nearest_lane.return_value = (209.,)
        patrol.supplies = Mock()
        patrol.supplies.near.side_effect = [[Supply("发光植株", (0., 17.), .9)], []]
        patrol.supplies.collect.return_value = "unconfirmed"
        task.note_materials.return_value = True
        self.assertEqual(patrol.gather_nearby(), "clear")
        patrol.supplies.collect.assert_called_once()
        task.note_materials.assert_called_once_with(settle=True)
        task.log.assert_not_called()

    def test_unknown_start_waits_for_departure_then_retries_once_without_blind_walking(self):
        task = Mock(site="beach", deadline=500.)
        task.clock.return_value = 12.
        patrol = MappedPatrol(task, Mock(actions=0, end_search=False))
        with patch.object(patrol, "enter", return_value=False) as enter, patch.object(patrol, "navigate") as go:
            patrol.survey("beach")
            self.assertEqual(patrol.unfinished["beach"], PATROLS["beach"])
            patrol.resume()
            self.assertEqual(enter.call_count, 1)
            task.site = "flowers"
            patrol.resume()
            patrol.resume(last=True)
            self.assertEqual(enter.call_count, 2)
            self.assertFalse(patrol.unfinished)
            go.assert_not_called()
            task.travel.assert_not_called()

    def test_lost_under_trees_resumes_only_unfinished_goals_after_another_area_once(self):
        task = Mock(site="meadow", deadline=500., report={"weather": "雨"})
        task.clock.return_value = 10.
        patrol = MappedPatrol(task, Mock(actions=0, end_search=False))
        patrol.history["meadow"] = Sightings("meadow")
        goals = PATROLS["meadow"][:3]

        def landing(site):
            patrol.nav = Mock(pose=Pose(0., 0., 0.))
            task.site = site
            return True

        with patch.object(patrol, "enter", side_effect=landing) as enter, \
                patch.object(patrol, "navigate", side_effect=["arrived", "lost", "arrived", "blocked"]) as go:
            patrol.survey("meadow", goals=goals)
            self.assertIsNone(patrol.nav)
            self.assertEqual(patrol.unfinished["meadow"], goals[1:])
            patrol.resume()
            self.assertEqual(enter.call_count, 1)
            task.site = "flowers"
            patrol.resume()
            patrol.resume(last=True)
            self.assertEqual(enter.call_count, 2)
            self.assertEqual([call.args[0] for call in go.call_args_list], [goals[0], goals[1], *goals[1:]])
            self.assertFalse(patrol.unfinished)
            task.travel.assert_not_called()

    def test_resumed_progress_shows_the_original_goal_number(self):
        task = Mock(site="meadow", deadline=500., report={"weather": "虹"})
        task.clock.return_value = 10.
        patrol = MappedPatrol(task, Mock(actions=0, end_search=False))
        patrol.nav = Mock(pose=Pose(2., 2., 0.))
        patrol.history["meadow"] = Sightings("meadow")
        with patch.object(patrol, "enter", return_value=True), patch.object(patrol, "navigate", return_value="arrived"):
            patrol.survey("meadow", goals=PATROLS["meadow"][-1:], resuming=True)
        self.assertIn("原野巡路 17/17", task.log.call_args_list[0].args[0])
        self.assertFalse(patrol.nav.allow_dash)

    def test_last_area_requires_energy_time_and_verified_departure_before_return(self):
        task = Mock(site="flowers", deadline=500.)
        task.clock.return_value = 375.
        harvest = Mock(actions=1, end_search=False)
        patrol = MappedPatrol(task, harvest)
        goals = PATROLS["flowers"][-2:]
        patrol.unfinished["flowers"] = goals
        with patch.object(patrol, "survey") as survey:
            patrol.resume(last=True)
            task.clock.return_value = 50.
            harvest.end_search = True
            patrol.resume(last=True)
            task.travel.assert_not_called()
            survey.assert_not_called()
            harvest.end_search = False
            patrol.resume(last=True)
            task.travel.assert_called_once_with("garden")
            survey.assert_called_once_with("flowers", goals=goals, resuming=True)

    def test_revisit_prefers_reachable_route_over_straight_line_across_river(self):
        points = [(0, 0), (430, 0), (430, 270), (0, 270), (-400, 0), (-250, 330), (-470, 330)]
        patrol = MappedPatrol(Mock(), Mock())
        patrol.graph = TerrainGraph(make_map(points, [(0, 1), (1, 2), (2, 3), (0, 4), (5, 6)]))
        patrol.nav = Mock(pose=Pose(0., 0., 0.))
        memory = Sightings("flowers")
        across = Supply("棉花", points[3], .94)
        nearby = Supply("棉花", points[4], .85)
        unreachable = Supply("发光植株", points[5], .91)
        memory.pending.extend((unreachable, across, nearby))
        self.assertEqual(patrol.revisit_goal(memory), (nearby, points[4]))
        rare = Supply("发光植株", points[3], .91)
        memory.pending.append(rare)
        self.assertEqual(patrol.revisit_goal(memory), (rare, points[3]))
        patrol.forbidden.add((1, 2))
        self.assertEqual(patrol.revisit_goal(memory), (nearby, points[4]))
        memory.pending = [unreachable]
        self.assertIsNone(patrol.revisit_goal(memory))

    def test_rain_saves_energy_for_rare_plants_before_revisiting_glowing_ground(self):
        task = Mock(report={})
        patrol = MappedPatrol(task, Mock(actions=0))
        patrol.nav = Mock()
        patrol.history["flowers"] = Sightings("flowers")
        with patch.object(patrol, "ready", return_value=True), patch.object(patrol, "enter", return_value=True):
            for weather in ("雨", "雨の夜", "流星群", None):
                task.report["weather"] = weather
                patrol.survey("flowers", goals=())
                self.assertEqual(patrol.priority, 0 if weather in ("雨", "雨の夜") else 1)

    def test_camera_checks_only_outdoor_and_foreground(self):
        task = Mock(site="garden")
        with self.assertRaises(RuntimeError):
            overhead_camera(task)
        task.device.checked_swipe.assert_not_called()
        task.site = "beach"
        task.wait.side_effect = [None, InterruptedError()]
        with self.assertRaises(InterruptedError):
            overhead_camera(task)
        task.device.checked_swipe.assert_called_once_with(872, 118, 872, 414, 455)

    def test_departure_cannot_fall_back_to_walking_without_a_fix(self):
        task = Mock(site="garden", deadline=560.)
        task.clock.return_value = 0.
        task.travel.side_effect = lambda name: setattr(task, "site", name)
        patrol = MappedPatrol(task, Mock(end_search=False, actions=0))
        atlas = make_map([(0, 0), (360, 0)], [(0, 1)])
        with patch.object(TerrainAtlas, "load", return_value=atlas), \
                patch("project_sekai.mysekai_patrol.FieldNavigator") as factory:
            factory.return_value.locate.return_value = None
            patrol.survey("meadow")
        task.device.joystick_down.assert_not_called()
        task.move.assert_not_called()
        task.device.tap.assert_not_called()

    def test_camera_uses_measured_heading_after_each_swipe(self):
        task = Mock(site="meadow")
        nav = Mock(pose=Pose(0., 0., 0.))
        nav.tracker.camera.projection = OVERHEAD
        nav.tracker.atlas.site = task.site
        nav.tracker.support = 81
        fixes = iter((Pose(6., 2., 41.5), Pose(8., 3., 57.7)))

        def locate(*, landing):
            self.assertTrue(landing)
            nav.pose = next(fixes)
            return nav.pose

        nav.locate.side_effect = locate
        self.assertTrue(survey_camera(task, nav))
        swipes = task.device.checked_swipe.call_args_list
        self.assertEqual([s.args[2]-s.args[0] for s in swipes], [610, 229])
        self.assertEqual(task.foreground.call_count, 2)
        self.assertTrue(survey_camera(task, nav))
        self.assertEqual(task.device.checked_swipe.call_count, 2)
        self.assertEqual(nav.pose.yaw, 57.7)

    def test_unconfirmed_camera_restores_once_and_rejects_a_displaced_fix(self):
        task = Mock(site="beach")
        nav = Mock(pose=Pose(0., 0., -35.))
        nav.tracker.camera.projection = OVERHEAD
        nav.tracker.atlas.site = task.site
        nav.tracker.support = 82
        nav.locate.side_effect = [None, Pose(350., 0., -35.)]
        self.assertFalse(survey_camera(task, nav))
        a, b = task.device.checked_swipe.call_args_list
        self.assertLess(a.args[2]-a.args[0], 0)
        self.assertEqual(a.args[2]-a.args[0], b.args[0]-b.args[2])
        task.device.joystick_down.assert_not_called()
        nav.pose = Pose(203., 0., 2.)
        self.assertTrue(survey_camera(task, nav))
        task.site = "garden"
        self.assertFalse(survey_camera(task, nav))
        self.assertEqual(task.device.checked_swipe.call_count, 2)

    def test_observations_require_matching_world_coordinates_and_single_collection(self):
        sightings = Sightings("flowers")
        a = Supply("发光地面", (55., -115.), .81)
        b = Supply("发光地面", (163., -115.), .79)
        better = Supply("发光地面", (57., -118.), .87)
        with patch("project_sekai.mysekai_supplies.scan_supplies",
                   side_effect=[[a], [b], [a], [better], [a], [a], [a]]):
            for _ in range(3):
                sightings.observe(None, None)
            self.assertEqual(sightings.pending, [])
            sightings.observe(None, None)
            self.assertEqual(sightings.pending, [better])
            sightings.skip(better.point)
            for _ in range(3):
                sightings.observe(None, None)
            self.assertEqual(sightings.pending, [])

    def test_ordinary_cotton_deferred_and_energy_guard_stops_interaction(self):
        task = Mock(site="meadow")
        nav = Mock(pose=Pose(0., 0., 0.))
        harvest = Mock(end_search=True)
        supplies = FieldSupplies(task, nav, harvest)
        close = Supply("棉花", (61., 20.), .92)
        rare = Supply("发光地面", (335., 135.), .73)
        supplies.sightings.pending.extend((close, rare))
        supplies.sightings.confirmed = {close: 0, rare: 0}
        self.assertEqual(supplies.near(1), [rare])
        self.assertEqual(supplies.near(), [rare, close])
        self.assertEqual(supplies.collect(rare), "skip")
        harvest.interact.assert_not_called()
        nav.travel.assert_not_called()

    def test_no_hand_refuses_nearby_tool_or_invisible_interaction(self):
        task = Mock(site="beach")
        nav = Mock(pose=Pose(0., 0., 0.))
        harvest = Mock(end_search=False)
        supplies = FieldSupplies(task, nav, harvest)
        target = Supply("工具箱", (15., 17.), .86)
        supplies.sightings.pending.append(target)
        supplies.sightings.confirmed[target] = 0
        with patch.object(supplies, "scan", return_value=True), \
                patch("project_sekai.mysekai_supplies.hand_button", return_value=None):
            self.assertEqual(supplies.collect(target), "skip")
        harvest.interact.assert_not_called()
        nav.travel.assert_not_called()

    def test_leftover_material_only_walks_even_beside_a_hand_button(self):
        task = Mock(site="ruins")
        nav = Mock(pose=Pose(0., 0., 0.))
        harvest = Mock(end_search=False)
        supplies = FieldSupplies(task, nav, harvest)
        target = Supply("遗留掉落", (35., 17.), .9)
        other = Supply("遗留掉落", (135., 17.), .9)
        supplies.sightings.pending.extend((target, other))
        supplies.sightings.confirmed.update({target: 0, other: 0})
        with patch.object(supplies, "pickup", return_value="receipt") as pickup, \
                patch("project_sekai.mysekai_supplies.hand_button", return_value=(1150, 550)):
            self.assertEqual(supplies.collect(target), "receipt")
            self.assertEqual(supplies.collect(target), "skip")
            self.assertEqual(supplies.collect(other), "skip")
        pickup.assert_called_once_with(target)
        harvest.interact.assert_not_called()
        task.device.tap.assert_not_called()

    def test_hand_at_neighboring_plant_does_not_spend_energy(self):
        task = Mock(site="flowers", report={"events": []})
        nav = Mock(pose=Pose(0., 0., 0.))
        nav.travel.return_value = "blocked"
        harvest = Mock(end_search=False)
        supplies = FieldSupplies(task, nav, harvest)
        target = Supply("发光植株", (121., 12.), .93)
        supplies.sightings.pending.append(target)
        supplies.sightings.confirmed[target] = 0
        with patch.object(supplies, "scan", return_value=True), \
                patch("project_sekai.mysekai_supplies.hand_button", return_value=(1050, 535)):
            self.assertEqual(supplies.collect(target), "blocked")
        nav.travel.assert_called_once()
        harvest.interact.assert_not_called()

    def test_failed_approach_gets_one_retry_after_two_fresh_observations(self):
        for failure in ("lost", "blocked"):
            with self.subTest(failure=failure):
                task = Mock(site="beach", report={"mode": "gather", "energy_percent": 91})
                nav = Mock(pose=Pose(2552., 703., 108.61))
                nav.travel.return_value = failure
                harvest = Mock(end_search=False)
                supplies = FieldSupplies(task, nav, harvest)
                memory = supplies.sightings
                barrel = Supply("漂流桶", (2829., 643.), .93)
                with patch("project_sekai.mysekai_supplies.scan_supplies", return_value=[barrel]), \
                        patch.object(supplies, "scan", return_value=True):
                    for _ in range(2):
                        memory.observe(None, nav.pose)
                    self.assertEqual(supplies.collect(barrel), failure)
                    self.assertIn(barrel, memory.pending)
                    self.assertEqual(supplies.near(), [])
                    memory.new_visit()
                    memory.observe(None, nav.pose)
                    self.assertEqual(supplies.near(), [])
                    memory.observe(None, nav.pose)
                    self.assertEqual(supplies.near(), [barrel])
                    self.assertEqual(supplies.collect(barrel), failure)
                    memory.new_visit()
                    for _ in range(2):
                        memory.observe(None, nav.pose)
                    self.assertNotIn(barrel, memory.pending)
                self.assertEqual(nav.travel.call_count, 2)
                harvest.interact.assert_not_called()

    def test_lost_position_after_harvest_cannot_reopen_the_same_target(self):
        task = Mock(site="beach", report={"mode": "gather", "energy_percent": 91})
        harvest = Mock(end_search=False, actions=0)
        supplies = FieldSupplies(task, Mock(pose=Pose(2800., 650., 0.)), harvest)
        barrel = Supply("漂流桶", (2829., 643.), .93)
        memory = supplies.sightings
        memory.pending.append(barrel)
        memory.confirmed[barrel] = 0
        with patch.object(supplies, "scan", return_value=True), \
                patch("project_sekai.mysekai_supplies.hand_button", return_value=(1058, 535)), \
                patch.object(supplies, "pickup", return_value="lost"):
            self.assertEqual(supplies.collect(barrel), "lost")
            self.assertEqual(supplies.collect(barrel), "skip")
            self.assertNotIn(barrel, memory.pending)
        harvest.interact.assert_called_once()

    def test_pickup_only_rejects_regular_targets_even_if_visible_underfoot(self):
        task = Mock(site="meadow", report={"mode": "pickup"})
        nav = Mock(pose=Pose(0., 0., 0.))
        field = FieldSupplies(task, nav, Mock(end_search=False))
        ordinary = Supply("发光地面", (17., 15.), .94)
        with patch("project_sekai.mysekai_supplies.overhead_spots") as spots, \
                patch("project_sekai.mysekai_supplies.loose_drops", return_value=[]):
            field.watch(None, nav.pose)
            spots.assert_not_called()
        field.sightings.pending.append(ordinary)
        field.sightings.confirmed[ordinary] = 1
        self.assertEqual(field.collect(ordinary), "skip")
        field.harvest.interact.assert_not_called()
        nav.travel.assert_not_called()
        task.device.tap.assert_not_called()

    def test_vanished_loose_drop_does_not_move_to_a_stale_world_position(self):
        task = Mock(site="ruins", report={"events": []})
        nav = Mock(pose=Pose(0., 0., 0.))
        supplies = FieldSupplies(task, nav, Mock(end_search=False))
        target = Supply("遗留掉落", (310., -20.), .91)
        with patch("project_sekai.mysekai_supplies.settled_drops", return_value=[]):
            self.assertEqual(supplies.pickup(target), "unconfirmed")
        nav.travel.assert_not_called()
        task.device.tap.assert_not_called()

    def test_skipping_a_plant_does_not_hide_new_drops_at_its_foot(self):
        seen = Sightings("flowers")
        plant = Supply("发光植株", (51., -20.), .85)
        orb = Supply("遗留掉落", (39., -7.), .93)
        seen.skip(plant.point)
        with patch("project_sekai.mysekai_supplies.scan_supplies", return_value=[plant, orb]):
            for _ in range(2):
                seen.observe(None, None)
            self.assertEqual(seen.pending, [orb])
            seen.skip(orb.point, loose=True)
            seen.observe(None, None)
            self.assertFalse(seen.pending)

    def test_weather_pile_memory_precedes_ordinary_ground_on_return(self):
        patrol = MappedPatrol(Mock(site="ruins"), Mock())
        for site, name in [("meadow", "棉花"), ("flowers", "天气素材堆候选"), ("ruins", "发光地面")]:
            patrol.history[site] = Sightings(site)
            patrol.history[site].pending.append(Supply(name, (20., 10.), .91))
        self.assertEqual(patrol.revisit_order(("meadow", "flowers", "beach", "ruins")),
                         ["flowers", "ruins", "meadow"])

    def test_revisit_spends_on_other_areas_before_ordinary_cotton(self):
        task = Mock(site="flowers", deadline=900.)
        task.clock.return_value = 0.
        patrol = MappedPatrol(task, Mock(end_search=False, actions=0))
        patrol.nav = Mock(pose=Pose(0., 0., 0.))
        f, r = Sightings("flowers"), Sightings("ruins")
        f.pending = [Supply("天气素材堆候选", (250., 4.), .87), Supply("棉花", (0., 8.), .99)]
        r.pending = [Supply("发光地面", (50., 0.), .91)]
        patrol.history = {"flowers": f, "ruins": r}
        visited = []

        def enter(site):
            task.site = site
            return True

        def go(goal):
            visited.append((task.site, patrol.priority))
            return "arrived"

        def choose(memory):
            return memory.pending[0], (0., 0.)

        with patch.object(patrol, "enter", side_effect=enter), patch.object(patrol, "navigate", side_effect=go), \
                patch.object(patrol, "revisit_goal", side_effect=choose):
            patrol.revisit_all(["flowers", "ruins"])
        self.assertEqual(visited, [("flowers", .5), ("ruins", 1), ("flowers", 3)])

    def test_revisit_stops_early_only_on_same_road_and_with_a_clear_view(self):
        points = [(0., 0.), (270., 0.), (520., 0.), (770., 0.), (510., 134.)]
        graph = TerrainGraph(make_map(points, [(0, 1), (1, 2), (2, 3)]))
        goal = points[3]
        self.assertFalse(clear_sight(goal, goal, 0.))
        self.assertTrue(clear_sight(goal, points[2], 0.))
        self.assertEqual(revisit_stops(graph, Pose(0, 0, 0), goal, goal), (points[2], goal))
        self.assertEqual(revisit_stops(graph, Pose(0, 0, 0), goal, goal, forbidden={(1, 2)}), (goal,))
        self.assertEqual(revisit_stops(graph, Pose(0, 0, 0), goal, (1020., 0.)), (goal,))
        self.assertEqual(revisit_stops(graph, Pose(0, 0, 90), goal, (769., 0.)), (points[2], goal))
        self.assertEqual(revisit_stops(graph, Pose(0, 0, 180), goal, (769., 0.)), (goal,))

    def test_revisit_proceeds_only_when_target_still_pending(self):
        task = Mock(report={"mode": "gather"}, site="meadow", deadline=999.)
        task.clock.return_value = 0.
        patrol = MappedPatrol(task, Mock(actions=0, end_search=False))
        points = [(0., 0.), (270., 0.), (520., 0.), (770., 0.)]
        patrol.graph = TerrainGraph(make_map(points, [(0, 1), (1, 2), (2, 3)]))
        patrol.nav = Mock(pose=Pose(0., 0., 0.))
        memo = patrol.history["meadow"] = Sightings("meadow")
        item = Supply("工具箱", points[-1], .93)
        for picked in (True, False):
            memo.pending = [item]
            seen = []

            def travel(goal, picked=picked, seen=seen):
                seen.append(goal)
                if picked:
                    memo.skip(item.point)
                return "arrived"

            with patch.object(patrol, "enter", return_value=True), patch.object(patrol, "navigate", side_effect=travel):
                patrol.revisit("meadow")
            self.assertEqual(seen, [points[2]] if picked else points[2:])

    def test_loose_drop_requires_a_luminous_center_and_colored_halo_off_the_hud(self):
        for color, radius in [((125, 177, 195), 28), ((253, 142, 219), 36)]:
            frame = np.full((720, 1280, 3), 74, np.uint8)
            for point in ((480, 254), (640, 372), (955, 616)):
                cv2.circle(frame, point, radius, color, -1)
            self.assertFalse(loose_drops(frame))
            for point in ((480, 254), (640, 372), (955, 616)):
                cv2.circle(frame, point, 17, (247, 228, 173), -1)
            cv2.circle(frame, (955, 240), 18, (232, 230, 238), -1)
            targets = loose_drops(frame)
            self.assertEqual(len(targets), 1)
            self.assertLess(math.dist((targets[0].x, targets[0].y), (480, 261)), 4.)

    def test_gold_halo_attached_to_nearby_bright_vegetation(self):
        frame = np.full((720, 1280, 3), 75, np.uint8)
        for x, y in ((496, 272), (632, 470)):
            cv2.circle(frame, (x, y), 30, (108, 200, 224), -1)
            cv2.circle(frame, (x, y), 18, (251, 214, 165), -1)
            cv2.rectangle(frame, (x+14, y-7), (x+91, y+10), (255, 185, 191), -1)
        self.assertEqual(len(settled_drops(frame, frame.copy())), 2)
        self.assertEqual(settled_drops(frame, frame, include_loose=True), [])

    def test_gold_reflections_are_not_loot_and_rainbow_tinted_cores_still_are(self):
        for core, present in [((245, 247, 245), False), ((231, 255, 253), False),
                              ((235, 244, 195), True), ((243, 218, 165), True)]:
            with self.subTest(core=core):
                frame = np.full((720, 1280, 3), 82, np.uint8)
                cv2.circle(frame, (488, 268), 31, (115, 177, 208), -1)
                cv2.circle(frame, (488, 268), 18, core, -1)
                self.assertEqual(bool(loose_drops(frame)), present)
        # 蓝绿色水面露在一侧时，即使另一侧的木板有金色，也没有完整的包围光环。
        cv2.rectangle(frame, (484, 212), (551, 325), (235, 240, 189), -1)
        cv2.circle(frame, (488, 268), 18, (235, 240, 189), -1)
        self.assertFalse(loose_drops(frame))

    def test_rotating_item_can_hide_the_center_but_still_needs_a_ring(self):
        for kind in ("wood", "stone", "covered"):
            for partial in (False, True):
                with self.subTest(kind=kind, partial=partial):
                    scene = np.full((360, 640, 3), (70, 182, 124), np.uint8)
                    for x, y in ((257, 171), (398, 201), (320, 185), (512, 308)):
                        cv2.circle(scene, (x, y), 15, (63, 222, 236), -1)
                        if kind == "covered":
                            cv2.circle(scene, (x, y), 10, (233, 235, 185), -1)
                            cv2.circle(scene, (x, y), 5, (88, 130, 114), -1)
                        else:
                            color = (51, 122, 196) if kind == "wood" else (78, 94, 105)
                            box = cv2.boxPoints(((x, y), (10, 20), 35))
                            cv2.fillConvexPoly(scene, np.rint(box).astype(np.int32), color)
                        if partial:
                            scene[y-18:y+18, x+4:x+19] = (70, 182, 124)
                    frame = cv2.resize(scene, (1280, 720), interpolation=cv2.INTER_NEAREST)
                    for detector in (loose_drops, overhead_drops):
                        found = {(t.x, t.y) for t in detector(frame)}
                        self.assertEqual(found, set() if partial else {(514, 349), (796, 409)})

    def test_bright_sand_needs_a_complete_gold_ring_and_contrasting_blue_core(self):
        for color, visible in (((244, 225, 192), True), ((244, 228, 238), False), ((244, 215, 192), False)):
            frame = np.full((720, 1280, 3), (182, 215, 243), np.uint8)
            cv2.circle(frame, (816, 270), 34, (150, 220, 252), -1)
            cv2.circle(frame, (816, 270), 18, color, -1)
            obscured = frame.copy()
            obscured[228:259, 791:850] = (192, 213, 205)
            for detector in (loose_drops, overhead_drops):
                with self.subTest(color=color, detector=detector.__name__):
                    self.assertEqual(bool(detector(frame)), visible)
                    self.assertFalse(detector(obscured))
            self.assertFalse(settled_drops(frame, obscured))

    def test_drop_above_hat_requires_blue_center_and_gold_ring(self):
        frame = np.full((720, 1280, 3), 77, np.uint8)
        for color, visible in (((246, 208, 220), False), ((246, 216, 168), True)):
            for x, y in ((650, 284), (640, 365)):
                cv2.circle(frame, (x, y), 30, (122, 200, 181), -1)
                cv2.circle(frame, (x, y), 18, color, -1)
            for detector in (loose_drops, overhead_drops):
                hits = detector(frame)
                self.assertEqual(len(hits), int(visible))
                if visible:
                    self.assertLess(math.dist((hits[0].x, hits[0].y), (650, 291)), 7.)

    def test_partly_hidden_gold_only_uses_an_adjacent_double_ring_after_harvest(self):
        frame = np.full((720, 1280, 3), (108, 142, 63), np.uint8)
        cv2.ellipse(frame, (524, 299), (31, 31), 0, 0, 160, (104, 200, 220), -1)
        cv2.circle(frame, (524, 299), 17, (253, 220, 166), -1)
        cv2.rectangle(frame, (542, 275), (572, 310), (203, 171, 125), -1)

        def near(items):
            return any(math.dist((t.x, t.y), (524, 306)) < 5. for t in items)

        self.assertFalse(near(overhead_drops(frame)))
        for radius, color in ((58, (170, 180, 152)), (57, (246, 236, 212)), (53, (164, 180, 145)),
                              (39, (246, 230, 202)), (35, (172, 191, 154)), (22, (224, 210, 186)),
                              (18, (251, 195, 165))):
            cv2.circle(frame, (420, 245), radius, color, -1)
        self.assertFalse(near(loose_drops(frame)))
        self.assertTrue(near(settled_drops(frame, frame.copy())))

    def test_two_rings_around_rotating_core_and_ignored_screen_regions(self):
        frame = np.full((720, 1280, 3), (110, 172, 93), np.uint8)
        for point in ((420, 245), (750, 640), (648, 370), (965, 512)):
            for radius, color in ((58, (170, 180, 152)), (57, (246, 236, 212)), (53, (164, 180, 145)),
                                  (39, (246, 230, 202)), (35, (172, 191, 154)), (22, (224, 210, 186)),
                                  (18, (251, 195, 165))):
                cv2.circle(frame, point, radius, color, -1)
        for detector in (loose_drops, overhead_drops):
            target, = detector(frame)
            self.assertAlmostEqual(target.x, 420, delta=5)
            self.assertAlmostEqual(target.y, 252, delta=6)

    def test_forgetting_one_member_of_drop_group_preserves_other_resources(self):
        seen = Sightings("flowers")
        orb = Supply("遗留掉落", (0., 0.), .9)
        other = Supply("棉花", (50., 40.), .9)
        seen.pending = [orb, other]
        seen.confirmed = {orb: 1, other: 1}
        seen.forget_drop((12., 7.))
        self.assertEqual(seen.pending, [other])
        self.assertEqual(seen.confirmed, {other: 1})
        self.assertEqual(seen.skipped, [])

    def test_returning_to_site_cannot_use_old_target_or_a_single_new_frame(self):
        nav = Mock(pose=Pose(0., 0., 0.))
        supplies = FieldSupplies(Mock(site="meadow"), nav, Mock(end_search=False))
        old = Supply("发光地面", (42., 38.), .99)
        new = Supply("棉花", (40., 31.), .80)
        with patch("project_sekai.mysekai_supplies.scan_supplies",
                   side_effect=[[old], [old], [new], [new], [], [], [], []]):
            for _ in range(2):
                supplies.watch(None, None)
            self.assertEqual(supplies.near(), [old])
            supplies.sightings.new_visit()
            self.assertEqual(supplies.sightings.pending, [old])
            self.assertEqual(supplies.near(), [])
            supplies.watch(None, None)
            self.assertEqual(supplies.near(), [])
            supplies.watch(None, None)
            self.assertEqual(supplies.near(), [new])
            self.assertEqual(supplies.near(1), [])
            for _ in range(4):
                supplies.watch(None, None)
            self.assertEqual(supplies.near(), [])
            self.assertEqual(supplies.collect(new), "skip")
        supplies.harvest.interact.assert_not_called()

    def test_svg_shows_mapped_route_and_escaped_sightings(self):
        events = [
            {"kind": "arrived", "t": 1},
            {"kind": "atlas", "t": 2, "nodes": [[0, 0], [310, 5]], "edges": [[0, 1]]},
            {"kind": "observed", "t": 4.3, "point": [138, -64], "resource": "<i>工具箱</i>"},
            {"kind": "itinerary", "t": 4.4, "goals": [[310, 5], [0, 0]], "resuming": True},
            {"kind": "route", "running": True, "t": 6, "path": [{"pose": [0, 0, 60], "t": 4.1},
                                               {"pose": [302, 8, 60], "t": 5.5}]},
            {"kind": "waypoint", "goal": [310, 5], "t": 6.2, "reason": "arrived"},
            {"kind": "sighting", "t": 7, "point": [355, 12], "resource": "<b>发光地面</b>"},
            {"kind": "action_finished", "t": 9, "action": "采集", "energy_percent": 36},
        ]
        report = dict(started_at="2026-01-01T00:00:00", events=[dict(x, site="meadow") for x in events])
        with tempfile.TemporaryDirectory() as d, patch("project_sekai.mysekai_report.enabled", return_value=True):
            f = Path(d)/"route.html"
            write_route(f, report)
            html = f.read_text(encoding="utf-8")
        self.assertIn('data-pos="5.5"', html)
        self.assertIn("rotate(60.0)", html)
        self.assertIn('id="vision"', html)
        self.assertIn('href="#field-1"', html)
        self.assertIn("0/2 个路网点", html)
        self.assertIn('1 段路线', html)
        self.assertIn('跑步 1 段', html)
        self.assertIn('data-t="5.5" stroke="#285dd1"', html)
        self.assertIn('1 号观察点 · 已到达', html)
        self.assertIn('2 号观察点 · 未走到', html)
        self.assertIn('从传送点接续上次路线', html)
        self.assertIn('data-seek="6.2"', html)
        self.assertIn('沿途看到的候选物 · 1 条', html)
        self.assertIn('data-seek="4.3"', html)
        self.assertIn('&lt;i&gt;工具箱&lt;/i&gt;　(138, -64)', html)
        self.assertNotIn("<i>工具箱", html)
        self.assertIn('&lt;b&gt;发光地面&lt;/b&gt;', html)
        self.assertNotIn('https://', html)

    def test_report_only_marks_new_double_frame_candidates_and_priority_upgrades(self):
        task = Mock(site="flowers", report={"weather": "雨"})
        field = FieldSupplies(task, Mock(), Mock())
        flower = Supply("棉花", (30., 3.), .95)
        shiny = Supply("发光植株", (30., 5.), .93)
        with patch("project_sekai.mysekai_supplies.scan_supplies",
                   side_effect=[[flower], [flower], [flower], [shiny], [shiny], [shiny]]):
            for _ in range(6):
                field.watch(object(), None)
        self.assertEqual([c.kwargs["resource"] for c in task.event.call_args_list], ["棉花", "发光植株"])
        self.assertTrue(all(c.kwargs.get("deferred") for c in task.event.call_args_list))

    def test_route_started_in_field_separates_first_fix_from_warp_and_lists_items(self):
        events = [
            dict(kind="arrived", t=1),
            dict(kind="position", pose=[500, -700, -44.], t=3),
            dict(kind="atlas", t=2, nodes=[[0, 0], [500, -700]], edges=[[0, 1]]),
            dict(kind="material", name="モーター", amount=1, t=9),
        ]
        report = dict(started_at="2026-01-01T00:00:00", events=[dict(e, site="ruins") for e in events])
        with tempfile.TemporaryDirectory() as d, patch("project_sekai.mysekai_report.enabled", return_value=True):
            path = Path(d)/"route.html"
            write_route(path, report)
            html = path.read_text(encoding="utf-8")
        self.assertIn("rotate(-44.0)", html)
        self.assertIn("传送点</text>", html)
        self.assertIn("起点</text>", html)
        self.assertIn("马达 ×1", html.split("<article>")[1])

    def test_overhead_empty_ring_and_no_controls_on_blank(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        for detector in (overhead_barrels, overhead_rings, overhead_spots, cottons, toolboxes):
            self.assertFalse(detector(frame))
        cv2.ellipse(frame, (480, 289), (102, 93), 0, 0, 360, (255, 213, 122), 4)
        self.assertEqual(len(overhead_rings(frame)), 1)

    def test_uniform_water_does_not_generate_plant_candidates(self):
        frame = np.full((720, 1280, 3), (217, 157, 105), np.uint8)
        self.assertFalse(luminous_plants(frame))
        self.assertFalse(list(scan_supplies(frame, Pose(0, 0, 0), "flowers", "水中")))

    def test_angled_barrel_needs_two_hoops_on_the_visible_half(self):
        for bands, count in (((), 0), ((-14,), 0), ((-14, -4), 1), ((-10, -6), 0)):
            scene = np.full((360, 640, 3), (132, 85, 50), np.uint8)
            cv2.ellipse(scene, (410, 141), (19, 14), 0, 0, 360, (82, 80, 88), -1)
            for offset in bands:
                cv2.rectangle(scene, (409+offset, 131), (411+offset, 151), (76, 68, 61), -1)
            for view in (scene, cv2.flip(scene, 1)):
                self.assertEqual(len(overhead_barrels(view.repeat(2, 0).repeat(2, 1))), count)

    def test_dim_plant_needs_filled_crown_with_separate_highlights(self):
        scene = np.full((360, 640, 3), (82, 64, 55), np.uint8)
        cv2.circle(scene, (410, 141), 24, (130, 110, 114), -1)
        self.assertFalse(luminous_plants(scene.repeat(2, 0).repeat(2, 1)))
        for angle in np.arange(8)*np.pi/4:
            center = (410+round(15*math.cos(angle)), 141+round(15*math.sin(angle)))
            cv2.circle(scene, center, 4, (174, 122, 107), -1)
        found = luminous_plants(scene.repeat(2, 0).repeat(2, 1))
        self.assertEqual([(p.x, p.y) for p in found], [(820, 294)])
        cv2.circle(scene, (410, 141), 10, (82, 64, 55), -1)
        self.assertFalse(luminous_plants(scene.repeat(2, 0).repeat(2, 1)))

    def test_dim_loot_requires_a_gold_rim_or_two_distinct_blue_rings(self):
        for detector in (overhead_drops, loose_drops):
            for core, edge, radius in (((187, 118, 108), (86, 105, 141), 18),
                                       ((204, 124, 152), (182, 122, 136), 27)):
                scene = np.full((360, 640, 3), (86, 83, 68), np.uint8)
                cv2.circle(scene, (410, 141), 10, core, -1)
                self.assertFalse(detector(scene.repeat(2, 0).repeat(2, 1)))
                cv2.circle(scene, (410, 141), radius, edge, 4)
                self.assertEqual(len(detector(scene.repeat(2, 0).repeat(2, 1))), 1)
                # 树荫下的蓝帽顶在相同位置有一整片蓝色，中间没有暗带。
                cv2.circle(scene, (410, 141), 26, (184, 121, 95), -1)
                self.assertFalse(detector(scene.repeat(2, 0).repeat(2, 1)))

    def test_petal_pile_precedes_plant_and_flower_field_skips_cotton_lookalikes(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        target = Mock(x=845, y=482, score=.91)
        with patch("project_sekai.mysekai_supplies.luminous_plants", return_value=[target]), \
                patch("project_sekai.mysekai_supplies.overhead_spots", return_value=[target]), \
                patch("project_sekai.mysekai_supplies.cottons") as cotton:
            items = list(scan_supplies(frame, Pose(0, 0, 0), "flowers", "雪"))
            self.assertEqual([s.name for s in items], ["天气素材堆候选"])
            self.assertFalse(list(scan_supplies(frame, Pose(0, 0, 0), "flowers", "雨", loose_only=True)))
            cotton.assert_not_called()

    def test_luminous_plant_is_sought_even_outside_rain(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        memory = Sightings("meadow")
        plant = Mock(x=845, y=482, score=.91)
        with patch("project_sekai.mysekai_supplies.luminous_plants", return_value=[plant]):
            for f in (frame, frame.copy()):
                memory.observe(f, Pose(0, 0, 0), "夕焼け")
        self.assertEqual([s.name for s in memory.pending], ["发光植株"])

    def test_observed_terrain_only_exists_with_diagnostics_and_has_transparent_gaps(self):
        footprint = Footprint()
        frame = np.full((720, 1280, 3), 90, np.uint8)
        cam = TerrainCamera(OVERHEAD)
        pose = Pose(0., 0., 0.)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch("project_sekai.mysekai_footprint.enabled", return_value=False):
                footprint.observe("beach", frame, pose, cam, 1.)
                self.assertFalse(footprint.layers)
                self.assertFalse(footprint.save(root))
                self.assertFalse(list(root.iterdir()))
            with patch("project_sekai.mysekai_footprint.enabled", return_value=True):
                footprint.observe("beach", frame, pose, cam, 1.)
                self.assertEqual(footprint.save(root), {"beach": Footprint.EXTENT})
            layer = footprint.layers["beach"]
            self.assertTrue(layer[:, :, 3].any())
            self.assertEqual(layer[0, 0, 3], 0)
            self.assertEqual(layer[Footprint.WIDTH//2, Footprint.WIDTH//2, 3], 0)


class SampleTests(unittest.TestCase):
    def frame(self, tag):
        path = ROOT/".local"/"mysekai-probe"/(tag+".png")
        if not path.is_file():
            self.skipTest("没有可选的本机采样")
        return cv2.imread(str(path))

    def test_hydrangea_drops_touching_the_edge_of_a_hat(self):
        for tag, x, y in (("8-pickup-0", 648, 277), ("14-pickup-1", 588, 279),
                          ("15-pickup-0", 566, 313), ("21-pickup-0", 660, 283),
                          ("23-pickup-0", 578, 297)):
            frame = self.frame("hat-drops/gather-" + tag)
            for detector in (loose_drops, overhead_drops):
                self.assertTrue(any(math.dist((t.x, t.y), (x, y)) <= 7 for t in detector(frame)), tag)
        for tag in ("progress018", "flowers-012"):
            for detector in (loose_drops, overhead_drops):
                self.assertFalse(any(abs(t.x-640) < 76 and 248 < t.y < 331
                                     for t in detector(self.frame("hat-drops/" + tag))), tag)

    def test_reflection_on_vending_machine_is_not_a_dropped_item(self):
        frame = self.frame("ruins-vending")
        self.assertFalse(loose_drops(frame))
        self.assertFalse(overhead_drops(frame))

    def test_rain_flower_drops_with_two_gold_rings(self):
        frame = self.frame("petal-pair")
        for detector in (loose_drops, overhead_drops):
            hits = detector(frame)
            for point in ((390, 375), (600, 479)):
                self.assertTrue(any(math.dist((t.x, t.y), point) <= 10 for t in hits))

    def test_station_restored_pitch_uses_the_terrain_not_the_drag_length(self):
        atlas = TerrainAtlas.load(MAPS/"ruins.npz", "ruins")
        for name in ("upliftA/land", "upliftB/restore504", "stationWalkB/ruins-unmatched"):
            with self.subTest(name=name):
                _, fix = station_camera(atlas, self.frame(name))
                self.assertLess(math.hypot(fix.pose.x, fix.pose.y), 15.)
                self.assertLess(abs(fix.pose.yaw), 1.)
        self.assertIsNone(station_camera(atlas, self.frame("stationWalkA/landing")))

    def test_flow_rejects_uniform_beach_and_recovers_meadow_displacement(self):
        camera = TerrainCamera(OVERHEAD)
        for a, b, direction in (("beachCutA/frame-100", "beachCutA/frame-101", (-.19, .98)),
                                ("beachEastA/frame-012", "beachEastA/frame-013", (-.23, -.97)),
                                ("meadowLowA/frame-039", "meadowLowA/frame-040", (-.19, .98))):
            self.assertIsNone(camera.ground_flow(self.frame(a), self.frame(b), 210., direction))
        result = camera.ground_flow(self.frame("rainWideB/meadow-099"), self.frame("rainWideB/meadow-100"),
                                    210., (.31, .95))
        self.assertLess(math.dist((result.pose.x, result.pose.y), (18.5, 54.5)), 4.)

    def test_rain_can_locate_all_areas_on_meteor_shower_map(self):
        from project_sekai.mysekai_atlas import TerrainCamera
        camera = TerrainCamera(OVERHEAD)
        for name, heading in [("ruins", 0.), ("meadow", 26.54), ("flowers", 76.23), ("beach", 18.50)]:
            with self.subTest(area=name):
                atlas = TerrainAtlas.load(MAPS/(name+".npz"), name)
                view = camera.extract(self.frame("rainSurveyA/"+name+"-top"))
                fix = atlas.locate(view, landing=True)
                self.assertIsNotNone(fix)
                self.assertLess(math.hypot(fix.pose.x, fix.pose.y), 18.)
                self.assertLess(abs(fix.pose.yaw-heading), .65)

    def test_rainy_cotton_uses_local_contrast_not_bright_grass(self):
        points = cottons(self.frame("rainSurveyA/flowers-055"))
        for expected in [(468, 106), (850, 186), (1002, 102)]:
            self.assertTrue(any(math.dist((p.x, p.y), expected) < 8. for p in points))
        self.assertFalse(cottons(self.frame("rainSurveyA/flowers-top")))

    def test_footprints_reward_overlays_and_open_boxes_are_not_supplies(self):
        self.assertFalse(cottons(self.frame("meadowConnectA/frame-001")))
        self.assertFalse(cottons(self.frame("meadowLowA/frame-017")))
        for number in (5, 6):
            self.assertFalse(luminous_plants(self.frame(f"bridgeA/frame-{number:03d}")))
        for number in range(76, 80):
            self.assertFalse(overhead_spots(self.frame(f"ruinsEastA/frame-{number:03d}")))
        self.assertTrue(luminous_plants(self.frame("cloverCheckB/sample-06")))

    def test_barrel_detections_converge_under_motion_and_ignore_axe_count(self):
        self.frame("beachEastA/frame-017")
        survey = json.loads((ROOT/".local/mysekai-probe/beachEastA/survey.json").read_text())
        positions = []
        for row in survey[15:21]:
            detected = overhead_barrels(self.frame("beachEastA/"+row["src"][:-4]))
            self.assertEqual(len(detected), 1)
            t = detected[0]
            positions.append(Pose(*row["pose"]).project(t.x, t.y, OVERHEAD))
        self.assertLess(max(np.ptp(positions, axis=0)), 10.)
        self.assertFalse(overhead_barrels(self.frame("beachEastA/frame-062")))

    def test_rotated_barrel_in_rain_remains_visible_on_both_frames(self):
        for name, target in (("beach-240", (770, 92)), ("beach-finish", (928, 222))):
            item, = overhead_barrels(self.frame("rainExpandedA/"+name))
            self.assertLess(math.dist((item.x, item.y), target), 9.)

    def test_spawn_toolbox_visible_after_release_can_change_the_road_but_never_trigger_pickup(self):
        a, b = [self.frame("rainExpandedA/meadow-00"+n) for n in ("0", "1")]
        task = Mock(site="meadow", previous_frame=a, last_frame=b, report={"mode": "pickup"})
        patrol = MappedPatrol(task, Mock())
        patrol.nav = Mock(pose=Pose(0., 0., -15.43))
        patrol.nav.tracker.last_frame = b
        self.assertFalse(toolboxes(b))
        patrol.check_boxes()
        patrol.check_boxes()
        self.assertEqual(len(patrol.boxes), 1)
        self.assertLess(math.dist(patrol.boxes[0], (-293., 147.)), 12.)
        graph = TerrainGraph(TerrainAtlas.load(MAPS/"meadow.npz", "meadow"))
        origin, goal = (0., 0.), PATROLS["meadow"][0]
        route = graph.path(origin, goal)
        detour = graph.avoid_boxes(origin, goal, route, patrol.boxes)
        self.assertNotEqual(route, detour)
        self.assertEqual(route[-1], detour[-1])
        self.assertLess(detour[0][1], 0.)
        task.device.tap.assert_not_called()
        patrol.boxes.clear()
        task.previous_frame = b
        patrol.check_boxes()
        self.assertEqual(patrol.boxes, [])

    def test_repeat_water_and_tall_trees_keep_the_ground_displacement(self):
        camera = TerrainCamera(OVERHEAD)
        a, b = [camera.extract(self.frame("rainExpandedA/beach-"+str(i))) for i in (231, 232)]
        fix = register(a, b, heading=0., max_shift=226., minimum=11, direction=(-.52, -.855))
        self.assertIsNotNone(fix)
        np.testing.assert_allclose(fix.pose.data()[:2], [-24., -75.], atol=9.)
        for region, direction, expected in (("beach", (-.72, -.69), (-162., -166.)),
                                             ("meadow", (-.25, .97), (-33., 119.))):
            a, b = [self.frame("rainExpandedA/"+region+"-"+part) for part in ("240", "finish")]
            fix = edge_translation(a, b, 310., direction)
            self.assertIsNotNone(fix)
            np.testing.assert_allclose(fix.pose.data()[:2], expected, atol=5.)
            self.assertGreater(fix.support, 55)

    def test_dash_button_running_walking_and_unknown(self):
        for name in ("before", "restore", "after", "far", "end"):
            self.assertIs(dash_state(self.frame("dashBenchA/"+name)), name in ("after", "far", "end"))
        self.assertIsNone(dash_state(None))
        self.assertIsNone(dash_state(np.full((720, 1280, 3), 255, np.uint8)))

    def test_cotton_toolbox_and_real_glow_are_distinct(self):
        self.assertTrue(cottons(self.frame("flowersEastA/frame-024")))
        self.assertTrue(toolboxes(self.frame("beachSouthA/frame-073")))
        self.assertTrue(overhead_spots(self.frame("meadowWestA/finish")))
        self.assertFalse(overhead_spots(self.frame("flowersSouthA/frame-068")))

    def test_ruins_open_chest_and_square_sign_do_not_form_stable_spots(self):
        self.frame("ruinsWestA/frame-006")
        survey = json.loads((ROOT/".local/mysekai-probe/ruinsWestA/survey.json").read_text())
        spot = Sightings("ruins")
        for row in survey[6:15]:
            spot.observe(self.frame("ruinsWestA/"+row["src"][:-4]), Pose(*row["pose"]))
        self.assertFalse([s for s in spot.pending if s.name == "发光地面"])
        self.assertFalse(overhead_spots(self.frame("ruinsWestA/frame-051")))
        self.assertEqual(len(overhead_spots(self.frame("ruinsWestA/frame-045"))), 2)

    def test_rainy_clover_drops_visible_both_above_hat_and_after_warp(self):
        for detector in (loose_drops, overhead_drops):
            for name, centers in (("cloverLaneA/gather-1-pickup-0", [(644, 301), (728, 329)]),
                                  ("cloverReturnA/finish", [(696, 83), (782, 69)])):
                with self.subTest(name=name, detector=detector.__name__):
                    items = sorted(detector(self.frame(name)), key=lambda t: t.x)
                    self.assertEqual(len(items), 2)
                    for item, center in zip(items, centers):
                        self.assertLess(math.dist((item.x, item.y), center), 11.)
            self.assertFalse(detector(self.frame("cloverLaneA/gather-1-near")))

    def test_two_confirmations_with_alternating_occlusion_do_not_reuse_one_capture(self):
        frames = [self.frame(f"findCloverA/capture-{index:02d}") for index in (2, 3, 4)]
        self.assertEqual(len(settled_drops(*frames)), 2)
        self.assertEqual(settled_drops(frames[0], frames[0]), [])

    def test_real_loose_drop_has_one_stable_position(self):
        self.frame("ruinsOrbA/frame-012")
        survey = json.loads((ROOT/".local/mysekai-probe/ruinsOrbA/survey.json").read_text())
        spot = Sightings("ruins")
        for row in survey[12:16]:
            spot.observe(self.frame("ruinsOrbA/"+row["src"][:-4]), Pose(*row["pose"]))
        found = [s for s in spot.pending if s.name == "遗留掉落"]
        self.assertEqual(len(found), 1)
        self.assertLess(math.dist(found[0].point, (-788., -847.)), 8.)

    def test_rain_scans_recover_one_rare_plant_and_distinguish_hydrangeas(self):
        for tag, prefix, indices, name, count in [
            ("petalLaneA", "frame", range(51, 67), "发光植株", 1),
            ("rainWideA", "flowers", range(72, 82), "绣球花", 0),
        ]:
            self.frame(f"{tag}/{prefix}-{indices[0]:03d}")
            source = "survey.json" if prefix == "frame" else "flowers-survey.json"
            rows = json.loads((ROOT/".local/mysekai-probe"/tag/source).read_text())
            sightings = Sightings("flowers")
            for index in indices:
                row = rows[index]
                sightings.observe(self.frame(tag+"/"+row["src"][:-4]), Pose(*row["pose"]), "雨")
            found = [s for s in sightings.pending if s.name == name]
            self.assertEqual(len(found), count)
            if name == "发光植株":
                self.assertLess(math.dist(found[0].point, (1670., -2120.)), 12.)
            else:
                self.assertFalse([s for s in sightings.pending if s.name == "棉花"])
                self.assertFalse([s for s in sightings.pending if s.name == "发光植株"])

    def test_southeast_tree_edge_recovery_requires_correct_motion_and_displacement(self):
        first = self.frame("meadowSouthWetA/frame-055")
        last = self.frame("meadowSouthWetA/finish")
        direction = (-.24, .97)
        found = edge_translation(first, last, 310., direction)
        self.assertIsNotNone(found)
        self.assertLess(math.dist((found.pose.x, found.pose.y), (-4., 232.)), 4.)
        self.assertIsNone(edge_translation(first, last, 110., direction))
        self.assertIsNone(edge_translation(first, last, 310., (.24, -.97)))
        self.assertIsNone(edge_translation(first, first.copy(), 310., direction))

    def test_translation_recovers_under_cover_and_over_repeating_sand(self):
        from project_sekai.mysekai_atlas import TerrainCamera
        camera = TerrainCamera(OVERHEAD)
        for name, last, expected, direction in [
            ("meadowSouthA", "008", (124., 390.), (.3, .95)),
            ("beachCoastA", "042", (-64., -132.), (-.4, -.916)),
        ]:
            start = camera.extract(self.frame(name+"/frame-"+last))
            end = camera.extract(self.frame(name+"/finish"))
            match = track_translation(start, end, 450. if name == "meadowSouthA" else 310., direction)
            self.assertIsNotNone(match)
            self.assertLess(math.dist((match.pose.x, match.pose.y), expected), 6.)
