from pathlib import Path
import unittest
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np

from project_sekai.chart_player import ChartPlayer, StartAnchor, compile_touches, first_note_y, first_note_context, dense_first_note_context, validate_touches
from project_sekai.sus_chart import Chart, Gesture, Point, parse_sus, slide_x


HEADER = '#REQUEST "ticks_per_beat 480"\n#00002:4\n#BPM01:120\n#00008:01\n'


class SusTests(unittest.TestCase):
    def dense_gold_chart(self):
        first = Gesture((Point(1., 2, 12, 2),), 'tap', critical=True)
        followers = tuple(Gesture((Point(1. + (index + 1) * .015957447, 3 if index % 2 == 0 else 2,
                                                10 if index % 2 == 0 else 12, 6),), 'trace', critical=True) for index in range(4))
        return Chart((first, *followers), 480, ((0., 120.),))

    def dense_gold_frame(self, *, triangle=False, crossed_bottom=False):
        frame = np.zeros((720, 1280, 3), np.uint8)
        orange = cv2.cvtColor(np.uint8([[[30, 180, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        core = cv2.cvtColor(np.uint8([[[30, 70, 250]]]), cv2.COLOR_HSV2BGR)[0, 0]
        if crossed_bottom:
            frame[300:640, 120:1150] = orange
            frame[516:564, 140:1126] = core
        else:
            frame[80:298, 360:920] = orange
            if triangle:
                cv2.fillPoly(frame, [np.array([(365, 272), (910, 272), (640, 298)], np.int32)], tuple(int(value) for value in core))
            else:
                frame[272:298, 365:910] = core
        return frame

    def test_dense_gold_tap_trace_core_keeps_original_single_head_geometry(self):
        chart = self.dense_gold_chart()
        frame = self.dense_gold_frame()
        self.assertIsNone(first_note_y(frame, chart.first))
        detected = first_note_y(frame, chart.first, dense_following_gestures=dense_first_note_context(chart))
        self.assertIsNotNone(detected)
        self.assertAlmostEqual(detected, 285.)

    def test_dense_context_rejects_invalid_source_and_timing(self):
        chart = self.dense_gold_chart()
        followers = chart.gestures[1:]
        wrong = [(), followers[:2], (None, *followers[1:])]
        for field in ('critical', 'flick', 'kind'):
            value = {'critical': False, 'flick': 1, 'kind': 'tap'}[field]
            wrong.append((replace(followers[0], **{field: value}), *followers[1:]))
        for point in (Point(1., 3, 10, 6), Point(float('nan'), 3, 10, 6),
                      Point(1.1, 3, 10, 6), Point(1.01, 2, 13, 6),
                      Point(followers[0].start, 2, 10, 6)):
            wrong.append((replace(followers[0], points=(point,)), *followers[1:]))
        for context in wrong:
            with self.subTest(context=context):
                self.assertIsNone(first_note_y(self.dense_gold_frame(), chart.first, dense_following_gestures=context))
                self.assertIsNone(first_note_y(self.dense_gold_frame(crossed_bottom=True), chart.first, dense_following_gestures=context))
        simultaneous = Chart((chart.first, chart.first, *followers), 480, ((0., 120.),))
        self.assertEqual(dense_first_note_context(simultaneous), ())

    def test_dense_trace_only_triangle_and_passed_head_are_rejected(self):
        chart = self.dense_gold_chart()
        for frame in (self.dense_gold_frame(triangle=True), self.dense_gold_frame(crossed_bottom=True)):
            self.assertIsNone(first_note_y(frame, chart.first, dense_following_gestures=dense_first_note_context(chart)))

    def test_dense_context_preserves_primary_detection_and_other_colors(self):
        chart = self.dense_gold_chart()
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[272:298, 365:910] = cv2.cvtColor(np.uint8([[[30, 180, 250]]]), cv2.COLOR_HSV2BGR)[0, 0]
        baseline = first_note_y(frame, chart.first)
        self.assertEqual(baseline, 285.)
        self.assertEqual(first_note_y(frame, chart.first, dense_following_gestures=dense_first_note_context(chart)), baseline)
        for first in (replace(chart.first, critical=False), replace(chart.first, flick=1),
                      Gesture((Point(1., 2, 12, 1),), 'tap'), Gesture((Point(1., 2, 12, 5),), 'trace')):
            self.assertIsNone(first_note_y(self.dense_gold_frame(), first, dense_following_gestures=chart.gestures[1:]))

    def test_dense_anchor_forwards_only_valid_context(self):
        chart = self.dense_gold_chart()
        anchor = StartAnchor(chart.first, minimum_samples=4, dense_following_gestures=dense_first_note_context(chart))
        anchor.observe(np.zeros((720, 1280, 3), np.uint8), 10.)
        self.assertIsNone(anchor.observe(self.dense_gold_frame(), 10.1))
        self.assertEqual(anchor.samples, [(10.1, 285.)])
        with self.assertRaisesRegex(RuntimeError, '候选未确认运动'):
            anchor.observe(self.dense_gold_frame(), 12.11)

    def mixed_gold_chart(self):
        first = Gesture((Point(0.,2,6,1),Point(2.5,2,3,2)), 'slide', critical=True)
        right = Gesture((Point(0.,8,6,2),), 'tap', flick=1, critical=True)
        return Chart((first,right),480,((0.,120.),))

    def test_mixed_gold_slide_tap_uses_real_first_onset_group(self):
        chart = self.mixed_gold_chart()
        frame = np.zeros((720,1280,3),np.uint8)
        frame[349:397,283:994] = (30,210,255)
        self.assertIsNone(first_note_y(frame,chart.first))
        self.assertEqual(first_note_context(chart),chart.gestures)
        self.assertEqual(first_note_y(frame,chart.first,simultaneous_gestures=first_note_context(chart)),373.)

    def test_mixed_gold_context_rejects_missing_wrong_or_invalid_gestures(self):
        chart = self.mixed_gold_chart()
        first,right = chart.gestures
        frame = np.zeros((720,1280,3),np.uint8)
        frame[349:397,283:994] = (30,210,255)
        wrong = [(),(right,), (first,replace(right,critical=False)),
                 (first,replace(right,flick=0)), (first,replace(right,flick=True)), (replace(first,flick=1),right),
                 (first,replace(right,points=(Point(.01,8,6,2),))),
                 (first,replace(right,points=(Point(0.,9,5,2),))),
                 (first,replace(right,points=(Point(0.,8,7,2),))),
                 (first,replace(right,points=(Point(float('nan'),8,6,2),))),
                 (first,replace(right,points=(Point(0.,8,6,1),))),
                 (replace(first,points=(Point(0.,2,6,1),)),right),
                 (first,right,right), (first,None)]
        for context in wrong:
            with self.subTest(context=context):
                self.assertIsNone(first_note_y(frame,chart.first,simultaneous_gestures=context))
                self.assertEqual(StartAnchor(chart.first,simultaneous_gestures=context).simultaneous_gestures,())

    def test_actual_mixed_context_rejects_an_extra_other_color_onset(self):
        chart = self.mixed_gold_chart()
        extra = Gesture((Point(0.,4,2,1),),'tap')
        self.assertEqual(first_note_context(Chart((*chart.gestures,extra),480,((0.,120.),))),())

    def test_gold_slide_bottom_crop_is_rejected_with_or_without_context(self):
        chart = self.mixed_gold_chart()
        frame = np.zeros((720,1280,3),np.uint8)
        frame[535:609,107:621] = (30,210,255)
        for context in ((),chart.gestures,(None,)):
            with self.subTest(context=context):
                self.assertIsNone(first_note_y(frame,chart.first,simultaneous_gestures=context))
                anchor = StartAnchor(chart.first,minimum_samples=4,simultaneous_gestures=context)
                anchor.observe(np.zeros_like(frame),10.)
                with self.assertRaisesRegex(RuntimeError,'首长条头已越过'):
                    anchor.observe(frame,10.1)
                self.assertEqual(anchor.failure_reason,'first_head_outside_window')
                self.assertEqual(anchor.samples,[])

    def test_gold_slide_upper_body_does_not_use_tap_upper_crop_gate(self):
        chart = self.mixed_gold_chart()
        frame = np.zeros((720,1280,3),np.uint8)
        frame[0:47,596:638] = (30,210,255)
        self.assertEqual(first_note_y(frame,chart.first),43.5)

    def test_passed_gold_slide_head_rejects_same_frame_legal_successor(self):
        chart = self.mixed_gold_chart()
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[535:609, 107:621] = (30, 210, 255)
        frame[349:397, 283:625] = (30, 210, 255)
        for context in ((), chart.gestures, (None,)):
            with self.subTest(context=context):
                anchor = StartAnchor(chart.first, minimum_samples=4, simultaneous_gestures=context)
                anchor.observe(np.zeros_like(frame), 10.)
                with self.assertRaisesRegex(RuntimeError, '首长条头已越过'):
                    anchor.observe(frame, 10.1)
                self.assertEqual(anchor.failure_reason, 'first_head_outside_window')
                self.assertEqual(anchor.samples, [])

    def test_mixed_context_preserves_original_single_head_detection(self):
        chart = self.mixed_gold_chart()
        frame = np.zeros((720,1280,3),np.uint8)
        frame[349:397,283:625] = (30,210,255)
        baseline = first_note_y(frame,chart.first)
        self.assertEqual(baseline,373.)
        self.assertEqual(first_note_y(frame,chart.first,simultaneous_gestures=chart.gestures),baseline)

    def test_dark_blue_background_needs_bright_note_core(self):
        import cv2
        gesture = Gesture((Point(0, 5, 3, 1),), 'tap')
        frame = np.zeros((720, 1280, 3), np.uint8)
        dark = cv2.cvtColor(np.uint8([[[110, 200, 169]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[200:210, 550:640] = dark
        self.assertIsNone(first_note_y(frame, gesture))
        frame[203:207, 570:610] = 255
        self.assertAlmostEqual(first_note_y(frame, gesture), 205.)
        frame[203:207, 570:610] = cv2.cvtColor(np.uint8([[[110, 200, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        self.assertAlmostEqual(first_note_y(frame, gesture), 205.)

    def test_adjacent_gold_first_bars_keep_real_bar_height(self):
        gesture = Gesture((Point(1.9672131147540983, 2, 6, 2),), 'tap', flick=1, critical=True)
        for left, right, y1, y2 in [(550, 730, 65, 77), (255, 1022, 381, 432)]:
            with self.subTest(bounds=(left, y1, right - left, y2 - y1)):
                frame = np.zeros((720, 1280, 3), np.uint8)
                middle = (left + right) // 2
                # 相邻金色双首音同色相连；完整横条高度仍是可信的真实路径观察。
                frame[y1:y2, left:middle] = (30, 210, 255)
                frame[y1:y2, middle:right] = (30, 210, 255)
                detected = first_note_y(frame, gesture, simultaneous_gestures=(gesture,
                    Gesture((Point(gesture.start, 8, 6, 2),), "tap", flick=1, critical=True)))
                self.assertIsNotNone(detected)
                self.assertAlmostEqual(detected, (y1 + y2) / 2., delta=1.)

    def test_merged_bar_context_rejects_wrong_time_color_adjacency_or_missing_first(self):
        first = Gesture((Point(1., 2, 6, 2),), 'tap', flick=1, critical=True)
        right = Gesture((Point(1., 8, 6, 2),), 'tap', flick=1, critical=True)
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[65:77, 550:730] = (30, 210, 255)
        contexts = [(), (first, Gesture((Point(1.1, 8, 6, 2),), 'tap', flick=1, critical=True)),
                    (first, Gesture((Point(1., 8, 6, 1),), 'tap', flick=1)),
                    (first, Gesture((Point(1., 9, 5, 2),), 'tap', flick=1, critical=True)),
                    (right,), (first, Gesture((Point(1., 8, 6, 2),), 'slide', flick=1, critical=True))]
        for context in contexts:
            with self.subTest(context=context):
                self.assertIsNone(first_note_y(frame, first, simultaneous_gestures=context))

    def test_actual_chart_first_context_excludes_later_gestures(self):
        first = Gesture((Point(1., 2, 6, 2),), 'tap', flick=1, critical=True)
        right = Gesture((Point(1., 8, 6, 2),), 'tap', flick=1, critical=True)
        later = Gesture((Point(2., 8, 6, 2),), 'tap', flick=1, critical=True)
        chart = Chart((first, right, later), 480, ((0., 120.),))
        self.assertEqual(first_note_context(chart), (first, right))
        anchor = StartAnchor(first, minimum_samples=4, simultaneous_gestures=first_note_context(chart))
        frame = np.zeros((720, 1280, 3), np.uint8)
        anchor.observe(frame, 0.)
        with patch('project_sekai.chart_player.first_note_y', return_value=None) as detect:
            anchor.observe(frame, .1)
        self.assertEqual(detect.call_args.kwargs['simultaneous_gestures'], (first, right))

    def test_sparse_merged_foreground_cannot_claim_expected_window_width(self):
        first = Gesture((Point(1., 2, 6, 2),), 'tap', flick=1, critical=True)
        right = Gesture((Point(1., 8, 6, 2),), 'tap', flick=1, critical=True)
        frame = np.zeros((720, 1280, 3), np.uint8)
        # 宽连接块只擦到首音窗口边缘；切分后真实宽度不足，不准虚构预期宽度。
        frame[65:77, 645:730] = (30, 210, 255)
        frame[65:77, 550:556] = (30, 210, 255)
        frame[65:66, 550:730] = (30, 210, 255)
        self.assertIsNone(first_note_y(frame, first, simultaneous_gestures=(first, right)))

    def test_green_adjacent_hold_flick_context_keeps_original_detection(self):
        first = Gesture((Point(1., 2, 6), Point(2., 2, 6)), 'slide', flick=1)
        right = Gesture((Point(1., 8, 6), Point(2., 8, 6)), 'slide', flick=1)
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[65:77, 550:730] = (80, 255, 30)
        baseline = first_note_y(frame, first)
        self.assertIsNone(baseline)
        self.assertEqual(first_note_y(frame, first, simultaneous_gestures=(first, right)), baseline)

    def test_legal_gold_flick_boundary_bar_keeps_original_clipped_height(self):
        first = Gesture((Point(1., 2, 6, 2),), 'tap', flick=1, critical=True)
        for bounds, expected in [((592, 35, 636, 47), 43.5), ((200, 522, 641, 549), 531.)]:
            with self.subTest(bounds=bounds):
                frame = np.zeros((720, 1280, 3), np.uint8)
                x1, y1, x2, y2 = bounds
                frame[y1:y2, x1:x2] = (30, 210, 255)
                self.assertAlmostEqual(first_note_y(frame, first), expected)

    def test_full_gold_arrow_crossing_vertical_mask_edges_is_not_a_bar(self):
        gesture = Gesture((Point(1.9672131147540983, 2, 6, 2),), 'tap', flick=1, critical=True)
        arrows = [np.array([(500, -20), (740, -20), (620, 62)], np.int32),
                  np.array([(148, 466), (698, 466), (423, 650)], np.int32)]
        for vertices in arrows:
            with self.subTest(vertices=vertices.tolist()):
                frame = np.zeros((720, 1280, 3), np.uint8)
                cv2.fillPoly(frame, [vertices], (30, 210, 255))
                self.assertIsNone(first_note_y(frame, gesture))

    def test_bpm_and_meter_changes_use_beats_not_measure_fraction(self):
        chart = parse_sus(HEADER + '#BPM02:240\n#00008:0002\n#00102:3\n#00112:14\n#00212:14')
        self.assertAlmostEqual(chart.gestures[0].start, 1.5)
        self.assertAlmostEqual(chart.gestures[1].start, 2.25)

    def test_slide_owns_overlapping_short_notes_and_end_flick(self):
        chart = parse_sus(HEADER + '#000320:14000000\n#000360:00340000\n#0003a0:00002400\n#00012:14000000\n#0001a:00002400\n#0005a:00003400')
        self.assertEqual(len(chart.gestures), 1)
        self.assertEqual(chart.first.kind, 'slide')
        self.assertEqual(chart.first.flick, 3)
        self.assertEqual(len(chart.first.points), 3)

    def test_trace_and_decorative_guides(self):
        chart = parse_sus(HEADER + '#00012:5400\n#000920:14002400\n#0001f:1100\n#00010:4100')
        self.assertEqual(len(chart.gestures), 1)
        self.assertEqual(chart.first.kind, 'trace')

    def test_critical_slide_retains_short_note_color(self):
        chart = parse_sus(HEADER + '#00012:24\n#000320:14\n#001320:24')
        self.assertTrue(chart.first.critical)

    def test_measure_base_and_wave_offset(self):
        chart = parse_sus(HEADER + '#WAVEOFFSET 1\n#MEASUREBS 2\n#00012:14')
        self.assertEqual(chart.first.start, 3)

    def test_invalid_sus_fails_before_any_touch(self):
        for suffix in ['#00012:1', '#00012:zz', '#000320:24', '#000320:14', '#00012:1d', '#00008:zz\n#00012:14']:
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                parse_sus(HEADER + suffix)

    def test_bezier_time_is_inverted_and_endpoints_preserved(self):
        points = (Point(0, 2, 2), Point(.2, 12, 2, 4), Point(1, 2, 2, 2))
        self.assertEqual(slide_x(points, 0), points[0].x)
        self.assertEqual(slide_x(points, 1), points[-1].x)
        self.assertGreater(slide_x(points, .4), points[0].x + 200)

    def test_visible_slide_checkpoint_uses_path_instead_of_placeholder_lane(self):
        points = (Point(0, 2, 3), Point(.5, 2, 3, 3, path_node=False), Point(1, 11, 3, 2))
        self.assertAlmostEqual(slide_x(points, .5), 640, places=3)
        self.assertAlmostEqual(slide_x(points, .25), 452.5, places=3)

    def test_visible_slide_checkpoint_does_not_split_hidden_node_easing(self):
        points = (Point(0, 5, 3, 1, 5), Point(.336, 5, 3, 3, path_node=False),
                  Point(.420, 2, 3, 5, 2), Point(.504, 5, 3, 3, path_node=False), Point(1.345, 5, 3, 2))
        self.assertAlmostEqual(slide_x(points, .336), 275, places=3)
        self.assertAlmostEqual(slide_x(points, .504), 267.0616, places=3)

    def test_sus_visible_relay_requires_attachment_to_be_judgement_only(self):
        rows = '#000320:13003300\n#0013b0:23'
        path_relay = parse_sus(HEADER + rows).first
        self.assertTrue(path_relay.points[1].path_node)
        attached = parse_sus(HEADER + rows + '\n#00012:00001300').first
        self.assertFalse(attached.points[1].path_node)
        self.assertAlmostEqual(slide_x(attached.points, 1), 640, places=3)

    def test_sus_directed_relay_remains_path_node_even_with_short_note(self):
        rows = '#000320:13003300\n#0013b0:23\n#00012:00001300\n#00052:00005300'
        directed = parse_sus(HEADER + rows).first
        self.assertTrue(directed.points[1].path_node)
        self.assertAlmostEqual(slide_x(directed.points, 1), directed.points[1].x, places=3)

    def test_twelve_lane_geometry_and_note_width(self):
        self.assertAlmostEqual(Point(0, 2, 1).x, 181.6666667)
        self.assertAlmostEqual(Point(0, 13, 1).x, 1098.3333333)
        self.assertEqual(Point(0, 2, 12).x, 640)

    def test_overlapping_slides_and_flicks_have_separate_contacts(self):
        chart = Chart((Gesture((Point(0, 2, 2), Point(1, 8, 2, 2)), 'slide'),
                       Gesture((Point(.5, 2, 2),), 'tap', 4)), 480, ((0, 120),))
        events = compile_touches(chart)
        validate_touches(events)
        downs = [event for event in events if event.kind == 'down']
        self.assertEqual(len({event.contact for event in downs}), 2)
        self.assertTrue(any(event.kind == 'move' and event.y < 570 for event in events))

    def test_more_than_ten_contacts_is_rejected_offline(self):
        chart = Chart(tuple(Gesture((Point(0, 2, 1),), 'tap') for _ in range(11)), 480, ((0, 120),))
        with self.assertRaises(ValueError):
            compile_touches(chart)

    @patch('project_sekai.sus_chart.HIDDEN_SLIDE_FRAGMENT_GUARD', False)
    def test_erased_slide_candidate_ignores_only_nonjudgement_fragments(self):
        # 两条真实长条中叠加十一条1 tick擦除片段，不能把无判定装饰当作十三根手指。
        def fragment_body(first, last):
            return '00' * 100 + first + last + '00' * (1920 - 102)
        rows = ['#000320:16', '#001320:26', '#000381:16', '#001381:26']
        for lane, channel in zip('23456789abc', '23456789abc'):
            rows.extend((f'#0003{lane}{channel}:' + fragment_body('11', '21'),
                         f'#0001{lane}:' + fragment_body('81', '81')))
        source = HEADER + '\n'.join(rows)
        with patch('project_sekai.sus_chart.ERASED_SLIDE_GUARD', False, create=True):
            with self.assertRaisesRegex(ValueError, '超过十个并发触点'):
                compile_touches(parse_sus(source))
        with patch('project_sekai.sus_chart.ERASED_SLIDE_GUARD', True, create=True):
            chart = parse_sus(source)
        events = compile_touches(chart)
        self.assertEqual(len(chart.gestures), 2)
        self.assertEqual(len([event for event in events if event.kind == 'down']), 2)
        validate_touches(events)

    @patch('project_sekai.sus_chart.HIDDEN_SLIDE_FRAGMENT_GUARD', False)
    def test_erased_slide_candidate_preserves_judgements_and_uncertain_chains(self):
        def source(*, head=8, tail=8, start=100, end=104, internal=(), flick=0, marker_width=1):
            def body(values):
                tokens = ['00'] * 1920
                for tick, token in values:
                    tokens[tick] = token
                return ''.join(tokens)
            nodes = [(start, '11'), (end, '21')]
            markers = [(start, f'{head}{marker_width}'), (end, f'{tail}1')]
            for tick, kind, marker in internal:
                nodes.append((tick, f'{kind}1'))
                if marker is not None:
                    markers.append((tick, f'{marker}1'))
            rows = ['#0001d:11', '#000320:' + body(nodes), '#00012:' + body(markers)]
            if flick:
                rows.append('#00052:' + body([(end, f'{flick}1')]))
            return HEADER + '\n'.join(rows)
        with patch('project_sekai.sus_chart.ERASED_SLIDE_GUARD', True):
            # 隐藏/控制点不带判定，严格同格内部时才可作为纯装饰片段排除。
            for options in ({}, {'internal': ((101, 4, None), (102, 5, None))}):
                with self.subTest(ignored=options):
                    self.assertEqual(len(parse_sus(source(**options)).gestures), 1)
            retained = [{'head': 7}, {'tail': 7}, {'tail': 6}, {'head': 2}, {'marker_width': 2},
                        {'internal': ((101, 3, None),)}, {'flick': 3},
                        {'start': 239, 'end': 241}, {'start': 240, 'end': 241},
                        {'start': 100, 'end': 240}, {'end': 500},
                        {'head': 7, 'tail': 7, 'internal': ((101, 5, 1),)}]
            retained += [{'internal': ((101, 5, kind),)} for kind in (1, 2, 3, 5, 6)]
            for options in retained:
                with self.subTest(retained=options):
                    chart = parse_sus(source(**options))
                    self.assertEqual(len(chart.gestures), 2)
                    self.assertEqual(sum(value.kind == 'slide' for value in chart.gestures), 1)
                    validate_touches(compile_touches(chart))
            for invalid in ('#000320:00001100\n#00012:00008100',
                            '#000320:00002100\n#00012:00008100'):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    parse_sus(HEADER + '#0001d:11\n' + invalid)

    def test_erased_slide_candidate_is_explicit_and_frozen_at_import(self):
        import os
        import subprocess
        import sys
        script = ("import os; from project_sekai.sus_chart import ERASED_SLIDE_GUARD; "
                  "print(ERASED_SLIDE_GUARD); "
                  "os.environ['MAAPJSK_ERASED_SLIDE_GUARD']='0' if ERASED_SLIDE_GUARD else '1'; "
                  "from project_sekai.sus_chart import ERASED_SLIDE_GUARD; print(ERASED_SLIDE_GUARD)")
        for value, expected in ((None, 'False'), ('0', 'False'), ('1', 'True'), ('true', 'False')):
            environment = dict(os.environ)
            environment.pop('MAAPJSK_ERASED_SLIDE_GUARD', None)
            if value is not None:
                environment['MAAPJSK_ERASED_SLIDE_GUARD'] = value
            result = subprocess.run([sys.executable, '-B', '-c', script], env=environment,
                                    cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.splitlines(), [expected, expected])

    def test_erased_slide_semantics_use_new_touch_versions(self):
        from project_sekai.chart_player import TOUCH_PLAN_VERSION, SLIDE_NODE_TOUCH_PLAN_VERSION
        from project_sekai.sus_chart import ERASED_SLIDE_GUARD, HIDDEN_SLIDE_FRAGMENT_GUARD
        self.assertEqual(TOUCH_PLAN_VERSION, 8 if HIDDEN_SLIDE_FRAGMENT_GUARD else 6 if ERASED_SLIDE_GUARD else 4)
        self.assertEqual(SLIDE_NODE_TOUCH_PLAN_VERSION, 9 if HIDDEN_SLIDE_FRAGMENT_GUARD else 7 if ERASED_SLIDE_GUARD else 5)

    @patch('project_sekai.sus_chart.HIDDEN_SLIDE_FRAGMENT_GUARD', False)
    def test_erased_slide_candidate_real_509_master_when_local_chart_exists(self):
        import hashlib
        from project_sekai.chart_catalog import ChartRepository
        root = Path(__file__).resolve().parents[1] / 'resource/charts'
        if not (root / 'manifest.json').is_file():
            self.skipTest('未提供本地曲库，不提交游戏谱面素材')
        repository = ChartRepository(root)
        if 509 not in repository.songs or 'master' not in repository.songs[509]['charts']:
            self.skipTest('本地曲库无509 MASTER')
        source = repository.load_chart(509, 'master')
        if hashlib.sha256(source.encode('utf-8')).hexdigest() != '132c5915d6164a404134286ce024d6ada358c80c0d9895c38debc247b7ae9fb0':
            self.skipTest('本地509 MASTER与原失败证据哈希不同')
        with patch('project_sekai.sus_chart.ERASED_SLIDE_GUARD', False):
            baseline = parse_sus(source)
        with self.assertRaisesRegex(ValueError, '超过十个并发触点'):
            compile_touches(baseline)
        with patch('project_sekai.sus_chart.ERASED_SLIDE_GUARD', True):
            candidate = parse_sus(source)
        self.assertEqual((len(baseline.gestures), len(candidate.gestures)), (1017, 994))
        # 真实擦除首头可判尾及首尾7但内部短1的长条必须逐点保留。
        for start in (27.53014705882353, 56.29485294117647, 70.94117647058823):
            original = next(value for value in baseline.gestures if abs(value.start - start) < 1e-9)
            self.assertIn(original, candidate.gestures)
        events = compile_touches(candidate)
        self.assertEqual(len(events), 4643)
        active, maximum = set(), 0
        for event in events:
            if event.kind == 'down':
                active.add(event.contact)
            elif event.kind == 'up':
                active.remove(event.contact)
            maximum = max(maximum, len(active))
        self.assertEqual(maximum, 8)
        self.assertFalse(active)
        validate_touches(events)

    def test_slide_node_candidate_preserves_baseline_and_samples_fast_changes(self):
        def chain(high,low):
            return Gesture(tuple(Point(t,l,3,k,d) for t,l,k,d in [
                (101.2,high,1,0),(101.4,high,3,0),(101.4+1/1200,low,5,0),
                (101.6,low,3,0),(101.6+1/1200,high,5,0),(101.8,high,3,0),
                (101.8+1/1200,low,5,0),(102.,low,2,4)]),'slide',4)
        chart=Chart((chain(11,8),chain(5,2)),480,((0.,150.),))
        baseline=compile_touches(chart)
        self.assertEqual(baseline,compile_touches(chart,sample_slide_nodes=False))
        candidate=compile_touches(chart,sample_slide_nodes=True)
        extra=[event for event in candidate if event not in baseline]
        self.assertEqual(len(extra),6)
        self.assertTrue(all(event in candidate for event in baseline))
        self.assertEqual([event for event in baseline if event.kind!='move' or event.y!=570],
                         [event for event in candidate if event.kind!='move' or event.y!=570])
        validate_touches(candidate)
        self.assertEqual(len({event.contact for event in candidate if event.kind=='down'}),2)
        for gesture in chart.gestures:
            contact=next(event.contact for event in candidate if event.kind=='down' and event.x==round(gesture.points[0].x))
            for point in gesture.points[1:-1]:
                self.assertTrue(any(event.contact==contact and abs(event.time-point.time)<=1e-9
                    and event.x==round(slide_x(gesture.points,point.time)) for event in candidate))

    def test_slide_node_candidate_excludes_control_and_placeholder_and_deduplicates_grid(self):
        fixtures=[
            (Point(0,2,2),Point(.203,12,4,4),Point(1,2,3,2)),
            (Point(0,5,3,1,5),Point(.336,5,3,3,path_node=False),Point(.420,2,2,5,2),
             Point(.504,5,3,3,path_node=False),Point(1.345,5,3,2)),
            (Point(0,2,3),Point(.4+5e-10,5,3,5),Point(1,8,3,2))]
        for points in fixtures:
            with self.subTest(points=points):
                chart=Chart((Gesture(points,'slide'),),480,((0.,150.),))
                baseline=compile_touches(chart);candidate=compile_touches(chart,sample_slide_nodes=True)
                self.assertTrue(all(event in candidate for event in baseline))
                extra=[event for event in candidate if event not in baseline]
                self.assertFalse(any(event.time==point.time for event in extra for point in points
                    if not point.path_node or point.kind==4))
                self.assertTrue(all(event.x==round(slide_x(points,event.time)) for event in candidate if event.kind=='move'))
                if points is fixtures[-1]:self.assertEqual(extra,[])
                validate_touches(candidate)


class Clock:
    def __init__(self): self.now = 0
    def __call__(self): return self.now
    def sleep(self, duration): self.now += duration


class Controller:
    done = True
    def __init__(self): self.events = []; self.fail_move = False; self.stopped = False
    def post_touch_down(self, x, y, contact, pressure):
        self.events.append(('down', contact)); return self
    def post_touch_move(self, x, y, contact, pressure):
        self.events.append(('move', contact)); return self
    def post_touch_up(self, contact): self.events.append(('up', contact)); return self
    def wait(self): return self
    @property
    def succeeded(self): return not (self.fail_move and self.events[-1][0] == 'move')


class PlayerTests(unittest.TestCase):
    def test_lost_legacy_touch_receipt_still_releases_the_contact(self):
        clock, controller = Clock(), Controller()
        class Pending:
            done = False
            def wait(self):
                raise AssertionError("不能无限等待触控回执")
        controller.post_touch_down = lambda *args: Pending()
        player = ChartPlayer(controller, lambda: False, clock=clock, sleeper=clock.sleep)
        with self.assertRaisesRegex(RuntimeError, "回执超时"):
            player.play(compile_touches(parse_sus(HEADER + '#00112:14')), 1)
        self.assertEqual(controller.events, [('up', 0)])
        self.assertFalse(player.active)
    def test_start_anchor_ignores_static_cover_then_tracks_first_note(self):
        gesture = Gesture((Point(1, 8, 4, 5),), 'trace')
        baseline = np.zeros((720,1280,3),np.uint8)
        cv2.rectangle(baseline,(640,180),(760,188),(0,200,0),-1)
        anchor = StartAnchor(gesture)
        self.assertIsNone(anchor.observe(baseline,10))
        self.assertIsNone(anchor.observe(baseline,10.05))
        self.assertEqual(anchor.samples,[])
        epoch = None
        for index,y in enumerate([240,300,360]):
            frame = baseline.copy()
            center = 640 + (gesture.points[0].x-640)*y/570
            width = gesture.points[0].width*(1000/12)*y/570
            cv2.rectangle(frame,(round(center-width/2),y-4),(round(center+width/2),y+4),(0,255,0),-1)
            epoch=anchor.observe(frame,10.1+index*.1)
        self.assertIsNotNone(epoch)
        self.assertAlmostEqual(epoch,9.65,places=2)

    def test_first_trace_does_not_use_purple_judgement_line(self):
        gesture = Gesture((Point(0, 9, 4, 5),), 'trace')
        anchor = StartAnchor(gesture)
        baseline = np.zeros((720,1280,3),np.uint8)
        anchor.observe(baseline,10)
        frame = baseline.copy()
        cv2.rectangle(frame,(715,547),(1040,553),(220,65,155),-1)
        for when in [10.1,10.5,11,12.5]:
            self.assertIsNone(anchor.observe(frame,when))
        self.assertEqual(anchor.samples,[])

    def test_first_trace_arrow_keeps_taller_outline_at_low_scroll_speed(self):
        gesture = Gesture((Point(0,7,1,5),),'trace')
        baseline = np.zeros((720,1280,3),np.uint8)
        frame = baseline.copy()
        center = round(640+(gesture.points[0].x-640)*196/570)
        # 低流速下先出现较小的完整箭头；外框包含三角顶，不能套用普通横条的长宽比。
        points = np.array([(center-14,196),(center-14,204),(center+14,204),(center+14,196),
                           (center+5,196),(center,186),(center-5,196)],np.int32)
        cv2.fillPoly(frame,[points],(0,255,0))
        next_center = round(640+(gesture.points[0].x-640)*110/570)
        cv2.rectangle(frame,(next_center-8,107),(next_center+8,113),(0,255,0),-1)
        self.assertGreater(first_note_y(frame,gesture,baseline),190)

    def test_start_anchor_uses_perspective_motion_before_judgement(self):
        gesture = Gesture((Point(0,9,4,5),),'trace')
        anchor = StartAnchor(gesture)
        frame = np.zeros((720,1280,3),np.uint8)
        with patch('project_sekai.chart_player.first_note_y',side_effect=[51.5,125.5,264.0]):
            anchor.observe(frame,9)
            self.assertIsNone(anchor.observe(frame,10))
            self.assertIsNone(anchor.observe(frame,10.316))
            epoch=anchor.observe(frame,10.632)
        self.assertIsNotNone(epoch)
        self.assertEqual(anchor.fit['model'],'perspective')
        self.assertGreater(epoch,10.95)
        self.assertLess(epoch,11.01)

    def test_calibrated_perspective_can_sync_before_slow_third_screenshot(self):
        anchor = StartAnchor(Gesture((Point(0,10,4),),'tap'))
        frame = np.zeros((720,1280,3),np.uint8)
        with patch('project_sekai.chart_player.first_note_y',side_effect=[72.0,165.0]):
            anchor.observe(frame,9)
            self.assertIsNone(anchor.observe(frame,10))
            epoch=anchor.observe(frame,10.311)
        self.assertIsNotNone(epoch)
        self.assertEqual(anchor.fit['model'],'calibrated_perspective')
        self.assertGreater(epoch,10.83)
        self.assertLess(epoch,10.87)

    def test_native_anchor_waits_for_four_motion_samples_before_freezing_epoch(self):
        anchor = StartAnchor(Gesture((Point(0,10,4),),'tap'), minimum_samples=4)
        frame = np.zeros((720,1280,3),np.uint8)
        with patch('project_sekai.chart_player.first_note_y',side_effect=[97.0,146.5,210.0,299.0]):
            anchor.observe(frame,9)
            self.assertIsNone(anchor.observe(frame,10))
            self.assertIsNone(anchor.observe(frame,10.156))
            self.assertIsNone(anchor.observe(frame,10.304))
            epoch = anchor.observe(frame,10.460)
        self.assertIsNotNone(epoch)
        self.assertEqual(len(anchor.samples),4)
        self.assertNotEqual(anchor.fit['model'],'calibrated_perspective')
        self.assertLess(anchor.fit['residual_pixels'],4)

    def test_native_anchor_keeps_perspective_when_early_models_differ_below_one_pixel(self):
        anchor = StartAnchor(Gesture((Point(0,10,4),),'tap'), minimum_samples=4)
        frame = np.zeros((720,1280,3),np.uint8)
        # 实际失败局在顶端五帧中两模型只差 0.29 像素，指数外推却早了约 47 毫秒。
        times = [10,10.0951079,10.1868247,10.2983601,10.3898068]
        with patch('project_sekai.chart_player.first_note_y',side_effect=[87.5,114,140.5,185,233.5]):
            anchor.observe(frame,9)
            for when in times[:-1]:
                self.assertIsNone(anchor.observe(frame,when,capture_seconds=.085))
            epoch = anchor.observe(frame,times[-1],capture_seconds=.085)
        self.assertIsNotNone(epoch)
        self.assertEqual(anchor.fit['model'],'perspective')
        self.assertLess(anchor.fit['residual_pixels'],4)
        self.assertAlmostEqual(epoch,10.795068,places=5)
        self.assertEqual(anchor.fit['selection'],'perspective_pixel_tie')

    def test_anchor_does_not_prefer_perspective_when_its_fit_is_distinctly_worse(self):
        anchor = StartAnchor(Gesture((Point(0,10,4),),'tap'), minimum_samples=4)
        frame = np.zeros((720,1280,3),np.uint8)
        with patch('project_sekai.chart_player.first_note_y',side_effect=[80,120,180,270]):
            anchor.observe(frame,9)
            for when in [10,10.2,10.4]:
                self.assertIsNone(anchor.observe(frame,when,capture_seconds=.05))
            self.assertIsNotNone(anchor.observe(frame,10.6,capture_seconds=.05))
        self.assertEqual(anchor.fit['model'],'exponential')
        self.assertEqual(anchor.fit['selection'],'minimum_residual')

    def test_large_first_note_near_judgement_is_not_replaced_by_its_successor(self):
        gesture = Gesture((Point(0,8,3),),'tap')
        baseline = np.zeros((720,1280,3),np.uint8)
        frame = baseline.copy()
        cv2.rectangle(frame,(641,438),(840,485),(255,130,65),-1)
        cv2.rectangle(frame,(641,253),(754,272),(255,130,65),-1)
        self.assertAlmostEqual(first_note_y(frame,gesture,baseline),462,delta=1)

    def test_critical_first_note_keeps_its_taller_gold_rim_before_the_successor(self):
        gesture = Gesture((Point(1,11,3,2),),'tap',critical=True)
        baseline = np.zeros((720,1280,3),np.uint8)
        frame = baseline.copy()
        cv2.rectangle(frame,(776,281),(928,320),(30,210,255),-1)
        cv2.rectangle(frame,(692,83),(745,98),(30,210,255),-1)
        self.assertAlmostEqual(first_note_y(frame,gesture,baseline),301,delta=1)

    def test_slide_ending_in_flick_still_anchors_on_its_green_head(self):
        gesture = Gesture((Point(2.5,2,6,1), Point(3.5,2,3,2)), 'slide', flick=1)
        baseline = np.zeros((720,1280,3),np.uint8)
        frame = baseline.copy()
        cv2.rectangle(frame,(476,192),(613,211),(80,255,30),-1)
        cv2.rectangle(frame,(579,70),(637,81),(130,45,255),-1)
        self.assertAlmostEqual(first_note_y(frame,gesture,baseline),202,delta=1)

    def test_native_short_window_accepts_three_consistent_samples_before_first_note(self):
        anchor = StartAnchor(Gesture((Point(0,8,3),),'tap'),minimum_samples=4)
        frame = np.zeros((720,1280,3),np.uint8)
        with patch('project_sekai.chart_player.first_note_y',side_effect=[56.5,124.5,243.5]):
            anchor.observe(frame,9)
            self.assertIsNone(anchor.observe(frame,10,capture_seconds=.24))
            self.assertIsNone(anchor.observe(frame,10.282,capture_seconds=.24))
            epoch = anchor.observe(frame,10.562,capture_seconds=.24)
        self.assertIsNotNone(epoch)
        self.assertEqual(len(anchor.samples),3)
        self.assertTrue(anchor.fit['short_window'])
        self.assertLess(anchor.fit['residual_pixels'],4)
        self.assertGreater(epoch,10.562+.24+.08)

    def test_native_short_window_rejects_noisy_three_point_fit(self):
        anchor = StartAnchor(Gesture((Point(0,8,3),),'tap'),minimum_samples=4)
        frame = np.zeros((720,1280,3),np.uint8)
        with patch('project_sekai.chart_player.first_note_y',side_effect=[56.5,230.0,243.5]):
            anchor.observe(frame,9)
            anchor.observe(frame,10,capture_seconds=.24)
            anchor.observe(frame,10.282,capture_seconds=.24)
            self.assertIsNone(anchor.observe(frame,10.562,capture_seconds=.24))

    def test_unconfirmed_background_candidate_reseeds_when_first_note_enters_from_top(self):
        anchor = StartAnchor(Gesture((Point(0,9,4,5),),'trace'))
        frame = np.zeros((720,1280,3),np.uint8)
        with patch('project_sekai.chart_player.first_note_y',side_effect=[177.0,None,63.5,208.5]):
            anchor.observe(frame,9)
            self.assertIsNone(anchor.observe(frame,10))
            self.assertIsNone(anchor.observe(frame,10.4))
            self.assertIsNone(anchor.observe(frame,10.8))
            epoch=anchor.observe(frame,11.206)
        self.assertIsNotNone(epoch)
        self.assertEqual(anchor.samples,[(10.8,63.5),(11.206,208.5)])
        self.assertEqual(anchor.fit['model'],'calibrated_perspective')

    def test_first_note_reseed_cannot_replace_an_established_trajectory(self):
        anchor = StartAnchor(Gesture((Point(0,9,4,5),),'trace'))
        frame = np.zeros((720,1280,3),np.uint8)
        with patch('project_sekai.chart_player.first_note_y',side_effect=[60.0,100.0,40.0]):
            anchor.observe(frame,9)
            anchor.observe(frame,10)
            anchor.observe(frame,10.1)
            self.assertIsNone(anchor.observe(frame,10.2))
        self.assertEqual(anchor.samples,[(10,60.0),(10.1,100.0)])

    def test_scheduled_multitouch_and_offset(self):
        clock, controller = Clock(), Controller()
        chart = parse_sus(HEADER + '#00112:14\n#00118:14')
        events = compile_touches(chart)
        player = ChartPlayer(controller, lambda: False, clock=clock, sleeper=clock.sleep)
        stats = player.play(events, 1, 100)
        self.assertEqual(stats['sent_actions'], 4)
        self.assertTrue(stats['release_confirmed'])
        self.assertGreater(clock.now, 3.1)

    def test_screenshots_only_use_safe_idle_gaps_without_making_touches_late(self):
        clock, controller = Clock(), Controller()
        checks = []
        def observe():
            checks.append(clock.now)
            clock.sleep(.3)
        events = compile_touches(parse_sus(HEADER + '#00112:14\n#00218:14'))
        player = ChartPlayer(controller,lambda:False,clock=clock,sleeper=clock.sleep,idle_observer=observe)
        stats = player.play(events,0)
        self.assertTrue(checks)
        self.assertEqual(stats['sent_actions'],4)
        self.assertLess(stats['lateness_ms_max'],1)

    def test_continuous_hold_does_not_compete_with_screenshots(self):
        clock, controller = Clock(), Controller()
        checks = []
        events = compile_touches(parse_sus(HEADER + '#000320:14\n#002320:24'))
        player = ChartPlayer(controller,lambda:False,clock=clock,sleeper=clock.sleep,idle_observer=lambda:checks.append(clock.now))
        player.play(events,0)
        self.assertEqual(checks,[])

    def test_failure_releases_owned_contacts(self):
        clock, controller = Clock(), Controller()
        controller.fail_move = True
        chart = parse_sus(HEADER + '#00112:34')
        player = ChartPlayer(controller, lambda: False, clock=clock, sleeper=clock.sleep)
        with self.assertRaises(RuntimeError):
            player.play(compile_touches(chart), 1)
        self.assertEqual(controller.events[-1][0], 'up')
        self.assertFalse(player.active)

    def test_stop_during_wait_releases_without_more_downs(self):
        clock, controller = Clock(), Controller()
        chart = parse_sus(HEADER + '#000320:14\n#001320:24')
        player = ChartPlayer(controller, lambda: clock.now > .1, clock=clock, sleeper=clock.sleep)
        with self.assertRaises(InterruptedError):
            player.play(compile_touches(chart), 0)
        self.assertEqual(controller.events[-1][0], 'up')
        self.assertEqual(sum(event[0] == 'down' for event in controller.events), 1)

    def test_late_start_does_not_fire_backlog(self):
        controller, clock = Controller(), Clock()
        clock.now = 5
        player = ChartPlayer(controller, lambda: False, clock=clock, sleeper=clock.sleep)
        with self.assertRaises(RuntimeError):
            player.play(compile_touches(parse_sus(HEADER + '#00112:14')), 0)
        self.assertEqual(controller.events, [])
