from dataclasses import replace
import math
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from project_sekai import chart_player as cp
from project_sekai.sus_chart import Chart, Gesture, Point
import test_chart_bound_head_tracker as tracker_tests


class GoldTapTimingTests(unittest.TestCase):
    def setUp(self):
        self.frame = tracker_tests.ChartBoundHeadTrackerTests().frame
        self.first = Gesture((Point(1., 7, 3, 2),), "tap", critical=True)
        self.second = Gesture((Point(1.2, 7, 3, 2),), "tap", critical=True)
        self.pink = Gesture((Point(1.4, 2, 12),), "tap", flick=1)
        self.blue = Gesture((Point(1.7, 6, 5),), "tap")

    def anchor(self, *tail, enabled=True):
        chart = Chart((self.first, self.second, *(tail or (self.pink, self.blue))), 480, ((0., 150.),))
        with patch.object(cp, "GOLD_TAP_BLUE_CONTEXT_GUARD", enabled), patch.dict(os.environ, {
                "MAAPJSK_CHART_BOUND_HEAD_GUARD": "0", "MAAPJSK_GOLD_TAP_HEAD_GUARD": "1",
                "MAAPJSK_GOLD_TAP_FOLLOWERS_GUARD": "1"}):
            anchor = cp.StartAnchor(self.first, minimum_samples=4, gold_tap_context_chart=chart)
        anchor.observe(self.frame(), 9.)
        return anchor

    def head(self, elapsed):
        return self.first, round(105 * math.exp(1.45 * elapsed) - 36)

    def replay(self, anchor, delay=.2, *, start=0, gap=False, **options):
        for step in range(start, 21):
            if gap and 4 <= step <= 14:
                continue
            elapsed = step * .05
            heads = [self.head(elapsed)]
            if elapsed >= .2:
                heads.append(self.head(elapsed - delay))
            epoch = anchor.observe(self.frame(*heads, **options), 10. + elapsed, capture_seconds=.03)
            if epoch is not None:
                return epoch
        return None

    def test_repeated_gold_with_overlapping_notes_preserves_first_phase(self):
        self.assertIsNone(self.replay(self.anchor(enabled=False)))
        for intervening in (self.pink, replace(self.pink, flick=4),
                            Gesture((Point(1.4, 7, 3, 5),), "trace"),
                            Gesture((Point(1.4, 7, 3), Point(2., 7, 3, 2)), "slide"),
                            Gesture((Point(1.65, 7, 3, 2),), "tap", flick=1, critical=True)):
            with self.subTest(intervening=intervening):
                anchor = self.anchor(intervening, self.blue)
                epoch = self.replay(anchor)
                self.assertIsNotNone(epoch)
                self.assertAlmostEqual(epoch + self.first.start, 10. + math.log(600 / 105) / 1.45, delta=.015)
                self.assertGreaterEqual(anchor.fit["gold_tap_timing"]["confirmed_frames"], 3)
                self.assertEqual(anchor.fit["fit_window"], "wide_trajectory")

    def test_ambiguous_or_invalid_context_cannot_explain_the_second_head(self):
        for invalid in (replace(self.pink, flick=True), replace(self.pink, flick=2), replace(self.pink, kind="unknown"),
                        replace(self.pink, points=(Point(1., 2, 12),)),
                        replace(self.pink, points=(Point(1.4, 2, 13),)),
                        replace(self.second, points=(Point(1.21, 7, 3, 2),)),
                        replace(self.second, points=(Point(1.2, 6, 4, 2),))):
            with self.subTest(invalid=invalid):
                self.assertIsNone(self.replay(self.anchor(self.pink, invalid)))

    def test_wrong_delay_unknown_source_missing_seed_and_gap_cannot_start(self):
        for options in ({"delay": .125}, {"noise_front": True}, {"connected": True},
                        {"start": 5}, {"gap": True}):
            with self.subTest(options=options):
                self.assertIsNone(self.replay(self.anchor(), **options))

    def test_bounded_frame_gap_needs_an_independent_prediction_and_distinct_frames(self):
        for shift in (0., .18):
            with self.subTest(shift=shift):
                anchor = self.anchor()
                for elapsed in (0., .032, .064, .096, .128):
                    self.assertIsNone(anchor.observe(self.frame(self.head(elapsed)), 10. + elapsed))
                for step in range(12):
                    elapsed = .58 + step * .032
                    frame = self.frame(self.head(elapsed + shift), self.head(elapsed + shift - .2))
                    epoch = anchor.observe(frame, 10. + elapsed, capture_seconds=.1)
                    if epoch is not None:
                        break
                    count = anchor.gold_tap_timing.confirmed_frames
                    self.assertIsNone(anchor.observe(frame, 10. + elapsed, capture_seconds=.1))
                    self.assertEqual(anchor.gold_tap_timing.confirmed_frames, count)
                self.assertEqual(epoch is not None, shift == 0.)

    def test_later_slide_must_match_its_own_time_and_cannot_replace_the_tap(self):
        slide = Gesture((Point(1.4, 7, 3), Point(1.9, 7, 3, 2)), 'slide', critical=True)
        for include_tap, slide_delay, accepted in ((True, .4, True), (True, .34, False), (False, .4, False)):
            with self.subTest(include_tap=include_tap, slide_delay=slide_delay):
                anchor = self.anchor(slide)
                for step in range(21):
                    elapsed = step * .05
                    heads = [self.head(elapsed)]
                    if elapsed >= .2 and include_tap:
                        heads.append(self.head(elapsed - .2))
                    if elapsed >= .4:
                        heads.append(self.head(elapsed - slide_delay))
                    epoch = anchor.observe(self.frame(*heads), 10. + elapsed, capture_seconds=.03)
                    if epoch is not None:
                        break
                self.assertEqual(epoch is not None, accepted)

    def test_already_supported_mixed_chart_respects_explicit_rollback(self):
        other = replace(self.second, points=(Point(1.5, 6, 4, 2),))
        with patch.dict(os.environ, {"MAAPJSK_GOLD_TAP_MIXED_CONTEXT_GUARD": "0"}):
            self.assertIsNone(self.anchor(other).gold_tap_timing)

    def test_timing_does_not_spend_the_handoff_margin_or_truncate_competitors(self):
        tail = [replace(self.second, points=(Point(1.3 + i * .01, 7, 3, 2),)) for i in range(32)]
        self.assertIsNone(self.anchor(self.pink, *tail).gold_tap_timing)
        anchor = self.anchor()
        for step in range(21):
            elapsed = step * .05
            heads = [self.head(elapsed)]
            if elapsed >= .2:
                heads.append(self.head(elapsed - .2))
            self.assertIsNone(anchor.observe(self.frame(*heads), 10. + elapsed, capture_seconds=.8))
        self.assertGreaterEqual(anchor.gold_tap_timing.confirmed_frames, 3)

    def test_rear_alone_cannot_continue_after_pair_and_passed_head_still_rejects(self):
        anchor = self.anchor()
        for step in range(10):
            elapsed = step * .05
            heads = [self.head(elapsed)]
            if elapsed >= .2:
                heads.append(self.head(elapsed - .2))
            self.assertIsNone(anchor.observe(self.frame(*heads), 10. + elapsed))
        self.assertGreater(len(anchor.samples), 6)
        before = list(anchor.samples)
        for step in range(10, 20):
            elapsed = step * .05
            self.assertIsNone(anchor.observe(self.frame(self.head(elapsed - .2)), 10. + elapsed))
        self.assertEqual(anchor.samples, before)
        with self.assertRaises(cp.FirstHeadOutsideWindow):
            anchor.observe(self.frame((self.first, 535), (self.second, 370)), 11.)


class DenseGoldSequenceTests(unittest.TestCase):
    @staticmethod
    def sequence(alternating=False):
        def tap(delay, lane, width, flick=0):
            return Gesture((Point(1. + delay, lane, width, 2),), "tap", flick=flick, critical=True)
        if alternating:
            notes = [tap(i * .074, 8 if i % 2 == 0 else 6, 2) for i in range(12)]
            notes.append(tap(.888, 8, 6, 4))
        else:
            notes = [tap(i * .08, 5, 6) for i in range(5)]
            notes.extend((tap(.8, 4, 4, 1), tap(.8, 8, 4, 1)))
        return Chart(tuple(notes), 480, ((0., 150.),))

    @staticmethod
    def project(chart, elapsed, rate, *, missing=(), delayed=0., wrong_lane=False):
        frame = np.zeros((720, 1280, 3), np.uint8)
        for i, note in enumerate(chart.gestures):
            if i in missing:
                continue
            point = note.points[0]
            delay = note.start - chart.first.start + (delayed if i else 0.)
            y = round(75 * math.exp(rate * (elapsed - delay)) - 30)
            if y < 43:
                continue
            height = round(2 + .043 * y) // 2
            width = round(point.width * (1000 / 12) * y / 570)
            x = round(640 + (point.x - 640) * y / 570 - width / 2)
            if wrong_lane and i == 6:
                x -= width
            frame[y-height-2:y+height+2, x-2:x+width+2] = (25, 200, 240)
            frame[y-height:y+height, x:x+width] = (25, 40, 250)
        return cv2.cvtColor(frame, cv2.COLOR_HSV2BGR)

    def replay(self, chart, rate, step, *, skip=(), drop_first=False, **options):
        with patch.object(cp, "GOLD_TAP_BLUE_CONTEXT_GUARD", True), patch.dict(os.environ, {
                "MAAPJSK_CHART_BOUND_HEAD_GUARD": "0", "MAAPJSK_GOLD_TAP_HEAD_GUARD": "1",
                "MAAPJSK_GOLD_TAP_FOLLOWERS_GUARD": "1"}):
            anchor = cp.StartAnchor(chart.first, minimum_samples=4, gold_tap_context_chart=chart)
        anchor.observe(np.zeros((720, 1280, 3), np.uint8), 9.)
        for i in range(80):
            dt = i * step
            if i in skip or 75 * math.exp(rate * dt) - 30 >= 510:
                continue
            img = self.project(chart, dt, rate, missing=(0,) if drop_first and i > 6 else (), **options)
            epoch = anchor.observe(img, 10. + dt, capture_seconds=.03)
            if epoch is not None:
                return anchor, epoch + chart.first.start
        return anchor, None

    def test_different_lanes_and_simultaneous_rears_recover_original_first(self):
        for alternating in (True, False):
            for rate, period in ((1.35, .032), (1.8, .032), (1.25, .042)):
                with self.subTest(alternating=alternating, rate=rate):
                    anchor, hit = self.replay(self.sequence(alternating), rate, period)
                    self.assertIsNotNone(hit)
                    self.assertAlmostEqual(hit, 10. + math.log(8.) / rate, delta=.020)
                    self.assertGreaterEqual(anchor.fit["sample_count"], 8)
                    self.assertGreaterEqual(anchor.fit["window_seconds"], .250)
                    self.assertGreaterEqual(anchor.fit["gold_tap_timing"]["confirmed_frames"], 8)
                    self.assertGreater(hit - anchor.samples[-1][0] - .051 - .030, .080)

    def test_dense_sequence_rejects_late_start_takeover_gap_wrong_time_and_wrong_lane(self):
        for options in ({"skip": range(8)}, {"drop_first": True}, {"skip": range(6, 24)},
                        {"delayed": .037}, {"wrong_lane": True}):
            with self.subTest(options=options):
                _, hit = self.replay(self.sequence(), 1.35, .032, **options)
                self.assertIsNone(hit)
