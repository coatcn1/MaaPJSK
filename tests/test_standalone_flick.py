import itertools
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from project_sekai import sus_chart
from project_sekai.chart_player import compile_touches, validate_touches, first_note_color


HEADER = '#REQUEST "ticks_per_beat 480"\n#00002:4\n#BPM01:120\n#00008:01\n'
ROOT = Path(__file__).resolve().parents[1]


class StandaloneFlickTests(unittest.TestCase):
    def parse(self, body, enabled=True):
        with patch.object(sus_chart, "STANDALONE_FLICK_GUARD", enabled), \
                patch.object(sus_chart, "SUS_EASING_DIRECTION_GUARD", True):
            return sus_chart.parse_sus(HEADER + body)

    def test_old_parser_omits_independent_direction(self):
        body = '#00012:11\n#00157:0015'
        self.assertEqual(len(self.parse(body, False).gestures), 1)
        chart = self.parse(body)
        self.assertEqual(len(chart.gestures), 2)
        point = chart.gestures[1].points[0]
        self.assertEqual((point.time, point.lane, point.width, point.direction), (3., 7, 5, 1))

    def test_standalone_directions_width_and_lanes(self):
        for lane, width, direction in itertools.product((2, 7, 13), (1, 2), (1, 3, 4)):
            if lane + width > 14:
                continue
            with self.subTest(lane=lane, width=width, direction=direction):
                chart = self.parse(f'#0005{lane:x}:{direction}{width}')
                point = chart.first.points[0]
                self.assertEqual((point.lane, point.width, chart.first.flick), (lane, width, direction))
                self.assertEqual(first_note_color(chart.first), 'pink')
                touches = compile_touches(chart)
                self.assertAlmostEqual(touches[0].time, -.018)
                self.assertEqual(touches[0].x, round(point.x))
                self.assertEqual(sum(t.kind == 'down' for t in touches), 1)
                self.assertTrue(any(t.kind == 'move' for t in touches))
                validate_touches(touches)

    def test_attached_short_slide_and_hidden_markers_never_duplicate(self):
        for body in ('#00017:12\n#00057:12',
                     '#000370:1200\n#000370:0022\n#00057:0012',
                     '#00017:72\n#00057:12\n#00012:11'):
            old, new = self.parse(body, False), self.parse(body)
            self.assertEqual(old, new)

    def test_easing_and_decorative_channels_do_not_generate_flicks(self):
        for direction in (2, 5, 6):
            chart = self.parse(f'#00012:11\n#00157:{direction}2\n#001970:12')
            self.assertEqual(len(chart.gestures), 1)
            self.assertFalse(chart.first.flick)

    def test_ambiguous_independent_sources_keep_old_skip_in_both_row_orders(self):
        pairs = (('#00057:12', '#00057:22'), ('#00057:12', '#00057:52'),
                 ('#00057:12', '#00057:62'), ('#00057:12', '#00057:32'),
                 ('#00057:12', '#00057:13'), ('#00057:12', '#000970:12'))
        for pair in pairs:
            for rows in (pair, pair[::-1]):
                body = '#00012:11\n' + '\n'.join(rows)
                with self.subTest(rows=rows):
                    self.assertEqual(self.parse(body), self.parse(body, False))
                    self.assertEqual(len(self.parse(body).gestures), 1)

    def test_identical_duplicates_coalesced_invalid_width_keeps_original_rejection(self):
        self.assertEqual(len(self.parse('#00057:12\n#00057:12').gestures), 1)
        for body in ('#0005d:12', '#00057:10'):
            with self.assertRaises(ValueError):
                self.parse(body)

    def test_real_797_expert_adds_26_gestures_and_known_missing_down(self):
        paths = list((ROOT / 'resource/charts/sekai-jp/797').glob('expert-*.sus'))
        if not paths:
            self.skipTest('本机797 EXPERT谱面未提供')
        text = paths[0].read_text(encoding='utf-8-sig')
        with patch.object(sus_chart, 'NONJUDGEMENT_SLIDE_GUARD', True):
            old, new = self.parse(text, False), self.parse(text)
        added = [g for g in new.gestures if g not in old.gestures]
        self.assertEqual(len(added), 26)
        self.assertTrue(all(g in new.gestures for g in old.gestures))
        missing = next(g for g in added if abs(g.start - 6.461538461538462) < 1e-9)
        self.assertEqual((missing.points[0].lane, missing.points[0].width, missing.flick), (7, 5, 1))
        touches = compile_touches(new)
        self.assertTrue(any(t.kind == 'down' and abs(t.time - (missing.start - .018)) < 1e-9
                            and t.x == round(missing.points[0].x) for t in touches))
        self.assertTrue(any(abs(g.start - 28.615384615384617) < 1e-9 for g in added))
        validate_touches(touches)

    def test_source_default_is_off_and_import_freezes_guard(self):
        code = """import json, os
os.environ.pop('MAAPJSK_STANDALONE_FLICK_GUARD', None)
from project_sekai import sus_chart
before = sus_chart.STANDALONE_FLICK_GUARD
os.environ['MAAPJSK_STANDALONE_FLICK_GUARD'] = '1'
print(json.dumps([before, sus_chart.STANDALONE_FLICK_GUARD]))
"""
        result = subprocess.run([sys.executable, '-X', 'utf8', '-c', code], cwd=ROOT,
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), [False, False])

    def test_versions_and_calibration_profile_keys_are_disjoint(self):
        code = """import importlib, itertools, json, os
from project_sekai import sus_chart, chart_player
names = ['ERASED_SLIDE', 'HIDDEN_SLIDE_FRAGMENT', 'SUS_EASING_DIRECTION', 'NONJUDGEMENT_SLIDE', 'TRACE_CONTACT_CHAIN']
versions = [set(), set()]
for standalone in (0, 1):
 for flags in itertools.product((0, 1), repeat=len(names)):
  for name, flag in zip(names, flags): os.environ['MAAPJSK_' + name + '_GUARD'] = str(flag)
  os.environ['MAAPJSK_STANDALONE_FLICK_GUARD'] = str(standalone)
  importlib.reload(sus_chart); importlib.reload(chart_player)
  versions[standalone].update((chart_player.TOUCH_PLAN_VERSION, chart_player.SLIDE_NODE_TOUCH_PLAN_VERSION))
print(json.dumps([sorted(v) for v in versions]))
"""
        result = subprocess.run([sys.executable, '-X', 'utf8', '-c', code], cwd=ROOT,
                                capture_output=True, text=True, check=True)
        old, new = map(set, json.loads(result.stdout))
        self.assertFalse(old & new)
        self.assertIn(178, new)
        self.assertIn(179, new)
        from project_sekai.calibration import profile_key
        self.assertNotEqual(profile_key({'touch_plan_version': 50}, 'expert'),
                            profile_key({'touch_plan_version': 178}, 'expert'))
