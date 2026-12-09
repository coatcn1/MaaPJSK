from dataclasses import replace
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2

from project_sekai import chart_player
from project_sekai.chart_catalog import ChartRepository
from project_sekai.sus_chart import Chart, Gesture, Point, parse_sus


FLAG = 'MAAPJSK_GOLD_TAP_BLUE_CONTEXT_GUARD'


class GoldTapBlueContextTests(unittest.TestCase):
    def replay_frames(self, root, evidence):
        frames = []
        for item in evidence:
            # 真实运行保存在 attempt-1，历史私有 fixture 平铺保存；只读已有来源，不复制证据。
            candidates = (root / 'attempt-1' / item['path'], root / item['path'])
            path = next((candidate for candidate in candidates if candidate.is_file()), None)
            self.assertIsNotNone(path, f'缺少保存帧：{item["path"]}')
            frame = cv2.imread(str(path))
            self.assertIsNotNone(frame, f'保存帧无法解码：{path}')
            frames.append(frame)
        return frames

    def anchor(self, *args, **kwargs):
        # 单元测试模拟新进程的导入快照；生产进程不在任务间重读候选开关。
        enabled = (os.environ.get(FLAG) == '1'
                   and os.environ.get('MAAPJSK_GOLD_TAP_HEAD_GUARD') != '0'
                   and os.environ.get('MAAPJSK_GOLD_TAP_FOLLOWERS_GUARD') != '0')
        with patch.object(chart_player, 'GOLD_TAP_BLUE_CONTEXT_GUARD', enabled):
            return chart_player.StartAnchor(*args, **kwargs)

    def test_candidate_version_isolates_profile_and_main_rollback_restores_baseline(self):
        script = ('from project_sekai.chart_player import START_ANCHOR_VERSION; '
                  'from project_sekai.calibration import profile_key; '
                  'print(START_ANCHOR_VERSION, profile_key({"start_anchor_version": START_ANCHOR_VERSION}, "expert"))')
        results = []
        for enabled, rollback, pair, single in (('0', '1', '0', '0'), ('1', '1', '0', '0'),
                                                ('1', '1', '1', '0'), ('1', '1', '1', '1'),
                                                ('0', '1', '1', '1'), ('1', '0', '1', '1')):
            env = dict(os.environ, MAAPJSK_GOLD_TAP_BLUE_CONTEXT_GUARD=enabled,
                       MAAPJSK_GOLD_TAP_HEAD_GUARD=rollback,
                       MAAPJSK_GOLD_TAP_FOLLOWERS_GUARD='1',
                       MAAPJSK_GOLD_TAP_PAIR_GUARD=pair,
                       MAAPJSK_GOLD_TAP_SINGLE_FOLLOWER_GUARD=single,
                       MAAPJSK_TAP_FIT_OUTLIER_GUARD='0')
            results.append(subprocess.check_output([sys.executable, '-c', script], env=env, text=True).strip())
        self.assertEqual([result.split()[0] for result in results], ['28', '31', '32', '33', '30', '28'])
        self.assertEqual(len(set(results[:5])), 5)

    def test_running_process_uses_same_import_snapshot_as_version(self):
        with patch.object(chart_player, 'GOLD_TAP_BLUE_CONTEXT_GUARD', True), patch.dict(os.environ, {FLAG: '0'}):
            self.assertTrue(chart_player.StartAnchor(self.chart().first).gold_tap_blue_context_guard)
        with patch.object(chart_player, 'GOLD_TAP_BLUE_CONTEXT_GUARD', False), patch.dict(os.environ, {FLAG: '1'}):
            self.assertFalse(chart_player.StartAnchor(self.chart().first).gold_tap_blue_context_guard)

    def test_interleaved_blue_and_disjoint_gold_keep_only_exact_overlap_follower(self):
        first = Gesture((Point(1.25, 2, 4, 2),), 'tap', critical=True)
        blue = Gesture((Point(1.5625, 5, 3, 1),), 'tap')
        disjoint = Gesture((Point(1.71875, 10, 4, 2),), 'tap', critical=True)
        follower = replace(first, points=(Point(2.1875, 2, 4, 2),))
        chart = Chart((first, blue, disjoint, follower), 480, ((0., 192.),))
        self.assertEqual(chart_player.gold_tap_following_context(chart), ())
        self.assertEqual(chart_player.gold_tap_following_context(chart, skip_blue_taps=True), (follower,))

    def chart(self):
        # 两颗同轨金 TAP 后出现更宽的蓝 TAP，保留可由正式解析器读取的谱面结构。
        return parse_sus('#BPM01:120\n#00008:01\n#0001c:0000222200000000\n#0001b:0000000000130000\n')

    def test_explicit_candidate_keeps_exact_gold_follower_despite_later_blue_overlap(self):
        chart = self.chart()
        self.assertEqual([(g.start, g.points[0].lane, g.points[0].width, g.critical) for g in chart.gestures],
                         [(.5, 12, 2, True), (.75, 12, 2, True), (1.25, 11, 3, False)])
        self.assertEqual(chart_player.gold_tap_following_context(chart), ())
        self.assertEqual(chart_player.gold_tap_following_context(chart, skip_blue_taps=False), ())
        self.assertEqual(chart_player.gold_tap_following_context(chart, skip_blue_taps=True), (chart.gestures[1],))

    def test_candidate_rejects_illegal_blue_and_other_overlapping_conflicts(self):
        chart = self.chart()
        first, later, blue = chart.gestures
        variants = [replace(blue, kind=kind) for kind in ('trace', 'slide', 'unknown')]
        variants.extend(replace(blue, **{key: value}) for key, value in
                        [('critical', True), ('critical', 0), ('flick', 1), ('flick', False)])
        variants.extend(replace(blue, points=(point,)) for point in
                        [Point(.5, 11, 3, 1), Point(.5 + 1e-12, 11, 3, 1),
                         Point(float('nan'), 11, 3, 1), Point(float('inf'), 11, 3, 1),
                         Point(True, 11, 3, 1), Point(1.25, True, 13, 1),
                         Point(1.25, 12, True, 1), Point(1.25, 11., 3, 1),
                         Point(1.25, 11, 4, 1), Point(1.25, 11, 3, True),
                         Point(1.25, 11, 3, 2), Point(1.25, 11, 3, 1, 1),
                         Point(1.25, 11, 3, 1, False)])
        variants.append(replace(blue, points=(blue.points[0], blue.points[0])))
        variants.append(replace(blue, points=(SimpleNamespace(time=1.25, lane=11, width=3, kind=1, direction=0),)))
        for invalid in variants:
            with self.subTest(invalid=invalid):
                changed = replace(chart, gestures=(first, later, invalid))
                self.assertEqual(chart_player.gold_tap_following_context(changed, skip_blue_taps=True), ())

    def test_candidate_preserves_gold_follower_time_lane_width_contract(self):
        chart = self.chart()
        first, later, blue = chart.gestures
        for point in (Point(.5, 12, 2, 2), Point(.75, 11, 2, 2),
                      Point(.75, 12, 1, 2), Point(.75, 12, 2, 6), Point(1.51, 12, 2, 2)):
            with self.subTest(point=point):
                changed = replace(chart, gestures=(first, replace(later, points=(point,)), blue))
                self.assertEqual(chart_player.gold_tap_following_context(changed, skip_blue_taps=True), ())
        self.assertEqual(chart_player.validated_gold_tap_followers(first,
            (replace(later, points=(Point(.4, 12, 2, 2),)),)), ())

    def test_new_flag_is_default_off_requires_exact_one_and_freezes_context(self):
        chart = self.chart()
        for initial in (None, '', '0', '1', 'true', 'other'):
            with self.subTest(initial=initial), patch.dict(os.environ, {}):
                os.environ.pop(FLAG, None)
                if initial is not None:
                    os.environ[FLAG] = initial
                anchor = self.anchor(chart.first, gold_tap_context_chart=chart)
                os.environ[FLAG] = '0' if initial == '1' else '1'
                self.assertEqual(anchor.gold_tap_blue_context_guard, initial == '1')
                self.assertEqual(anchor.gold_tap_following_gestures, (chart.gestures[1],) if initial == '1' else ())

    def test_head_and_follower_rollback_override_candidate_and_wrong_chart_is_rejected(self):
        chart = self.chart()
        for original in ('MAAPJSK_GOLD_TAP_HEAD_GUARD', 'MAAPJSK_GOLD_TAP_FOLLOWERS_GUARD'):
            with self.subTest(original=original), patch.dict(os.environ, {FLAG: '1', original: '0'}):
                anchor = self.anchor(chart.first, gold_tap_context_chart=chart)
                self.assertFalse(anchor.gold_tap_blue_context_guard)
                self.assertEqual(anchor.gold_tap_following_gestures, ())
        with patch.dict(os.environ, {FLAG: '1'}):
            anchor = self.anchor(replace(chart.first), gold_tap_context_chart=chart)
        self.assertEqual(anchor.gold_tap_following_gestures, ())

    def test_private_song443_replay_accepts_original_fit_before_window_expires(self):
        # 私有原始报告、来源帧和曲库只通过显式路径读取，不复制到公开源码或发行资产。
        run = os.environ.get('MAAPJSK_GOLD_TAP_BLUE_REPLAY_RUN')
        chart_root = os.environ.get('MAAPJSK_GOLD_TAP_BLUE_REPLAY_CHART_ROOT')
        if not run or not chart_root:
            self.skipTest('未提供私有重叠蓝 TAP 复现报告及曲库')
        root = Path(run)
        report = json.loads((root / 'report.json').read_text(encoding='utf-8-sig'))
        chart = parse_sus(ChartRepository(Path(chart_root)).load_chart(443, 'expert'))
        evidence = report['anchor_frames']
        frames = self.replay_frames(root, evidence)
        with patch.dict(os.environ, {FLAG: '0'}):
            original = self.anchor(chart.first, minimum_samples=4, gold_tap_context_chart=chart)
        with self.assertRaises(chart_player.FirstHeadOutsideWindow):
            for original_index, (frame, item) in enumerate(zip(frames, evidence)):
                original.observe(frame, item['captured_at'])
        self.assertEqual(original_index, 32)
        self.assertEqual(len(original.samples), 5)
        with patch.dict(os.environ, {FLAG: '1'}):
            anchor = self.anchor(chart.first, minimum_samples=4, gold_tap_context_chart=chart)
        for index, (frame, item) in enumerate(zip(frames, evidence)):
            epoch = anchor.observe(frame, item['captured_at'], capture_seconds=item.get('capture_seconds', 0.))
            if epoch is not None:
                break
        self.assertIsNotNone(epoch)
        self.assertEqual(index, 21)
        self.assertAlmostEqual(epoch, 15348.76260707041, places=6)
        self.assertAlmostEqual(anchor.samples[-1][1], 239.)
        self.assertTrue(anchor.fit['gold_tap_blue_context_guard'])
        self.assertLess(anchor.fit['residual_pixels'], 12.)
        first_touch = chart_player.compile_touches(chart)[0].time
        self.assertGreater(epoch + first_touch - .051 - item['captured_at'], item.get('capture_seconds', 0.) + .080)

    def test_private_interleaved_replay_retains_boundary_rejection_and_handoff_margin(self):
        # 保存原帧仅从显式私有路径读取；对照与候选均使用真实帧时间，不合成轨迹。
        run = os.environ.get('MAAPJSK_GOLD_TAP_INTERLEAVED_REPLAY_RUN')
        chart_root = os.environ.get('MAAPJSK_GOLD_TAP_BLUE_REPLAY_CHART_ROOT')
        if not run or not chart_root:
            self.skipTest('未提供私有交错首头报告及曲库')
        root = Path(run)
        report = json.loads((root / 'report.json').read_text(encoding='utf-8-sig'))
        chart = parse_sus(ChartRepository(Path(chart_root)).load_chart(574, 'expert'))
        evidence = report['anchor_frames']
        frames = self.replay_frames(root, evidence)
        with patch.dict(os.environ, {FLAG: '0'}):
            original = self.anchor(chart.first, minimum_samples=4, gold_tap_context_chart=chart)
        with self.assertRaises(chart_player.FirstHeadOutsideWindow):
            for frame, item in zip(frames, evidence):
                self.assertIsNone(original.observe(frame, item['captured_at']))
        self.assertEqual(len(original.samples), 20)
        with patch.dict(os.environ, {FLAG: '1'}):
            anchor = self.anchor(chart.first, minimum_samples=4, gold_tap_context_chart=chart)
        for index, (frame, item) in enumerate(zip(frames, evidence)):
            epoch = anchor.observe(frame, item['captured_at'], capture_seconds=.045)
            if epoch is not None:
                break
        self.assertEqual(index, 21)
        self.assertIsNotNone(epoch)
        self.assertAlmostEqual(epoch, 15797.014728310933, places=6)
        self.assertLess(anchor.fit['residual_pixels'], 4.)
        self.assertGreater(epoch + chart_player.compile_touches(chart)[0].time - .051
                           - item['captured_at'], .045 + .080)
        # 已下越界的同组来源依然终止，不允许候选用后继芯重新建立首头。
        with self.assertRaises(chart_player.FirstHeadOutsideWindow):
            anchor.observe(frames[-1], evidence[-1]['captured_at'])


if __name__ == '__main__':
    unittest.main()
