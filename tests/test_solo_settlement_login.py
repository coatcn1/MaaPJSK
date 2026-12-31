from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from project_sekai.navigator import Navigator
from project_sekai.ocr import Reading
from project_sekai.solo_live import LiveResult, SoloLive
from project_sekai.title_screen import TitleScreenDetected


class SettlementLoginTests(unittest.TestCase):
    def workflow(self, root, *, initial_title=False, destination='home', pages=()):
        clock = SimpleNamespace(now=0.)
        state = SimpleNamespace(captures=0, logged_in=False)
        pages = iter(pages)

        def frame(page):
            result = np.full((720, 1280, 3), 150, np.uint8)
            cv2.rectangle(result, (10, 10), (180, 35), (0, 0, 0), -1)
            if page == 'blank':
                return np.zeros_like(result)
            if page in ('date', 'missing_button'):
                result[248:472, 251:1029] = 235
                if page == 'date':
                    result[398:450, 534:746] = 255
            result[0, 0] = {'rewards': 1, 'title': 2, 'home': 3, 'playing': 4}.get(page, 5)
            if page == 'title':
                for x1, y1, x2, y2 in ((1049, 31, 1053, 49), (1055, 25, 1063, 56), (1070, 20, 1082, 62)):
                    result[y1:y2, x1:x2] = (226, 176, 8)
                result[26:51, 1116:1144] = (170, 95, 34)
            return result

        def capture():
            state.captures += 1
            page = destination if state.logged_in else 'title' if initial_title or state.captures >= 3 else 'rewards'
            return frame(next(pages, page))

        def match(image, name, *args):
            page = int(image[0, 0, 0])
            # 标题模板始终不匹配，复查固定品牌标识能单独完成整条重登路径。
            return (float((page == 3 and name == 'home') or (page == 4 and name in {'playing', 'life_hud'})), (0, 0))

        workflow = SoloLive.__new__(SoloLive)
        workflow.device = Mock()
        workflow.device.screenshot.side_effect = capture
        workflow.device.shell.side_effect = lambda command: ('Physical density: 240' if command == 'wm density'
                                                              else 'mCurrentFocus=com.sega.pjsekai/.Main')
        workflow.device.tap.side_effect = lambda x, y: setattr(state, 'logged_in', (x, y) == (640, 620))
        workflow.device.back.side_effect = AssertionError('标题页不得继续 BACK')
        workflow.navigator = SimpleNamespace(threshold=.83, templates={
            name: None for name in ('home', 'playing', 'life_hud', 'title_screen')}, match=match,
            _check_stop=lambda: None, _save_failure=Mock())
        workflow.navigator._check_title_screen = lambda image: Navigator._check_title_screen(workflow.navigator, image)
        workflow.ocr = Mock()
        workflow.ocr.read.side_effect = lambda image, box: Reading({
            (510, 306, 778, 337): '日付が更新されました。', (520, 335, 774, 365): 'タイトルに戻ります。',
            (608, 406, 672, 443): 'OK'}.get(box, ''), .99)
        workflow.read_result = Mock(return_value=None)
        workflow.stop_requested = lambda: False
        workflow.log = Mock()
        workflow.pause = lambda seconds: setattr(clock, 'now', clock.now + seconds)
        workflow.life_guard = SimpleNamespace(hud_seen=True)
        workflow.report_root = root / 'solo'
        return workflow, clock

    @staticmethod
    def report():
        return {'engine': 'native', 'phase': 'settlement', 'chart': {'total_note_count': 1},
                'playback': {'planned_actions': 4, 'sent_actions': 4, 'executed_actions': 4,
                             'release_confirmed': True, 'release': {'reset_executed': True,
                                 'release_proof': 'current-reset-jlog-and-cleanup'}}}

    def test_real_collection_recovers_branded_title_after_end_and_skips_unreadable_score(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workflow, clock = self.workflow(root)
            report = self.report()
            with patch('time.monotonic', side_effect=lambda: clock.now), \
                    patch('time.sleep', side_effect=workflow.pause):
                workflow.collect(report, root)
            self.assertTrue(report['returned_home'])
            self.assertTrue(report['performance_completed'])
            self.assertEqual(report['result_status'], 'unreadable')
            self.assertFalse(report['completed'])
            self.assertEqual(report['settlement_login']['status'], 'home_confirmed')
            workflow.device.tap.assert_called_once_with(640, 620)
            workflow.device.back.assert_not_called()

    def test_date_update_rechecks_ok_then_waits_for_title_and_home(self):
        for recorded in (False, True):
            with self.subTest(recorded=recorded), TemporaryDirectory() as directory:
                root = Path(directory)
                pages = ['rewards'] * 2 + ['date'] * 4 + ['blank', 'rewards', 'title', 'blank']
                workflow, clock = self.workflow(root, pages=pages)
                if recorded:
                    workflow.read_result.return_value = LiveResult(1, 0, 0, 0, 0)
                report = self.report()
                with patch('time.monotonic', side_effect=lambda: clock.now), \
                        patch('time.sleep', side_effect=workflow.pause), \
                        patch('project_sekai.diagnostics._disabled', not recorded):
                    workflow.collect(report, root)
                self.assertEqual(workflow.device.tap.call_args_list, [call(640, 424), call(640, 620)])
                workflow.device.back.assert_not_called()
                self.assertEqual(report['date_update_notice']['ok_requests'], 1)
                self.assertEqual(report['settlement_login']['status'], 'home_confirmed')
                self.assertFalse(report['requires_relogin'])
                self.assertTrue(report['returned_home'] and report['performance_completed'])
                self.assertEqual(report['completed'], recorded)
                if recorded:
                    self.assertEqual(report['judgements']['perfect'], 1)
                else:
                    self.assertEqual(report['result_status'], 'unreadable')
                    self.assertEqual(list(root.iterdir()), [])

    def test_date_update_never_taps_stale_button_when_title_already_replaced_it(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workflow, clock = self.workflow(root, pages=['rewards'] * 2 + ['date'] * 2)
            report = self.report()
            with patch('time.monotonic', side_effect=lambda: clock.now), \
                    patch('time.sleep', side_effect=workflow.pause):
                workflow.collect(report, root)
            workflow.device.tap.assert_called_once_with(640, 620)
            workflow.device.back.assert_not_called()
            self.assertEqual(report['date_update_notice']['ok_requests'], 0)
            self.assertTrue(report['performance_completed'])

    def test_date_update_counts_once_and_continues_to_next_round(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            # 登录服务已经看见两次主页，交回结算时仍可能短暂出现加载帧。
            pages = ['rewards'] * 2 + ['date'] * 3 + ['title'] * 4 + ['home', 'home', 'blank', 'home']
            workflow, clock = self.workflow(root, pages=pages)
            workflow.repository = Mock()
            workflow.repository.songs = {1: {'charts': {'easy': {
                'music_id': 1, 'difficulty': 'easy', 'sha256': 'hash', 'path': 'chart.sus', 'total_note_count': 1}}}}
            selected = SimpleNamespace(song_id=1, to_dict=lambda: {'song_id': 1})
            workflow.select = Mock(return_value=(selected, np.zeros((1, 1, 3), np.uint8)))
            workflow.prepare_task_bonus = Mock()
            workflow.prepare_playback = Mock()
            workflow.ensure_bonus_available = Mock()
            workflow.start = Mock(return_value=0)

            def play(events, epoch, offset_ms, report, folder):
                workflow.life_guard.hud_seen = True
                report['playback'] = self.report()['playback']
                workflow.read_result.return_value = LiveResult(1, 0, 0, 0, 0) if report['round'] == 2 else None

            workflow.play = Mock(side_effect=play)
            with patch('time.monotonic', side_effect=lambda: clock.now), \
                    patch('time.sleep', side_effect=workflow.pause), \
                    patch('project_sekai.solo_live.parse_sus', return_value=SimpleNamespace(duration=1)), \
                    patch('project_sekai.solo_live.compile_touches', return_value=[]):
                reports = workflow.run(2, 'easy', 'current')
            self.assertEqual(workflow.play.call_count, 2)
            self.assertEqual((workflow.performed_rounds, workflow.completed_rounds), (2, 1))
            self.assertEqual([r['round'] for r in reports], [1, 2])
            self.assertEqual([r['result_status'] for r in reports], ['unreadable', 'recorded'])
            self.assertTrue(all(r['performance_completed'] for r in reports))
            self.assertNotIn('date_update_notice', reports[1])
            self.assertEqual(workflow.device.tap.call_args_list, [call(640, 424), call(640, 620)])
            workflow.device.back.assert_not_called()

    def test_date_update_rejects_missing_proof_or_unsafe_confirmation(self):
        for defect in ('button', 'text', 'foreground', 'input', 'death', 'failed', 'stop', 'expired'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                root = Path(directory)
                last = 'missing_button' if defect == 'button' else 'date'
                workflow, clock = self.workflow(root, pages=['rewards'] * 2 + ['date'] * 2 + [last])
                report = self.report()
                if defect == 'text':
                    read = workflow.ocr.read.side_effect
                    workflow.ocr.read.side_effect = lambda f, box: (Reading('NO', .99)
                        if box == (608, 406, 672, 443) else read(f, box))
                elif defect == 'foreground':
                    workflow.device.shell.side_effect = ['mCurrentFocus=com.sega.pjsekai/.Main', 'mCurrentFocus=other']
                elif defect == 'input':
                    report['playback']['executed_actions'] = 3
                elif defect == 'death':
                    report['death_confirmed'] = True
                elif defect == 'failed':
                    report['live_status'] = 'failed'
                elif defect == 'stop':
                    workflow.stop_requested = lambda: workflow.device.screenshot.call_count >= 5
                elif defect == 'expired':
                    def slow_shell(command):
                        clock.now += 61
                        return 'mCurrentFocus=com.sega.pjsekai/.Main'
                    workflow.device.shell.side_effect = slow_shell
                expected = InterruptedError if defect == 'stop' else TimeoutError if defect == 'expired' else RuntimeError
                with patch('time.monotonic', side_effect=lambda: clock.now), \
                        patch('time.sleep', side_effect=workflow.pause), self.assertRaises(expected):
                    workflow.collect(report, root)
                self.assertTrue(report['requires_relogin'])
                self.assertFalse(report.get('performance_completed'))
                workflow.device.tap.assert_not_called()
                workflow.device.back.assert_not_called()

    def test_date_update_stuck_after_ok_never_retries_or_counts_the_round(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workflow, clock = self.workflow(root, pages=['rewards'] * 2 + ['date'] * 15)
            report = self.report()
            workflow.pause = lambda seconds: setattr(clock, 'now', clock.now + (20 if workflow.device.tap.called else seconds))
            with patch('time.monotonic', side_effect=lambda: clock.now), self.assertRaises(TimeoutError):
                workflow.collect(report, root)
            workflow.device.tap.assert_called_once_with(640, 424)
            workflow.device.back.assert_not_called()
            self.assertTrue(report['requires_relogin'])
            self.assertFalse(report.get('performance_completed'))

    def test_date_update_conflicting_play_screen_forbids_login_or_credit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pages = ['rewards'] * 2 + ['date'] * 3 + ['title', 'playing']
            workflow, clock = self.workflow(root, pages=pages)
            report = self.report()
            with patch('time.monotonic', side_effect=lambda: clock.now), \
                    patch('time.sleep', side_effect=workflow.pause), self.assertRaisesRegex(RuntimeError, '演奏画面'):
                workflow.collect(report, root)
            workflow.device.tap.assert_called_once_with(640, 424)
            workflow.device.back.assert_not_called()
            self.assertFalse(report.get('performance_completed'))

    def test_title_before_end_or_with_incomplete_input_never_logs_in(self):
        for defect in ('end_missing', 'input_missing', 'reset_missing', 'playback_error', 'death'):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                root = Path(directory)
                workflow, clock = self.workflow(root, initial_title=True)
                report = self.report()
                if defect != 'end_missing':
                    report['end_detection'] = {'confirmation_frames': 2, 'input_and_release_complete': True}
                if defect == 'input_missing':
                    report['playback']['executed_actions'] = 3
                elif defect == 'reset_missing':
                    report['playback']['release']['reset_executed'] = False
                elif defect == 'playback_error':
                    report['playback_error'] = 'original input failure'
                elif defect == 'death':
                    report['death_confirmed'] = True
                with patch('time.monotonic', side_effect=lambda: clock.now), self.assertRaisesRegex(RuntimeError, '标题'):
                    workflow.collect(report, root)
                workflow.device.tap.assert_not_called()
                workflow.device.back.assert_not_called()
                self.assertFalse(report.get('performance_completed', False))

    def test_login_that_reaches_playing_never_claims_home_or_adds_back(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workflow, clock = self.workflow(root, destination='playing')
            report = self.report()
            with patch('time.monotonic', side_effect=lambda: clock.now), \
                    patch('time.sleep', side_effect=workflow.pause), self.assertRaises(TimeoutError):
                workflow.collect(report, root)
            self.assertFalse(report.get('performance_completed', False))
            workflow.device.back.assert_not_called()
            self.assertLessEqual(clock.now, 62.)

    def test_collected_judgements_survive_title_login_without_replaying(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workflow, clock = self.workflow(root)
            workflow.read_result = Mock(return_value=LiveResult(1, 0, 0, 0, 0))
            report = self.report()
            with patch('time.monotonic', side_effect=lambda: clock.now), \
                    patch('time.sleep', side_effect=workflow.pause):
                workflow.collect(report, root)
            self.assertTrue(report['completed'])
            self.assertEqual(report['judgements']['perfect'], 1)
            workflow.device.tap.assert_called_once_with(640, 620)
            workflow.device.back.assert_not_called()

    def test_title_login_cannot_extend_the_original_settlement_deadline(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workflow, clock = self.workflow(root, initial_title=True, destination='title')
            report = self.report()
            report['end_detection'] = {'confirmation_frames': 2, 'input_and_release_complete': True}
            clock.now = 119.
            error = TitleScreenDetected(workflow.device.screenshot())
            with patch('time.monotonic', side_effect=lambda: clock.now), \
                    patch('time.sleep', side_effect=workflow.pause), self.assertRaises(TimeoutError):
                workflow.recover_settlement_title(report, root, error, 120.)
            self.assertLessEqual(clock.now, 120.25)
            self.assertEqual(workflow.settlement_login.report['title_requests'], 1)
            workflow.device.back.assert_not_called()


if __name__ == '__main__':
    unittest.main()
