import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np
from project_sekai.song_identity import SongMatcher
from project_sekai.ocr import Reading


class SharedCoverIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ids = [701, 702, 703, 704]
        self.songs = {i: {'title': 'same', 'charts': {}, 'jacket': {'path': 'cover',
                      'sha256': hashlib.sha256(b'cover').hexdigest()}} for i in self.ids}
        (self.root / 'cover').write_bytes(b'cover')
        self.master = {
            'musics': [{'id': i, 'title': 'same'} for i in self.ids],
            'musicDifficulties': [{'musicId': i, 'musicDifficulty': 'expert' if i == 701 else 'append'} for i in self.ids]}

    def matcher(self):
        manifest = {'master': {}}
        for name, data in self.master.items():
            body = json.dumps(data).encode()
            (self.root / name).write_bytes(body)
            manifest['master'][name] = {'path': name, 'sha256': hashlib.sha256(body).hexdigest()}
        matcher = SongMatcher.__new__(SongMatcher)
        matcher.repository = SimpleNamespace(root=self.root, songs=self.songs, manifest=manifest)
        matcher.ids = self.ids
        matcher.features = np.ones((4, 2)) * .25
        matcher.registered_cover = Mock(side_effect=lambda song_id, _: {'song_id': song_id, 'confirmed': True})
        return matcher

    def identify(self, matcher, difficulty='expert'):
        with patch('project_sekai.song_identity.thumbnail', return_value=np.array([1., 0.])):
            return matcher.identify(np.zeros((256, 256, 3), np.uint8), Reading('same', .99),
                                    'cooperative_final', read_actual_difficulty=lambda: difficulty)

    def test_full_candidate_set_uses_master_without_downloaded_charts(self):
        matcher = self.matcher()
        self.assertEqual(self.identify(matcher)[0], 701)
        self.assertEqual(matcher.last_evidence['shared_cover']['candidates'], self.ids)
        self.assertEqual(len(matcher.last_evidence['shared_cover']['feature_checks']), 4)

    def test_missing_or_ambiguous_difficulty_rejects(self):
        for difficulty in (None, 'append', 'master'):
            with self.subTest(difficulty=difficulty), self.assertRaises(ValueError):
                self.identify(self.matcher(), difficulty)

    def test_partial_manifest_rejects_even_when_local_title_is_unique(self):
        matcher = self.matcher()
        matcher.repository.songs = {701: self.songs[701]}
        matcher.ids = [701]
        matcher.features = np.ones((1, 2))
        with self.assertRaises(ValueError):
            self.identify(matcher)

    def test_missing_master_row_unknown_difficulty_and_hash_damage_reject(self):
        baseline = json.loads(json.dumps(self.master))
        for change in ('missing', 'unknown', 'hash'):
            with self.subTest(change=change):
                self.master = json.loads(json.dumps(baseline))
                matcher = self.matcher()
                if change == 'missing':
                    self.master['musicDifficulties'] = self.master['musicDifficulties'][:-1]
                    matcher = self.matcher()
                elif change == 'unknown':
                    self.master['musicDifficulties'][-1]['musicDifficulty'] = 'other'
                    matcher = self.matcher()
                else:
                    (self.root / 'musicDifficulties').write_bytes(b'broken')
                with self.assertRaises(ValueError):
                    self.identify(matcher)

    def test_explicit_other_cover_conflicts(self):
        matcher = self.matcher()
        matcher.repository.songs[999] = {'title': 'other', 'charts': {}}
        matcher.ids = [999, *self.ids]
        matcher.features = np.array([[.99, 0], *[[.1, 0]] * 4])
        with self.assertRaisesRegex(ValueError, '冲突'):
            self.identify(matcher)

    def test_one_shot_does_not_use_task_difficulty(self):
        matcher = self.matcher()
        with patch('project_sekai.song_identity.thumbnail', return_value=np.array([1., 0.])):
            with self.assertRaises(ValueError):
                matcher.identify(np.zeros((256, 256, 3), np.uint8), Reading('same', .99), 'one_shot_final')

class OpeningSharedCoverIdentityTests(SharedCoverIdentityTests):
    def setUp(self):
        super().setUp()
        for song in self.songs.values():
            song['title'] = '初音ミクの激唱'
        for row in self.master['musics']:
            row['title'] = '初音ミクの激唱'
        self.master['musics'].append({'id': 999, 'title': '別の楽曲'})

    def identify(self, matcher, difficulty='expert', text='初音三クの激唱', confidence=.98):
        matcher.shared_cover_opening_identity = True
        with patch('project_sekai.song_identity.thumbnail', return_value=np.array([1., 0.])):
            return matcher.identify(np.zeros((256, 256, 3), np.uint8), Reading(text, confidence),
                                    'one_shot_final', read_actual_difficulty=lambda: difficulty,
                                    read_group_title=lambda: getattr(matcher, 'group_reading', Reading('初音ミクの激唱', .99)))

    def test_fuzzy_title_is_ranked_across_complete_master_groups(self):
        matcher = self.matcher()
        self.assertEqual(self.identify(matcher)[0], 701)
        self.assertGreater(matcher.last_evidence['shared_title_group']['margin'], .08)

    def test_fuzzy_nomination_needs_exact_high_confidence_reread(self):
        for reading in (Reading('初音三クの激唱', .99), Reading('別の楽曲', .99), Reading('初音ミクの激唱', .89)):
            matcher = self.matcher()
            matcher.group_reading = reading
            with self.subTest(reading=reading), self.assertRaises(ValueError):
                self.identify(matcher)

    def test_ordinary_one_shot_keeps_task_difficulty_without_badge_ocr(self):
        self.master['musics'] = [{'id': 701, 'title': '初音ミクの激唱'}]
        matcher = self.matcher()
        matcher.repository.songs = {701: self.songs[701]}
        matcher.ids = [701]
        matcher.features = np.ones((1, 2))
        matcher.shared_cover_opening_identity = True
        matcher.read_opening_text = Mock(return_value=Reading('初音ミクの激唱', .99))
        with patch('project_sekai.song_identity.thumbnail', return_value=np.array([1., 0.])):
            self.assertEqual(matcher.match(np.zeros((720, 1280, 3), np.uint8), 'master', 'one_shot_final').song_id, 701)
        self.assertEqual(matcher.read_opening_text.call_count, 1)

    def test_nearby_other_title_group_rejects(self):
        self.master['musics'].append({'id': 998, 'title': '初音三クの激唱'})
        with self.assertRaises(ValueError):
            self.identify(self.matcher())

    def test_low_confidence_and_unrelated_text_reject(self):
        for text, confidence in [('初音三クの激唱', .89), ('別の楽曲', .99)]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.identify(self.matcher(), text=text, confidence=confidence)

    def test_explicit_other_title_conflicts_with_verified_cover_group(self):
        matcher = self.matcher()
        matcher.repository.songs[999] = {'title': '別の楽曲', 'charts': {}}
        matcher.features = np.ones((4, 2)) * .5
        with self.assertRaisesRegex(ValueError, '冲突'):
            self.identify(matcher, text='別の楽曲')

    def test_same_digest_outside_title_group_rejects(self):
        self.songs[999] = dict(self.songs[701], title='別の楽曲')
        with self.assertRaises(ValueError):
            self.identify(self.matcher())


class SavedSharedCoverRegressionTests(unittest.TestCase):
    def test_gekishou_master_original_frame_all_opening_modes(self):
        from project_sekai.chart_catalog import ChartRepository
        from project_sekai.song_identity import read_image
        from project_sekai.ocr import LineOcr
        root = Path(__file__).resolve().parents[1]
        source = root / '.local/mfa-generic/debug/one-shot-chart-runs/20261204-142138-93c00c57/identity-unconfirmed.png'
        model = root / '.local/mfa-generic/resource/models/song_title_ocr'
        if not source.exists() or not (model / 'inference.onnx').exists():
            self.skipTest('本机原帧与OCR模型未提供')
        matcher = SongMatcher(ChartRepository(root / 'resource/charts'), LineOcr(model))
        matcher.shared_cover_opening_identity = True
        frame = read_image(source)
        for phase in ('one_shot_final', 'final', 'cooperative_final'):
            with self.subTest(phase=phase):
                self.assertEqual(matcher.match(frame, 'master', phase).song_id, 131)
                self.assertEqual(matcher.last_evidence['shared_cover']['actual_difficulty'], 'master')
                self.assertEqual(matcher.last_evidence['shared_cover_badge_retry']['grayscale']['text'], 'MASTER')
            with self.assertRaises(ValueError):
                matcher.match(frame, 'append', phase)
            blank = frame.copy()
            blank[653:692, 65:320] = 0
            with self.assertRaises(ValueError):
                matcher.match(blank, 'master', phase)
        matcher.shared_cover_opening_identity = False
        with self.assertRaises(ValueError):
            matcher.match(frame, 'master', 'one_shot_final')

    def test_saved_frames_with_real_ocr(self):
        from project_sekai.chart_catalog import ChartRepository
        from project_sekai.song_identity import read_image
        from project_sekai.ocr import LineOcr
        root = Path(__file__).resolve().parents[1]
        frames = root / '.local/mfa-generic/debug/cooperative-chart-runs/20261204-123844-e4b5f50f/attempt-1'
        model = root / '.local/mfa-generic/resource/models/song_title_ocr'
        if not (frames / 'preplay-life-07.png').exists() or not (model / 'inference.onnx').exists():
            self.skipTest('本机原帧与OCR模型未提供')
        matcher = SongMatcher(ChartRepository(root / 'resource/charts'), LineOcr(model))
        matcher.cooperative_title_grayscale = True
        for name, phase in [('prepare.png', 'cooperative_prepare'), ('preplay-life-07.png', 'cooperative_final')]:
            with self.subTest(name=name):
                self.assertEqual(matcher.match(read_image(frames / name), 'expert', phase).song_id, 131)
        with self.assertRaises(ValueError):
            matcher.match(read_image(frames / 'identity-unconfirmed.png'), 'expert', 'cooperative_final')
        with self.assertRaises(ValueError):
            matcher.match(read_image(frames / 'preplay-life-07.png'), 'master', 'cooperative_final')


class CooperativeRetryMessageTests(unittest.TestCase):
    def test_zero_input_death_does_not_announce_or_reserve_retry(self):
        from project_sekai.cooperative_live import CooperativeLive
        workflow = CooperativeLive.__new__(CooperativeLive)
        workflow.check_runtime_stop = Mock()
        workflow.record_retry_death = Mock()
        workflow.failure_retry_budget = Mock()
        workflow.safe_log = Mock()
        workflow.pending_native_player = None
        report = {'death_confirmed': True, 'failure_retry': {'limit': 5, 'retries_used': 0},
                  'background_exit': {'confirmed': True, 'touch_cleanup': 'no_gameplay_started'}}
        self.assertFalse(workflow.retry_dead_performance(report, Path('.')))
        workflow.failure_retry_budget.reserve_retry.assert_not_called()
        workflow.safe_log.assert_not_called()

    def test_retry_notice_follows_reservation_and_persistence(self):
        from project_sekai.cooperative_live import CooperativeLive
        workflow = CooperativeLive.__new__(CooperativeLive)
        workflow.check_runtime_stop = Mock()
        workflow.record_retry_death = Mock()
        workflow._failure_retry_event_id = 'event'
        workflow.pending_native_player = None
        order = []
        workflow.failure_retry_budget = Mock()
        workflow.failure_retry_budget.reserve_retry.side_effect = lambda _: order.append('reserve') or True
        workflow.persist_runtime_report = Mock(side_effect=lambda *_: order.append('persist'))
        workflow.safe_log = Mock(side_effect=lambda _: order.append('notice'))
        workflow.restart_after_death = Mock(side_effect=RuntimeError('stop after notice'))
        with patch('project_sekai.cooperative_live.release_finished', return_value=True), self.assertRaises(RuntimeError):
            workflow.retry_dead_performance({'background_exit': {'confirmed': True}}, Path('.'))
        self.assertEqual(order[:3], ['reserve', 'persist', 'notice'])
