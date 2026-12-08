import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from project_sekai.game_timing import (COMBO_AREA, JUDGEMENT_AREA, TIMING_AREA,
                                       GameTimingTemplates)
from project_sekai.song_identity import write_image


def glyph(text):
    mask = np.zeros((33, 160 if text == 'PERFECT' else 145 if text == 'GREAT' else 75), np.uint8)
    cv2.putText(mask, text, (3, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, 255, 2, cv2.LINE_8)
    return mask


class GameTimingTemplateTests(unittest.TestCase):
    def setUp(self):
        self.masks = {name: glyph(name.upper()) for name in ('fast', 'late', 'great', 'perfect')}
        self.detector = GameTimingTemplates(self.masks)

    def frame(self, direction='fast', *, judgement='great', combo='123'):
        frame = np.zeros((720, 1280, 3), np.uint8)
        for name, area, color in [(direction, TIMING_AREA, (255, 255, 255)),
                                  (judgement, JUDGEMENT_AREA, (230, 220, 255) if judgement == 'perfect' else (255, 80, 255))]:
            if name in self.masks:
                x, y, _, _ = area
                mask = self.masks[name]
                crop = frame[y + 2:y + 2 + mask.shape[0], x + 4:x + 4 + mask.shape[1]]
                crop[mask > 0] = color
        if combo is not None:
            x, y, _, _ = COMBO_AREA
            cv2.putText(frame, combo, (x + 10, y + 70), cv2.FONT_HERSHEY_SIMPLEX, 2,
                        (255, 255, 255), 4, cv2.LINE_8)
        return frame

    def test_synthetic_fast_late_with_great_and_combo_pass_fixed_hud_match(self):
        for direction in ('fast', 'late'):
            observed = self.detector.observe(self.frame(direction))
            self.assertEqual(observed['direction'], direction)
            self.assertEqual(observed['judgement'], 'great')
            self.assertEqual(observed['reason'], 'confirmed')
            self.assertIsNotNone(observed['combo_signature'])

    def test_direction_or_great_alone_and_missing_combo_cannot_change_phase(self):
        cases = [self.frame(judgement=None), self.frame(direction=None), self.frame(combo=None)]
        for frame in cases:
            for index in range(3):
                observed = self.detector.observe(frame)
                self.assertIsNone(observed['direction'])

    def test_both_directions_above_threshold_conflict_even_with_large_score_margin(self):
        scores = iter([1., .91, 1., 0.])
        with patch.object(self.detector, '_score', side_effect=lambda *_: next(scores)):
            observed = self.detector.observe(self.frame())
        self.assertIsNone(observed['direction'])
        self.assertNotEqual(observed['reason'], 'confirmed')

    def test_perfect_template_confirms_without_direction_and_interrupts_prior_votes(self):
        observed = self.detector.observe(self.frame(direction=None, judgement='perfect'))
        self.assertIsNone(observed['direction'])
        self.assertEqual(observed['judgement'], 'perfect')
        self.assertEqual(observed['reason'], 'perfect_confirmed')

    def test_great_perfect_both_above_threshold_are_conflicting_judgements(self):
        scores = iter([1., 0., 1., .95])
        with patch.object(self.detector, '_score', side_effect=lambda *_: next(scores)):
            observed = self.detector.observe(self.frame())
        self.assertIsNone(observed['direction'])
        self.assertIsNone(observed['judgement'])
        self.assertEqual(observed['reason'], 'judgement_conflict')

    def test_same_hud_combo_signature_is_stable_but_changed_number_is_distinct(self):
        first = self.detector.observe(self.frame(combo='123'))
        same = self.detector.observe(self.frame(combo='123'))
        different = self.detector.observe(self.frame(combo='124'))
        self.assertEqual(first['combo_signature'], same['combo_signature'])
        self.assertNotEqual(first['combo_signature'], different['combo_signature'])

    def test_unsupported_size_and_ambiguous_direction_scores_fail_closed(self):
        observed = self.detector.observe(np.zeros((360, 640, 3), np.uint8))
        self.assertIsNone(observed['direction'])
        for score_values in ([.89, .1, 1., 0.], [.95, .91, 1., 0.], [1., 0., .89, 0.]):
            scores = iter(score_values)
            with patch.object(self.detector, '_score', side_effect=lambda *_: next(scores)):
                observed = self.detector.observe(self.frame())
            self.assertIsNone(observed['direction'])

    def test_missing_degenerate_nonbinary_and_bad_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            GameTimingTemplates({'fast': self.masks['fast']})
        with self.assertRaises(ValueError):
            GameTimingTemplates({name: mask for name, mask in self.masks.items() if name != 'perfect'})
        for invalid in [np.zeros((10, 10), np.uint8), np.full((10, 10), 255, np.uint8),
                        np.full((10, 10), 127, np.uint8), np.ones((2, 40), np.uint8) * 255,
                        np.zeros((100, 100), np.uint8), np.zeros((10, 10, 3), np.uint8)]:
            with self.assertRaises(ValueError):
                GameTimingTemplates({**self.masks, 'fast': invalid})
        for threshold, margin in [(.89, .08), (1.1, .08), (.9, .07), (float('nan'), .08)]:
            with self.assertRaises(ValueError):
                GameTimingTemplates(self.masks, threshold, margin)

    def test_non_uint8_template_is_rejected_before_opencv_matching(self):
        with self.assertRaises(ValueError):
            GameTimingTemplates({**self.masks, 'fast': self.masks['fast'].astype(np.float32)})

    def test_config_load_roundtrip_missing_image_and_bad_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, mask in self.masks.items():
                write_image(root / f'{name}.png', mask)
            config = {'schema_version': 1, 'templates': {name: f'{name}.png' for name in self.masks}}
            path = root / 'config.json'
            path.write_text(json.dumps(config))
            loaded = GameTimingTemplates.load(path)
            self.assertEqual(loaded.observe(self.frame())['direction'], 'fast')
            config['templates']['late'] = 'missing.png'
            path.write_text(json.dumps(config))
            with self.assertRaises(FileNotFoundError):
                GameTimingTemplates.load(path)
            config['schema_version'] = 99
            path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                GameTimingTemplates.load(path)

    def test_config_rejects_colored_image_that_only_blue_channel_is_binary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, mask in self.masks.items():
                image = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                if name == 'fast':
                    image[:, :, 1] = 80
                write_image(root / f'{name}.png', image)
            path = root / 'config.json'
            path.write_text(json.dumps({'schema_version': 1,
                                        'templates': {name: f'{name}.png' for name in self.masks}}))
            with self.assertRaises(ValueError):
                GameTimingTemplates.load(path)


if __name__ == '__main__':
    unittest.main()
