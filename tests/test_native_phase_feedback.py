import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from project_sekai import native_engine
from project_sekai.chart_player import Touch
from project_sekai.native_player import NativePlayer
from test_native_playback import Clock, ScriptDevice
from test_tap_feedback import chart_at


class DelayedScriptDevice(ScriptDevice):
    def __init__(self, clock):
        super().__init__(clock)
        self.delayed = False

    def publish(self, text):
        for command in text.splitlines():
            super().publish(command)
            if not self.delayed and self.clock() >= 1000.7 and command.startswith('w '):
                end, line, _ = self.pending.pop()
                event = json.loads(line[5:])
                event['et'] += 25
                event['c'] += 25
                self.tail += .025
                self.pending.append((end + .025, 'jlog ' + json.dumps(event), command))
                self.delayed = True


@unittest.skipUnless(native_engine.available(), '先构建 Native 才能验证未来窗口反馈')
class NativePhaseFeedbackTests(unittest.TestCase):
    events = (Touch(.1, 2, 0, 'down', 500), Touch(.6, 1, 0, 'move', 520),
              Touch(.8, 1, 0, 'move', 540), Touch(1.2, 0, 0, 'up'))

    def setUp(self):
        root = Path('.local/chart-settings/native-phase-feedback')
        root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def test_real_wait_delay_remains_visible_with_game_feedback(self):
        clock = Clock()
        device = DelayedScriptDevice(clock)
        events = tuple([Touch(.1, 2, 0, 'down', 500)] +
                       [Touch(n / 10, 1, 0, 'move', 500 + n) for n in range(2, 40)] +
                       [Touch(4, 0, 0, 'up')])
        player = NativePlayer(None, events, self.directory, lambda: False,
                              device=device, clock=clock, sleeper=clock.sleep,
                              tap_feedback_initial_step_ms=35, tap_feedback_chart=chart_at(.1))
        player.prepare()
        report = player.play(1000, -51)
        player.close()
        self.assertTrue(device.delayed)
        self.assertEqual(report['executed_actions'], len(events))
        self.assertEqual(report['queue_underflows'], 0)
        self.assertEqual(report['game_phase_correction_ms'], 0)
        self.assertGreater(report['execution_drift_ms_max_abs'], 20)
        self.assertGreater(report['planned_execution_drift_ms_max_abs'], 20)
        self.assertTrue(report['release_confirmed'])

    def test_stop_with_feedback_preserves_partial_evidence_and_release(self):
        clock = Clock()
        device = ScriptDevice(clock)
        events = (Touch(.1, 2, 0, 'down', 500), Touch(3, 0, 0, 'up'))
        player = NativePlayer(None, events, self.directory, lambda: clock() > 1000.8,
                              device=device, clock=clock, sleeper=clock.sleep,
                              tap_feedback_initial_step_ms=35, tap_feedback_chart=chart_at(.1))
        player.prepare()
        with self.assertRaises(InterruptedError):
            player.play(1000, 0)
        published = list(device.commands)
        player.close()
        self.assertEqual(device.commands, published)
        self.assertTrue(player.report['release_confirmed'])
        self.assertFalse(device.active)
        self.assertEqual(player.report['game_phase_correction_ms'], 0)
        rows = Path(player.report['native_touch_receipts']['path']).read_text().splitlines()
        self.assertEqual(len(rows), player.report['executed_actions'])
        self.assertLess(len(rows), len(events))

    def test_receipt_file_is_only_written_after_confirmed_release_and_write_failure_is_diagnostic(self):
        clock = Clock()
        device = ScriptDevice(clock)
        player = NativePlayer(None, self.events, self.directory, lambda: False,
                              device=device, clock=clock, sleeper=clock.sleep, tap_feedback_initial_step_ms=35, tap_feedback_chart=chart_at(.1))
        player.prepare()
        report = player.play(1000, 0)
        path = Path(report['native_touch_receipts']['path'])
        self.assertFalse(path.exists())
        with patch.object(Path, 'open', side_effect=OSError('offline write failure')):
            player.close()
        self.assertTrue(report['release_confirmed'])
        self.assertEqual(report['executed_actions'], len(self.events))
        self.assertEqual(report['native_touch_receipts']['status'], 'failed')

    def test_receipt_capacity_marks_dropped_actions_and_unconfirmed_release_does_not_write(self):
        clock = Clock()
        device = ScriptDevice(clock)
        player = NativePlayer(None, self.events, self.directory, lambda: False,
                              device=device, clock=clock, sleeper=clock.sleep, tap_feedback_initial_step_ms=35, tap_feedback_chart=chart_at(.1))
        player.action_receipt_capacity = 1
        player.report['native_touch_receipts']['capacity'] = 1
        player.prepare()
        report = player.play(1000, 0)
        self.assertTrue(report['native_touch_receipts']['truncated'])
        self.assertEqual(report['native_touch_receipts']['dropped_actions'], len(self.events) - 1)
        device.release_ok = False
        with self.assertRaises(RuntimeError):
            player.close()
        self.assertEqual(report['native_touch_receipts']['status'], 'release-unconfirmed')
        self.assertFalse(Path(report['native_touch_receipts']['path']).exists())
