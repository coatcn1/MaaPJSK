from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from project_sekai.cooperative_live import CooperativeLive, RuntimeRecoveryExhausted
from project_sekai.device import DeviceReadError
from project_sekai.maa_device import MaaDevice


class TaskRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.now = 1.
        self.w = w = CooperativeLive.__new__(CooperativeLive)
        w.device = Mock()
        w.navigator = Mock()
        w.log = Mock()
        w.report_root = w.current_directory = self.root
        w.pause = self.advance
        w.stop_requested = lambda: False
        w.room_search_guard = True
        self.clock = patch("time.monotonic", side_effect=lambda: self.now)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def advance(self, seconds):
        self.now += seconds
        if self.now > 135:
            self.fail("无进展超过两分钟仍未返回或报告失败")

    def test_controller_stall_does_not_read_cache_or_queue_a_second_action(self):
        controller = Mock()
        device = MaaDevice(controller)
        job = Mock(done=False)
        controller.post_screencap.return_value = job
        with patch("time.sleep", side_effect=lambda _: self.advance(1)):
            with self.assertRaisesRegex(DeviceReadError, "超时"):
                device.screenshot()
            with self.assertRaisesRegex(RuntimeError, "仍未结束"):
                device.tap(100, 200)
        controller.post_click.assert_not_called()
        job.get.assert_not_called()
        job.wait.assert_not_called()
        job.done = True
        frame = Mock(shape=(720, 1280, 3))
        controller.post_screencap.return_value = Mock(done=True, succeeded=True)
        controller.post_screencap.return_value.get.return_value = frame
        self.assertIs(device.screenshot(), frame)
        self.assertEqual(controller.post_screencap.call_count, 2)

    def test_stalled_joystick_move_does_not_block_release(self):
        controller = Mock()
        device = MaaDevice(controller)
        controller.post_touch_move.return_value = Mock(done=False)
        controller.post_touch_up.return_value = Mock(done=True, succeeded=True)
        with patch("time.sleep", side_effect=lambda _: self.advance(1)):
            with self.assertRaisesRegex(RuntimeError, "超时"):
                device.joystick_move(50, 50)
            device.joystick_up()
        controller.post_touch_up.assert_called_once_with(0)

    def test_ordinary_recovery_also_expires_with_legacy_room_search(self):
        self.w.room_search_guard = False
        report = {}
        self.w.check_runtime_recovery_deadline(report, "原页面")
        self.advance(121)
        with self.assertRaisesRegex(RuntimeRecoveryExhausted, "120"):
            self.w.check_runtime_recovery_deadline(report, "又一次失败")

    def test_repeated_old_bonus_banner_cannot_bypass_the_entry_deadline(self):
        w = self.w
        w.screenshot = Mock(return_value=object())
        w.entry_deadline = self.now + 60
        def banner(*args):
            self.advance(5)
            return True
        w.handle_previous_bonus_notice = banner
        with self.assertRaisesRegex(TimeoutError, "60"):
            w.open_rooms()
        w.device.tap.assert_not_called()

    def test_unwritable_run_directory_is_retried_then_reported_without_entering_game(self):
        with patch("project_sekai.cooperative_live.make_directory", side_effect=OSError("磁盘满")) as create:
            with self.assertRaisesRegex(RuntimeRecoveryExhausted, "磁盘满"):
                self.w.make_report_directory(self.root)
        self.assertGreater(create.call_count, 1)
        self.assertTrue(self.w.log.called)
        self.w.device.preflight.assert_not_called()

    def test_missing_current_release_has_a_finite_exit_and_never_navigates(self):
        player = Mock(report={"release_confirmed": False})
        player.close.side_effect = RuntimeError("缺少当前 reset")
        report = {"error": "原始输入错误", "engine": "native"}
        with self.assertRaisesRegex(RuntimeRecoveryExhausted, "释放"):
            self.w.close_pending_player(player, report, self.root)
        self.assertGreater(player.close.call_count, 1)
        self.assertIs(self.w.pending_native_player, player)
        self.assertEqual(report["error"], "原始输入错误")
        self.w.device.home.assert_not_called()
        self.w.device.back.assert_not_called()

    def test_death_home_failure_does_not_loop_forever_or_start_next_song(self):
        self.w.background_game = Mock(side_effect=OSError("前台查询失败"))
        report = {"death_confirmed": True, "playback": {"release_confirmed": True}}
        with self.assertRaisesRegex(RuntimeRecoveryExhausted, "模拟器主页"):
            self.w.finish_death(report, self.root)
        self.assertGreater(self.w.background_game.call_count, 1)
        self.w.device.checked_shell.assert_not_called()

    def test_failed_persistence_during_death_does_not_lose_original_error(self):
        report = {"death_confirmed": True, "error": "生命归零", "completed": False}
        self.w.save_evidence = Mock(side_effect=OSError("磁盘满"))
        with self.assertRaisesRegex(RuntimeRecoveryExhausted, "写入"):
            self.w.persist_runtime_report(report, self.root)
        self.assertEqual(report["error"], "生命归零")
        self.assertFalse(report.get("persistence_confirmed"))

    def test_missing_first_room_progress_cannot_disable_the_room_timer(self):
        self.w.screenshot = Mock(return_value=object())
        self.w.guard_room = Mock()
        self.w.room_stage = Mock(return_value=None)
        self.w.recovery_hud_absent = Mock(return_value=True)
        def advance(seconds):
            self.now += 5
            if self.now > 200:
                self.fail("房内等待没有截止时间")
        self.w.pause = advance
        with self.assertRaisesRegex(TimeoutError, "180"):
            self.w.wait_room_stage({"ready"})
        self.w.device.back.assert_not_called()
