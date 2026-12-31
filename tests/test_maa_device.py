import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from project_sekai.maa_device import MaaDevice
from project_sekai.device import DeviceReadError


class MaaDeviceScreenshotTests(unittest.TestCase):
    def device(self, value, *, succeeded=True, frame=None):
        job = Mock(succeeded=succeeded)
        job.wait.return_value = job
        job.get.return_value = np.full((720, 1280, 3), 50, np.uint8) if frame is None else frame
        controller = Mock()
        controller.post_screencap.return_value = job
        with patch.dict(os.environ, {}, clear=True):
            if value is not None:
                os.environ['MAAPJSK_SCREENSHOT_SUCCESS_GUARD'] = value
            device = MaaDevice(controller)
        return device, job

    def test_failed_job_never_reads_cached_frame_when_candidate_enabled(self):
        device, job = self.device('1', succeeded=False)
        with self.assertRaisesRegex(RuntimeError, '截图作业失败'):
            device.screenshot()
        job.get.assert_not_called()

    def test_guard_defaults_on_and_only_explicit_zero_disables(self):
        for value in (None, '', '0', '1', 'true', 'other'):
            with self.subTest(value=value):
                device, job = self.device(value, succeeded=False)
                if value != '0':
                    with self.assertRaises(RuntimeError):
                        device.screenshot()
                    job.get.assert_not_called()
                else:
                    self.assertIs(device.screenshot(), job.get.return_value)

    def test_guard_freezes_when_device_is_created(self):
        for initial, changed in ((None, '0'), ('', '0'), ('1', '0'), ('true', '0'), ('other', '0'), ('0', '1')):
            with self.subTest(initial=initial):
                device, job = self.device(initial, succeeded=False)
                with patch.dict(os.environ, {'MAAPJSK_SCREENSHOT_SUCCESS_GUARD': changed}):
                    if initial != '0':
                        with self.assertRaises(RuntimeError):
                            device.screenshot()
                        job.get.assert_not_called()
                    else:
                        self.assertIs(device.screenshot(), job.get.return_value)

    def test_success_keeps_original_shape_gate(self):
        for value in ('0', '1'):
            with self.subTest(value=value):
                device, job = self.device(value)
                self.assertIs(device.screenshot(), job.get.return_value)
                job.get.return_value = np.zeros((360, 640, 3), np.uint8)
                with self.assertRaisesRegex(RuntimeError, '1280×720'):
                    device.screenshot()

    @patch("project_sekai.maa_device._bind_shell_api")
    def test_ad_hierarchy_uses_private_temporary_file_and_checked_result(self, _bind):
        device, job = self.device("0")
        device.controller.post_shell.return_value = job
        job.get.return_value = "<hierarchy/>"
        self.assertEqual(device.ad_hierarchy(), "<hierarchy/>")
        job.get.reset_mock()
        job.succeeded = False
        with self.assertRaises(DeviceReadError):
            device.ad_hierarchy()
        job.get.assert_not_called()
        commands = device.controller.post_shell.call_args_list
        self.assertEqual(len(commands), 2)
        self.assertNotEqual(commands[0], commands[1])
        for call in commands:
            command, timeout = call.args
            self.assertEqual(timeout, 5000)
            self.assertRegex(command, r"umask 077; d=/data/local/tmp/maapjsk_ad_[a-f0-9]{32};")
            self.assertIn('timeout 4 uiautomator dump "$d/view.xml"', command)
            self.assertIn('rm -f "$d/view.xml"; rmdir "$d"', command)
            self.assertIn("head -c 262145", command)
        device.controller.post_screencap.assert_not_called()

    @patch("project_sekai.maa_device._bind_shell_api")
    def test_ad_hierarchy_wait_keeps_room_for_controller_and_cleanup(self, _bind):
        device, job = self.device("1")
        device.controller.post_shell.return_value = job
        job.get.return_value = "MAAPJSK_UI_PENDING"
        for read, flags in ((device.ad_hierarchy, ""), (device.ad_compact_hierarchy, " --compressed")):
            with self.subTest(flags=flags):
                self.assertIsNone(read())
                command, timeout = device.controller.post_shell.call_args.args
                self.assertEqual(timeout, 5000)
                self.assertIn(f'timeout 4 uiautomator dump{flags} "$d/view.xml"', command)
                self.assertIn('rm -f "$d/view.xml"; rmdir "$d"', command)
                device.controller.post_screencap.assert_not_called()

    def test_ad_system_reads_are_bounded_and_do_not_control_the_game(self):
        device, _ = self.device("1")
        device.checked_shell = Mock(side_effect=["stack", "views", "present\n", "absent\r\n", "", "permission denied"])
        self.assertEqual(device.ad_activity_stack(), "stack")
        self.assertEqual(device.ad_activity_views(), "views")
        for expected in (True, False, None, None):
            self.assertIs(device.ad_webview_debug_available(), expected)
        commands = [call.args[0] for call in device.checked_shell.call_args_list]
        self.assertIn("dumpsys activity activities", commands[0])
        self.assertIn("topResumedActivity", commands[0])
        self.assertIn("head -c 262145", commands[0])
        self.assertIn("dumpsys activity top", commands[1])
        self.assertIn("View Hierarchy:", commands[1])
        self.assertIn("head -c 524289", commands[1])
        self.assertIn("pidof com.sega.pjsekai", commands[2])
        self.assertIn("webview_devtools_remote_", commands[2])
        self.assertNotRegex(" ".join(commands), r"force-stop|am start|input |adb |forward |setprop|screencap")
        device.controller.post_screencap.assert_not_called()

    def test_ad_hierarchy_busy_sentinel_is_distinct_from_a_failed_shell_job(self):
        device, _ = self.device("1")
        device.checked_shell = Mock(return_value="MAAPJSK_UI_PENDING\r\n")
        self.assertIsNone(device.ad_hierarchy())
        command = device.checked_shell.call_args.args[0]
        self.assertIn("else echo MAAPJSK_UI_PENDING; fi", command)
        device.checked_shell.return_value = '<hierarchy text="MAAPJSK_UI_PENDING"/>'
        self.assertEqual(device.ad_hierarchy(), device.checked_shell.return_value)
        device.controller.post_screencap.assert_not_called()


if __name__ == '__main__':
    unittest.main()
