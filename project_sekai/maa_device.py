from __future__ import annotations

import re
import ctypes
import os
from typing import Any

import numpy as np
from maa.define import MaaBool, MaaControllerHandle, MaaCtrlId, MaaStringBufferHandle
from maa.library import Library

from .device import DeviceReadError


def _bind_shell_api() -> None:
    # MaaFramework Python Binding 5.10.2 未声明这两个函数的参数类型，64 位句柄会被截断。
    framework = Library.framework()
    framework.MaaControllerPostShell.restype = MaaCtrlId
    framework.MaaControllerPostShell.argtypes = [MaaControllerHandle, ctypes.c_char_p, ctypes.c_int32]
    framework.MaaControllerGetShellOutput.restype = MaaBool
    framework.MaaControllerGetShellOutput.argtypes = [MaaControllerHandle, MaaStringBufferHandle]


class MaaDevice:
    """通过 MFA 已连接的 MaaFramework Controller 控制当前设备。"""

    def __init__(self, controller: Any) -> None:
        self.controller = controller
        # 默认检查作业成功且冻结到设备对象，仅明确 0 回退；失败作业不能借用上一张缓存。
        self.screenshot_success_guard = os.environ.get("MAAPJSK_SCREENSHOT_SUCCESS_GUARD") != "0"

    def screenshot(self) -> np.ndarray:
        job = self.controller.post_screencap().wait()
        if self.screenshot_success_guard and not job.succeeded:
            raise DeviceReadError("MFA 截图作业失败，拒绝读取上一张缓存画面")
        frame = job.get()
        if frame is None or frame.shape[:2] != (720, 1280):
            shape = getattr(frame, "shape", None)
            raise RuntimeError(f"MFA 截图不是 1280×720：{shape}")
        return frame

    def tap(self, x: int, y: int) -> None:
        if not self.controller.post_click(x, y).wait().succeeded:
            raise RuntimeError(f"MFA 控制器点击失败：({x}, {y})")

    def back(self) -> None:
        self.controller.post_click_key(4).wait()

    def checked_back(self) -> None:
        if not self.controller.post_click_key(4).wait().succeeded:
            raise RuntimeError("MFA 控制器 BACK 输入失败")

    def home(self) -> None:
        # HOME 将游戏留在后台；回执失败时不能声称已返回模拟器主页。
        if not self.controller.post_click_key(3).wait().succeeded:
            raise RuntimeError("MFA 控制器 HOME 输入失败")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 450) -> None:
        self.controller.post_swipe(x1, y1, x2, y2, duration_ms).wait()

    def checked_swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> None:
        if not self.controller.post_swipe(x1, y1, x2, y2, duration_ms).wait().succeeded:
            raise RuntimeError("MFA 控制器移动失败")

    def joystick_down(self) -> None:
        if not self.controller.post_touch_down(260, 500, 0, 1).wait().succeeded:
            raise RuntimeError("家园摇杆按下失败")

    def joystick_move(self, dx: int, dy: int) -> None:
        if dx*dx + dy*dy > 150**2:
            raise ValueError("超出家园摇杆区域")
        if not self.controller.post_touch_move(260+dx, 500+dy, 0, 1).wait().succeeded:
            raise RuntimeError("家园摇杆移动失败")

    def joystick_up(self) -> None:
        if not self.controller.post_touch_up(0).wait().succeeded:
            raise RuntimeError("家园摇杆释放未确认，停止后续输入")

    def shell(self, command: str) -> str:
        _bind_shell_api()
        return str(self.controller.post_shell(command, 5000).wait().get())

    def checked_shell(self, command: str) -> str:
        _bind_shell_api()
        job = self.controller.post_shell(command, 5000).wait()
        # 检查前台和重启游戏均须确认本次作业成功，不读取失败作业残留的旧输出。
        if not job.succeeded:
            raise DeviceReadError('MFA 控制器 shell 作业失败，未使用缓存结果')
        return str(job.get())

    def preflight(self) -> None:
        self.screenshot()
        density = self.shell("wm density")
        if not re.search(r"(?:Physical|Override) density: 240\b", density):
            raise RuntimeError(f"当前 DPI 不是 240：{density.strip()}")
        focus = self.shell("dumpsys window")
        marker = "mCurrentFocus="
        if marker not in focus or "com.sega.pjsekai" not in focus.split(marker, 1)[1].splitlines()[0]:
            raise RuntimeError("MFA 所连设备当前前台不是日服 Project SEKAI")
