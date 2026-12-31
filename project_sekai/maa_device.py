from __future__ import annotations

import re
import ctypes
import os
from typing import Any
from uuid import uuid4

import numpy as np
from maa.define import MaaBool, MaaControllerHandle, MaaCtrlId, MaaStringBufferHandle
from maa.library import Library

from .device import DeviceReadError, controller_job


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
        # 动画中的 WebView 常到第三秒才变为空闲。增强模式多等一秒，给控制器的五秒上限留出清理余量。
        # 默认检查作业成功且冻结到设备对象，仅明确 0 回退；失败作业不能借用上一张缓存。
        self.screenshot_success_guard = os.environ.get("MAAPJSK_SCREENSHOT_SUCCESS_GUARD") != "0"

    def screenshot(self) -> np.ndarray:
        job = controller_job(self, "post_screencap")
        if self.screenshot_success_guard and not job.succeeded:
            raise DeviceReadError("MFA 截图作业失败，拒绝读取上一张缓存画面")
        frame = job.get()
        if frame is None or frame.shape[:2] != (720, 1280):
            shape = getattr(frame, "shape", None)
            raise RuntimeError(f"MFA 截图不是 1280×720：{shape}")
        return frame

    def tap(self, x: int, y: int) -> None:
        if not controller_job(self, "post_click", x, y).succeeded:
            raise RuntimeError(f"MFA 控制器点击失败：({x}, {y})")

    def back(self) -> None:
        controller_job(self, "post_click_key", 4)

    def checked_back(self) -> None:
        if not controller_job(self, "post_click_key", 4).succeeded:
            raise RuntimeError("MFA 控制器 BACK 输入失败")

    def home(self) -> None:
        # HOME 将游戏留在后台；回执失败时不能声称已返回模拟器主页。
        if not controller_job(self, "post_click_key", 3).succeeded:
            raise RuntimeError("MFA 控制器 HOME 输入失败")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 450) -> None:
        controller_job(self, "post_swipe", x1, y1, x2, y2, duration_ms)

    def checked_swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> None:
        if not controller_job(self, "post_swipe", x1, y1, x2, y2, duration_ms).succeeded:
            raise RuntimeError("MFA 控制器移动失败")

    def joystick_down(self) -> None:
        if not controller_job(self, "post_touch_down", 260, 500, 0, 1).succeeded:
            raise RuntimeError("家园摇杆按下失败")

    def joystick_move(self, dx: int, dy: int) -> None:
        if dx*dx + dy*dy > 150**2:
            raise ValueError("超出家园摇杆区域")
        if not controller_job(self, "post_touch_move", 260+dx, 500+dy, 0, 1).succeeded:
            raise RuntimeError("家园摇杆移动失败")

    def joystick_up(self) -> None:
        if not controller_job(self, "post_touch_up", 0).succeeded:
            raise RuntimeError("家园摇杆释放未确认，停止后续输入")

    def shell(self, command: str) -> str:
        _bind_shell_api()
        return str(controller_job(self, "post_shell", command, 5000).get())

    def checked_shell(self, command: str) -> str:
        _bind_shell_api()
        job = controller_job(self, "post_shell", command, 5000)
        # 检查前台和重启游戏均须确认本次作业成功，不读取失败作业残留的旧输出。
        if not job.succeeded:
            raise DeviceReadError('MFA 控制器 shell 作业失败，未使用缓存结果')
        return str(job.get())

    def ad_activity_stack(self) -> str:
        # 只带回日服的前台及历史记录。实例标识仅在内存中比较，不写入广告报告。
        return self.checked_shell(
            "dumpsys activity activities | grep -F 'com.sega.pjsekai/' | "
            "grep -E 'topResumedActivity|mResumedActivity|Hist[[:space:]]+#[0-9]+:' | head -c 262145")

    def ad_activity_views(self) -> str:
        # 仅在前后均确认日服广告窗口时使用。避免把 Intent、网页正文或其他应用信息写入诊断。
        return self.checked_shell(
            "dumpsys activity top | sed -n -e '/^ *ACTIVITY /p' -e '/^ *View Hierarchy:/,/^ *$/p' | head -c 524289")

    def ad_webview_debug_available(self) -> bool | None:
        # 仅查询当前日服进程对应的标准 WebView 调试入口是否存在。不连接、转发或启用调试。
        response = self.checked_shell(
            'set -- $(pidof com.sega.pjsekai); '
            'if [ "$#" -eq 1 ] && [ -r /proc/net/unix ]; then '
            'grep -Eq "[ @]webview_devtools_remote_${1}$" /proc/net/unix; '
            'case $? in 0) echo present;; 1) echo absent;; esac; fi')
        return {"present": True, "absent": False}.get(response.strip())

    def ad_compact_hierarchy(self) -> str | None:
        return self.ad_hierarchy(compressed=True)

    def ad_hierarchy(self, *, compressed=False) -> str | None:
        # 非交互式控制器没有 /dev/tty。每次在新建的私有目录中读一次前台树，退出时仅清理本次文件。
        # 动画期间界面树可能一直没有稳定。用明确的空结果区分设备端等待与控制器失败，绝不读半份文件。
        directory = "/data/local/tmp/maapjsk_ad_" + uuid4().hex
        option = " --compressed" if compressed else ""
        command = (
            'command -v uiautomator >/dev/null && command -v timeout >/dev/null || exit 1; '
            f'umask 077; d={directory}; mkdir "$d" || exit 1; '
            'trap \'rm -f "$d/view.xml"; rmdir "$d"\' EXIT; '
            f'if timeout 4 uiautomator dump{option} "$d/view.xml" >/dev/null 2>&1 && test -s "$d/view.xml"; '
            'then head -c 262145 "$d/view.xml"; else echo MAAPJSK_UI_PENDING; fi'
        )
        result = self.checked_shell(command)
        return None if result.strip() == "MAAPJSK_UI_PENDING" else result

    def preflight(self) -> None:
        self.screenshot()
        density = self.shell("wm density")
        if not re.search(r"(?:Physical|Override) density: 240\b", density):
            raise RuntimeError(f"当前 DPI 不是 240：{density.strip()}")
        focus = self.shell("dumpsys window")
        marker = "mCurrentFocus="
        if marker not in focus or "com.sega.pjsekai" not in focus.split(marker, 1)[1].splitlines()[0]:
            raise RuntimeError("MFA 所连设备当前前台不是日服 Project SEKAI")
