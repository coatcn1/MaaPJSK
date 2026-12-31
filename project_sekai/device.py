from __future__ import annotations

import re
import subprocess
import time

import cv2
import numpy as np


class DeviceReadError(RuntimeError):
    """设备只读作业未成功，不能信任该次返回的数据。"""


def controller_job(device, method, *args):
    # 控制器的 wait 没有超时参数。只轮询本次作业，超时不能拿旧截图或把输入排在迟到动作后面。
    pending = vars(device).get("_unsettled_job")
    release = method == "post_touch_up"
    if pending is not None and not release:
        previous, job = pending
        if not job.done:
            raise DeviceReadError(f"MFA 控制器 {previous} 仍未结束，未提交 {method}")
        if method != "post_screencap" and previous != "post_screencap":
            raise DeviceReadError(f"MFA 控制器 {previous} 回执迟到，须先取新帧")
    job = getattr(device.controller, method)(*args)
    deadline = time.monotonic() + 10.
    while not job.done:
        if time.monotonic() >= deadline:
            device._unsettled_job = (method, job)
            error = DeviceReadError if method in {"post_screencap", "post_shell"} else RuntimeError
            raise error(f"MFA 控制器 {method} 等待回执超时（10 秒）")
        time.sleep(.002)
    device._unsettled_job = None
    return job


def navigation_request(send, log):
    # 仅供已有原页和目标页复核的导航调用。回执丢失时动作可能已生效，此处绝不直接重发。
    try:
        send()
    except InterruptedError:
        raise
    except (OSError, RuntimeError) as error:
        log(f"导航输入回执异常，将重新确认当前页面，{error}")


def navigation_read(read, *, check_stop, retry_log, pause=time.sleep, expired=None):
    # 仅供演出外的只读查询。重试必须重新提交作业，绝不重放点击、用药或开演。
    for attempt in range(3):
        check_stop()
        try:
            value = read()
        except InterruptedError:
            raise
        except (DeviceReadError, OSError):
            check_stop()
            if attempt == 2 or (expired and expired()):
                raise
            retry_log(f"设备读取暂时失败，重新获取当前状态（{attempt + 1}/2）")
            pause(.25)
            if expired and expired():
                raise
        else:
            check_stop()
            return value


class AdbDevice:
    def __init__(self, adb: str, serial: str) -> None:
        self.adb = adb
        self.serial = serial

    def run(self, *args: str, timeout: float = 15) -> bytes:
        command = [self.adb, "-s", self.serial, *args]
        result = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
        if result.returncode:
            raise RuntimeError(f"ADB 命令失败：{' '.join(args)}：{result.stderr.decode(errors='replace').strip()}")
        return result.stdout

    def screenshot(self) -> np.ndarray:
        data = self.run("exec-out", "screencap", "-p", timeout=20)
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("ADB 截图解码失败")
        return frame

    def tap(self, x: int, y: int) -> None:
        self.run("shell", "input", "tap", str(x), str(y))

    def back(self) -> None:
        self.run("shell", "input", "keyevent", "4")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 450) -> None:
        self.run("shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(duration_ms))

    def preflight(self) -> None:
        state = self.run("get-state").decode(errors="replace").strip()
        if state != "device":
            raise RuntimeError(f"设备状态为 {state!r}")
        density = self.run("shell", "wm", "density").decode(errors="replace")
        if not re.search(r"(?:Physical|Override) density: 240\b", density):
            raise RuntimeError(f"当前 DPI 不是 240：{density.strip()}")
        frame = self.screenshot()
        if frame.shape[:2] != (720, 1280):
            raise RuntimeError(f"截图分辨率不是 1280×720：{frame.shape[1]}×{frame.shape[0]}")
        focus = self.run("shell", "dumpsys", "window").decode(errors="replace")
        if "mCurrentFocus" not in focus or "com.sega.pjsekai" not in focus.split("mCurrentFocus=", 1)[-1].splitlines()[0]:
            raise RuntimeError("当前前台不是日服 Project SEKAI")
