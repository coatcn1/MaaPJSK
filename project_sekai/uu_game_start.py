from __future__ import annotations

import re

import cv2
import numpy as np

from .song_identity import normalize_title
from .title_screen import title_screen_visible


UU = "com.netease.uu"
GAME = "com.sega.pjsekai"
TITLE = normalize_title("世界计划 彩色舞台! feat. 初音未来")
TIMER = re.compile(r"\d{2}:[0-5]\d:[0-5]\d")


def focused_app(output):
    # 只取当前焦点窗口，后台任务和相似包名不能当成当前页面。
    match = re.search(r"\bmCurrentFocus=[^\r\n]*?\b([a-zA-Z0-9_.]+)/([a-zA-Z0-9_.$]+)", output)
    return (match.group(1), match.group(2).split(".")[-1]) if match else ("", "")


class UuPages:
    def __init__(self, ocr):
        self.ocr = ocr

    def text(self, frame, box):
        reading = self.ocr.read(frame, box)
        return normalize_title(reading.text) if reading.confidence >= .88 else ""

    def local_games(self, frame):
        if self.text(frame, (32, 65, 161, 105)) != "本地游戏":
            return None
        # 游戏行会随安装顺序、滚动位置改变。只把同一张完整白卡内的名称、区服和按钮配成一组。
        mask = cv2.inRange(frame, (248, 248, 248), (255, 255, 255))
        cards = []
        targets = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if not (208 <= x <= 220 and 840 <= w <= 864 and 128 <= h <= 136
                    and 108 <= y and y + h <= 636 and cv2.contourArea(contour) > .95 * w * h):
                continue
            name = self.text(frame, (x + 125, y + 27, x + 480, y + 67))
            button = self.ocr.read(frame, (x + w - 130, y + 46, x + w - 25, y + 84))
            btn = button.text.strip() if button.confidence >= .88 else ""
            cards.append((name, y))
            if name != TITLE or self.text(frame, (x + 131, y + 74, x + 177, y + 98)) != "日服":
                if TIMER.fullmatch(btn) or btn in {"加速中", "停止加速", "打开游戏"}:
                    raise RuntimeError("UU 正在加速其他游戏，已保留原加速状态")
                continue
            if btn == "加速":
                targets.append(("boost", x + w - 78, y + 65))
            elif TIMER.fullmatch(btn) and self.text(frame, (x + 182, y + 72, x + 280, y + 100)) == "正在加速":
                targets.append(("resume", x + w - 78, y + 65))
            else:
                return None
        if len(targets) > 1:
            raise RuntimeError("UU 本地游戏中有多个同名日服条目，无法确定目标")
        if targets:
            return targets[0]
        if cards:
            return "scroll", tuple(sorted(cards)), None
        return None

    def detail(self, frame):
        # 进入详情不等于加速完成。须核对运行计时、目标游戏和左右两个按钮，始终避开停止加速。
        if (self.text(frame, (145, 157, 515, 194)) != TITLE
                or self.text(frame, (276, 640, 382, 677)) != "停止加速"
                or self.text(frame, (896, 640, 1006, 677)) != "打开游戏"):
            return None
        # 网络标识从 Wi-Fi/4G 缩为 Wi-Fi 时，整段计时会左移约 29 像素。
        # 只接受完整时分秒，截掉小时的分秒读数不能证明加速就绪。
        for box in ((234, 196, 309, 220), (210, 195, 308, 225)):
            timer = self.ocr.read(frame, box)
            if timer.confidence >= .85 and TIMER.fullmatch(timer.text.strip()):
                break
        else:
            return None
        b, g, r = frame[637:678, 720:860].transpose(2, 0, 1)
        if np.mean((b > 140) & (g > 145) & (r < 95)) < .9:
            return None
        return "open", 951, 659

    def inspect(self, activity, frame):
        if frame.shape[:2] != (720, 1280):
            return None
        if activity == "MainActivity":
            return self.local_games(frame)
        if activity == "BoostDetailActivity2":
            return self.detail(frame)
        return None


class UuGameStart:
    def __init__(self, login):
        self.login = login
        self.device = login.device
        self.pages = UuPages(login.ocr)

    def focus(self):
        self.login.check_stop()
        return focused_app(self.device.checked_shell("dumpsys window"))

    def observe(self):
        package, activity = self.focus()
        if package != UU:
            return None
        frame = self.device.screenshot()
        self.login.check_stop()
        action = self.pages.inspect(activity, frame)
        if action and self.focus() == (package, activity):
            return action
        return None

    def check_start(self):
        self.login.check_stop()
        density = re.findall(r"(?:Physical|Override) density: (\d+)", self.device.checked_shell("wm density"))
        if not density or density[-1] != "240":
            raise RuntimeError("启动任务要求 MuMu 使用 240 DPI")
        for package in (UU, GAME):
            self.login.check_stop()
            if not self.device.checked_shell(f"pm path {package}").strip().startswith("package:"):
                raise RuntimeError("请在当前模拟器中安装" + ("UU 加速器" if package == UU else "日服世界计划"))
        original = self.focus()
        package = original[0]
        if not package:
            raise RuntimeError("无法确认当前前台应用，未切换到 UU")
        if package == GAME:
            # 防止在演奏、选曲、房间或结算中途切走。已在主页或标题时可以重新检查加速。
            frame = self.device.screenshot()
            if (self.login.matches(frame, "playing") or self.login.matches(frame, "life_hud")
                    or not (self.login.matches(frame, "home") or title_screen_visible(frame, self.login.navigator))):
                raise RuntimeError("游戏已在前台，请先回到游戏主页再启动 UU 加速")
        if package != UU:
            self.login.safe_log("打开模拟器中的 UU 加速器，查找日服世界计划")
            if self.focus() != original:
                raise RuntimeError("前台应用已切换，未打开 UU")
            self.login.check_stop()
            self.device.checked_shell("monkey -p com.netease.uu -c android.intent.category.LAUNCHER 1")

    def run(self):
        self.check_start()
        login = self.login
        deadline = login.clock() + 45
        last_list = None
        swipes = 0
        requested = False
        while login.clock() < deadline:
            action = self.observe()
            if not action:
                login.pause(.5)
                continue
            kind, x, y = action
            if requested and kind != "open":
                login.pause(.5)
                continue
            login.pause(.35)
            if self.observe() != action:
                continue
            login.check_stop()
            if login.clock() >= deadline:
                raise TimeoutError("UU 页面复核超过启动期限")
            if kind == "scroll":
                if swipes >= 4 or x == last_list:
                    raise RuntimeError("UU 的本地游戏列表中未找到日服世界计划")
                last_list = x
                swipes += 1
                self.device.swipe(798, 529, 798, 238, 530)
                login.pause(.8)
                continue
            self.device.tap(x, y)
            if kind == "open":
                login.safe_log("已确认日服世界计划加速，正在从 UU 打开游戏")
                break
            requested = True
            login.safe_log("日服世界计划正在加速，查看加速详情" if kind == "resume"
                           else "已请求加速日服世界计划，等待 UU 显示运行计时")
            login.pause(.6)
        else:
            raise TimeoutError("未确认日服世界计划已加速，请检查 UU 的本地游戏、登录、授权或提示弹窗")
        # UU 已请求启动，待日服真正进入前台后再交给共用登录，不重复点击或从其他应用绕过加速。
        deadline = login.clock() + 20
        while login.clock() < deadline:
            if self.focus()[0] == GAME:
                login.check_stop()
                return login.run(wait_for_home=True)
            login.pause(.4)
        raise TimeoutError("UU 已打开游戏，但未确认日服游戏进入前台")
