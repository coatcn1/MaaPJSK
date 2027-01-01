from __future__ import annotations

from datetime import datetime
import re
from uuid import uuid4

import cv2
import numpy as np

from .device import navigation_read
from .diagnostics import enabled, make_directory
from .login_popup import dialog_bounds
from .song_identity import normalize_title, write_image
from .title_screen import title_screen_visible


UU = "com.netease.uu"
GAME = "com.sega.pjsekai"
GAME_ACTIVITIES = frozenset(("MessagingUnityPlayerActivity", "UnityPlayerActivity"))
TITLE = normalize_title("世界计划 彩色舞台! feat. 初音未来")
TIMER = re.compile(r"\d{2}:[0-5]\d:[0-5]\d")


def focused_app(output):
    # 只取当前焦点窗口，后台任务和相似包名不能当成当前页面。
    match = re.search(r"\bmCurrentFocus=[^\r\n]*?\b([a-zA-Z0-9_.]+)/([a-zA-Z0-9_.$]+)", output)
    return (match.group(1), match.group(2).split(".")[-1]) if match else ("", "")


def uu_acceleration_running(output):
    # 进程存活不代表正在加速。服务、前台通知与启动状态必须来自同一条 UU VPN 记录。
    for record in re.split(r"(?m)^\s*\*\s+ServiceRecord\{", output)[1:]:
        name = record.split("}", 1)[0]
        if (re.search(r"\scom\.netease\.uu/(?:com\.netease\.uu)?\.vpn\.UUVpnService\d*$", name)
                and re.search(r"\bisForeground=true\b[^\r\n]*\bchannel=accelerate(?=[\s),]|$)", record)
                and re.search(r"\bstartRequested=true\b", record)):
            return True
    return False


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

    def _read(self, read):
        return navigation_read(read, check_stop=self.login.check_stop, pause=self.login.pause, retry_log=self.login.safe_log)

    def focus(self):
        return focused_app(self._read(lambda: self.device.checked_shell("dumpsys window")))

    def _initial_focus(self):
        # 应用切换时 mCurrentFocus 可短暂为空。只有初次定位可以等，输入前的复查不沿用旧截图。
        for attempt in range(3):
            current = self.focus()
            if current[0]:
                return current
            if attempt < 2:
                self.login.pause(.4)
        raise RuntimeError("多次读取仍无法确认当前前台应用，未切换到 UU")

    def acceleration_active(self):
        try:
            output = self._read(lambda: self.device.checked_shell("dumpsys activity services com.netease.uu"))
        except InterruptedError:
            raise
        except (OSError, RuntimeError):
            self.login.safe_log("未读取到 UU 加速服务状态，改用加速器页面核对")
            return False
        return uu_acceleration_running(output)

    def _live_menu(self, frame):
        return (self.login.matches(frame, "live_menu")
                and not any(self.login.matches(frame, key) for key in ("home", "song_select", "prepare"))
                and not self.login.playing(frame) and not dialog_bounds(frame)
                and not title_screen_visible(frame, self.login.navigator))

    def _save_unconfirmed(self, frame):
        if not enabled():
            return
        try:
            folder = self.login.report_root.parent / "uu-game-start-runs" / (
                datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
            make_directory(folder, parents=True)
            write_image(folder / "last-frame.png", frame)
        except Exception as error:
            self.login.safe_log(f"UU 启动现场保存失败（{error}）")

    def _game_in_front(self, original):
        login = self.login
        deadline = login.clock() + 12
        active = self.acceleration_active()
        backs = 0
        waiting = False
        while True:
            frame = self._read(self.device.screenshot)
            current = self.focus()
            if not current[0] and login.clock() < deadline:
                login.pause(.4)
                continue
            if current != original:
                raise RuntimeError("检查 UU 时前台应用已切换，未操作游戏")
            if login.playing(frame):
                raise RuntimeError("仍在演奏，未切换到 UU，请在游戏主页启动")
            if active and backs >= 2 and self._live_menu(frame):
                # 保留当前加速。共用返回主页流程会重新核对菜单、前台及安全重启条件。
                login.safe_log("LIVE 菜单仍未退出，继续复查并恢复至主页")
                return login.run(return_home=True)
            if backs < 2 and self._live_menu(frame):
                # 只从明确的 LIVE 一级菜单返回，不在房间、选曲、准备或未知页按键。
                login.pause(.4)
                fresh = self._read(self.device.screenshot)
                if not self._live_menu(fresh) or self.focus() != original:
                    if login.clock() >= deadline:
                        raise TimeoutError("LIVE 菜单状态不稳定，未执行返回")
                    continue
                login.check_stop()
                if login.clock() >= deadline:
                    raise TimeoutError("复核 LIVE 菜单超时，未执行返回")
                backs += 1
                try:
                    self.device.checked_back()
                except InterruptedError:
                    raise
                except (OSError, RuntimeError):
                    login.safe_log("返回操作的回执异常，重新确认游戏画面")
                else:
                    login.safe_log("已从 LIVE 菜单请求返回，等待确认主页")
                login.pause(1.)
                continue
            popup = login.popup(frame, managed=active) or (not active and login.known_notice(frame))
            if not popup and login.startup and login.known_tips(frame):
                popup = True
            if popup and not active:
                login.safe_log("当前仍在登录流程中，先返回游戏主页再检查 UU 加速")
                login.run(wait_for_home=True)
                frame = self._read(self.device.screenshot)
                if login.playing(frame):
                    raise RuntimeError("仍在演奏，未切换到 UU，请在游戏主页启动")
            # 加载帧后也可能出现 LIVE 菜单，给菜单复核留出时间，不能在第一帧就交给只等主页的登录流程。
            if ((active and popup) or login.matches(frame, "home") or title_screen_visible(frame, login.navigator)
                    or (active and login.clock() >= deadline)):
                if not active and (waiting or backs or popup):
                    active = self.acceleration_active()
                if not active:
                    return None
                # 服务记录没有目标游戏名，不宣称已核实区服，也不为了看计时器打断当前日服。
                login.safe_log("日服已在前台，UU 加速服务运行中，保留连接并确认游戏主页（未复核加速目标）")
                if self.focus() != original:
                    raise RuntimeError("复核 UU 服务时前台应用已切换，未操作游戏")
                return login.run(wait_for_home=True)
            if login.clock() >= deadline:
                if self.focus() == original:
                    self._save_unconfirmed(frame)
                raise TimeoutError("多次复查仍未确认游戏主页或标题，未切换到 UU")
            if not waiting:
                login.safe_log("日服已在前台，等待页面稳定后重新核对")
                waiting = True
            login.pause(.4)

    def observe(self):
        package, activity = self.focus()
        if package != UU:
            return None
        frame = self._read(self.device.screenshot)
        self.login.check_stop()
        action = self.pages.inspect(activity, frame)
        if action and self.focus() == (package, activity):
            return action
        return None

    def launched_game_pid(self):
        # 进程号只用于关联这一次异常退出。缺少它时，仍可照常检查标题和主页。
        try:
            pid = self.login.query("pidof com.sega.pjsekai").strip()
        except InterruptedError:
            raise
        except (OSError, RuntimeError):
            return None
        return pid if re.fullmatch(r"[1-9]\d*", pid) else None

    def confirmed_update_exit(self, pid):
        # Android 更新依赖包时也会把退出标成 USER REQUESTED。只认本次主进程的安装中断，
        # 不把旧记录、WebView 退出、用户关闭游戏或短暂失焦当成重启许可。
        if self.focus() != (UU, "BoostDetailActivity2"):
            return False
        query = self.login.query
        exited = 'pidof com.sega.pjsekai >/dev/null 2>&1; echo $?'
        if query(exited).strip() != "1":
            return False
        history = query("dumpsys activity exit-info com.sega.pjsekai | head -c 16384")
        for record in history.split("ApplicationExitInfo #")[1:]:
            fields = dict(line.strip().split("=", 1) for line in record.splitlines() if "=" in line)
            if fields.get("process") == GAME:
                if (fields.get("pid") != pid or not re.fullmatch(
                        r"stop [\w.]+ due to installPackageLI", fields.get("description", ""))):
                    return False
                break
        else:
            return False
        action = self.observe()
        if not action or action[0] != "open" or not self.acceleration_active():
            return False
        self.login.pause(.35)
        return (self.observe() == action and query(exited).strip() == "1"
                and self.focus() == (UU, "BoostDetailActivity2"))

    def check_start(self):
        self.login.check_stop()
        density = re.findall(r"(?:Physical|Override) density: (\d+)", self._read(lambda: self.device.checked_shell("wm density")))
        if not density or density[-1] != "240":
            raise RuntimeError("启动任务要求 MuMu 使用 240 DPI")
        for package in (UU, GAME):
            self.login.check_stop()
            if not self._read(lambda name=package: self.device.checked_shell(f"pm path {name}")).strip().startswith("package:"):
                raise RuntimeError("请在当前模拟器中安装" + ("UU 加速器" if package == UU else "日服世界计划"))
        original = self._initial_focus()
        package = original[0]
        if package == GAME:
            resumed = self._game_in_front(original)
            if resumed is not None:
                return resumed
        if package != UU:
            self.login.safe_log("打开模拟器中的 UU 加速器，查找日服世界计划")
            if self.focus() != original:
                raise RuntimeError("前台应用已切换，未打开 UU")
            self.login.check_stop()
            self.device.checked_shell("monkey -p com.netease.uu -c android.intent.category.LAUNCHER 1")

    def run(self):
        resumed = self.check_start()
        if resumed is not None:
            return resumed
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
                return login.run(wait_for_home=True, uu_start=self)
            login.pause(.4)
        raise TimeoutError("UU 已打开游戏，但未确认日服游戏进入前台")
