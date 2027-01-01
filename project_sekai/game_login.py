from datetime import datetime
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from .device import navigation_read
from .diagnostics import write_json as _write_json, make_directory, enabled
from .login_popup import (LoginPopup, date_update_notice, date_update_ok, dialog_bounds,
                          login_download_popup, login_tips, menu_back_visible, new_data_notice,
                          notice_popup, received_items_popup, reward_band, reward_popup,
                          same_content, standard_dialog)
from .maa_device import MaaDevice
from .navigator import Navigator
from .ocr import LineOcr
from .song_identity import write_image
from .title_screen import title_screen_visible
from .uu_game_start import GAME, GAME_ACTIVITIES, focused_app


DATA_DOWNLOAD_TIMEOUT = 900.


class GameLogin:
    def __init__(self, device, navigator, report_root, *, stop_requested=None, log_message=None,
                 clock=None, sleeper=None, ocr_root=None, ocr=None, launch_game=None, startup=False):
        self.device, self.navigator = device, navigator
        self.report_root = Path(report_root)
        self.stop_requested = stop_requested or (lambda: False)
        self.log = log_message or (lambda message: print(message, flush=True))
        self.clock, self.sleeper = clock or time.monotonic, sleeper or time.sleep
        self.ocr_root, self.ocr = ocr_root, ocr
        self.launch_game = launch_game
        # 只给任务启动入口启用。结算重登、协力死亡重试与定时演出不能继承重启权限。
        self.startup = startup
        self._can_update = self._title_tapped = False

    def check_stop(self):
        if self.stop_requested():
            raise InterruptedError("用户已停止游戏登录")

    def safe_log(self, message):
        try:
            self.log(message)
        except Exception:
            pass

    def pause(self, duration):
        deadline = self.clock() + duration
        # 停止检查可能跨过截止时刻，不能用两次读到的不同时间计算同一次休眠。
        while (remaining := deadline - self.clock()) > 0:
            self.check_stop()
            self.sleeper(min(.1, remaining))
        self.check_stop()

    def _read(self, read, *, capture=False):
        def retry(message):
            if hasattr(self, "report"):
                key = "capture_retries" if capture else "read_retries"
                self.report[key] += 1
            self.safe_log(message)
        return navigation_read(read, check_stop=self.check_stop, retry_log=retry, pause=self.pause,
                               expired=lambda: self.clock() >= getattr(self, "_deadline", float("inf")))

    def query(self, command):
        shell = self.device.checked_shell if isinstance(self.device, MaaDevice) else self.device.shell
        return self._read(lambda: shell(command))

    def foreground(self):
        focus = self.query("dumpsys window")
        return bool(re.search(r"mCurrentFocus=[^\r\n]*?(?<![\w.])com\.sega\.pjsekai/", focus))

    def _game_window(self):
        package, activity = focused_app(self.query("dumpsys window"))
        return package == GAME and activity in GAME_ACTIVITIES

    def matches(self, frame, name):
        return name in self.navigator.templates and self.navigator.match(frame, name)[0] >= self.navigator.threshold

    def _reader(self):
        if self.ocr is None and self.ocr_root is not None:
            self.ocr = LineOcr(self.ocr_root)
        return self.ocr

    def playing(self, frame):
        return self.matches(frame, "life_hud") or self.matches(frame, "playing")

    def known_notice(self, frame):
        if self.playing(frame) or self._reader() is None:
            return False
        return self._notice_labels(frame)

    def known_tips(self, frame):
        return (login_tips(frame, self._reader()) and not self.playing(frame)
                and not self.matches(frame, "home"))

    def _notice_labels(self, frame):
        for box, expected in (((174, 29, 299, 59), "お知らせ"), ((491, 33, 550, 60), "一覧"),
                              ((729, 33, 791, 60), "不具合"), ((930, 34, 1054, 61), "関連サイト")):
            reading = self.ocr.read(frame, box)
            if reading.confidence < .85 or re.sub(r"\s+", "", reading.text) != expected:
                return False
        return True

    def popup(self, frame, *, managed):
        if frame.shape[:2] != (720, 1280):
            return None
        bounds = dialog_bounds(frame)
        if not managed and not bounds and not reward_band(frame):
            return None
        if self.playing(frame) or self._reader() is None:
            return None
        if self.startup and bounds:
            items = received_items_popup(frame, self.ocr, bounds)
            if items:
                return items
        if bounds and self._can_update:
            # 虚拟演出也会弹出相同的资源确认窗，只有本次标题点击收到回执才能接手登录下载。
            if managed and self._title_tapped:
                prompt = login_download_popup(frame, self.ocr, bounds)
                if prompt:
                    return prompt
            if not self._after_data_update and new_data_notice(frame, self.navigator, self.ocr):
                if date_update_ok(frame, self.ocr):
                    return LoginPopup("new_data", "有新数据并返回标题", (640, 424), (490, 301, 798, 454))
                return LoginPopup("blocked", "新数据按钮待确认", None, (490, 301, 798, 454))
        # 隔夜前台游戏也可能停在日更提示。只确认完整两行与唯一 OK，绝不接受普通 OK。
        if bounds and date_update_notice(frame, self.navigator, self.ocr):
            if date_update_ok(frame, self.ocr):
                return LoginPopup("date_update", "日期更新并返回标题", (640, 424), (490, 301, 798, 454))
            return LoginPopup("blocked", "日期更新按钮待确认", None, (490, 301, 798, 454))
        if managed:
            if bounds:
                return standard_dialog(frame, self.ocr, bounds=bounds)
            if self._notice_labels(frame):
                return notice_popup(frame)
        return reward_popup(frame, self.ocr, managed=managed)

    def capture(self):
        frame = self._read(self.device.screenshot, capture=True)
        if frame.shape[:2] != (720, 1280):
            raise RuntimeError("游戏登录截图不是 1280×720")
        return frame

    def _handle_popup(self, frame, popup, persist):
        report = self.report
        kind = popup.kind
        fingerprint = popup.fingerprint(frame)
        same = kind == self._popup_kind and same_content(self._popup_fingerprint, fingerprint)
        retries = self._popup_attempts if same else 0
        update = kind in ("new_data", "data_download")
        require_window = update or kind == "received_items"
        # 每张最多三次，连续奖励共享总上限。通信重试和公告另有独立上限。
        if (report["popup_requests"] >= 8 or retries >= 3
                or (kind == "notice" and report["notice_requests"] >= 3)
                or (kind == "network" and report["network_requests"] >= 2)
                or (kind == "date_update" and report["date_update_requests"] >= 1)
                or (update and report[f"{kind}_requests"])
                or (require_window and not self._game_window())
                or self.clock() - self._last_popup < (2. if kind == "network" else 1.)):
            return
        self.pause(.25)
        fresh = self.capture()
        if (self.popup(fresh, managed=self._managed_login) != popup
                or not same_content(fingerprint, popup.fingerprint(fresh))
                or (kind not in ("close", "network") and title_screen_visible(fresh, self.navigator))
                or not (self._game_window() if require_window else self.foreground())):
            return
        # 只在同一张已领取提示或公告仍停留时补点。不同页面重新从 BACK 开始。
        point = popup.point if update or kind in ("network", "date_update") or retries == 1 else None
        methods = {"network": "重试", "date_update": "日更 OK", "notice": "关闭叉", "close": "关闭按钮",
                   "new_data": "新数据 OK", "data_download": "下载游戏资源", "received_items": "已到账清单 OK"}
        method = methods.get(kind, "右下空白") if point else "BACK"
        self.check_stop()
        if self.clock() >= self._deadline:
            return
        self._popup_kind, self._popup_fingerprint = kind, popup.fingerprint(fresh)
        self._popup_attempts = retries + 1
        self._last_popup = self.clock()
        self._managed_login = True
        report["popup_requests"] += 1
        if update or kind in ("notice", "network", "date_update"):
            report[f"{kind}_requests"] += 1
        event = {"kind": kind, "method": method, "attempt": retries + 1}
        if kind == "new_data":
            self._title_tapped = False
        elif kind == "data_download":
            event["resource"] = popup.label
        report["popup_actions"].append(event)
        try:
            if point:
                self.device.tap(*point)
            else:
                back = getattr(self.device, "checked_back", None) or self.device.back
                back()
        except InterruptedError:
            raise
        except (OSError, RuntimeError) as error:
            self.check_stop()
            event["error"] = str(error)
            if update:
                self.safe_log(f"{popup.label}操作回执异常，本次不重复请求（{error}）")
            else:
                self.safe_log(f"登录操作回执异常，复查页面后再决定是否重试（{error}）")
        else:
            if kind == "data_download":
                # 单次受理才进入下载等待。下载中的 TIPS 不执行返回、补点或重启，等待不随刷新续期。
                self._downloading = True
                self._deadline = self.clock() + DATA_DOWNLOAD_TIMEOUT
                self._next_download_log = self.clock() + 30.
                event["acknowledged"] = True
            self.safe_log(f"登录时确认{popup.label}，已尝试{method}（第 {retries + 1} 次）")
        persist()

    def _menu(self, frame):
        if not menu_back_visible(frame) or self.playing(frame) or self.matches(frame, "home"):
            return None
        pages = [key for key in ("live_menu", "song_select", "prepare") if self.matches(frame, key)]
        if len(pages) != 1:
            return None
        if pages[0] == "prepare" and not any(self.matches(frame, key) for key in ("auto_on", "auto_off")):
            return None
        if pages[0] == "song_select":
            # 「決定」也会出现在其他弹窗。只接受选曲页右下的固定区域。
            if self.navigator.match(frame, "song_select", (890, 525, 1130, 655))[0] < self.navigator.threshold:
                return None
        return pages[0]

    def _stop_for_restart(self):
        # 强停不能走通用读重试。只有 pidof 确认目标进程消失，才允许后续启动。
        self.check_stop()
        shell = self.device.checked_shell
        shell("am force-stop com.sega.pjsekai")
        for attempt in range(3):
            self.check_stop()
            status = shell('pidof com.sega.pjsekai >/dev/null 2>&1; echo $?').strip()
            if status == "1":
                self.check_stop()
                return
            if status != "0" or attempt == 2:
                raise RuntimeError("日服进程未确认退出，停止重复启动")
            self.pause(.35)

    def restart_stalled_entry(self, page, eligible, *, deadline=None):
        """仅用于已确认卡在主页或 LIVE 菜单、尚未入房和开演的导航。"""
        self.safe_log("入口多次未响应，正在复核日服前台和当前页面")
        for index in range(2):
            self.check_stop()
            if not eligible() or not self._game_window():
                return False
            frame = self.capture()
            if (not self.navigator.live_entry_visible(frame, page)
                    or title_screen_visible(frame, self.navigator) or self.popup(frame, managed=True)):
                return False
            if index == 0:
                self.pause(.4)
        if not self._game_window() or not eligible() or (deadline is not None and self.clock() + 60 >= deadline):
            return False
        self._stop_for_restart()
        self.device.checked_shell("monkey -p com.sega.pjsekai -c android.intent.category.LAUNCHER 1")
        self.check_stop()
        self.safe_log("已重启日服游戏，登录后继续当前任务")
        result = self.run(wait_for_home=True, deadline=deadline, restarted=True)
        self.check_stop()
        if not result.get("completed") or result.get("phase") != "home_confirmed":
            raise RuntimeError("入口重启后未确认真实主页")
        return True

    def _recover_page(self, page, action, persist):
        # 每次动作都重新获取前台和截图；即使上一次回执失败也不直接重复输入。
        label = {"tips": "登录 TIPS", "live_menu": "LIVE 菜单", "song_select": "选曲页", "prepare": "单人准备页"}[page]
        method = {"tap": "点击右下空白", "back": "发送 ESC（Android BACK）", "restart": "仅重启一次日服游戏"}[action]
        self.safe_log(f"正在复查{label}，画面未变时将{method}")
        self.pause(.35)
        fresh = self.capture()
        if (self.playing(fresh) or self.matches(fresh, "home") or title_screen_visible(fresh, self.navigator)
                or self.popup(fresh, managed=True)):
            self._tips_since = None
            return
        if page == "tips":
            if not login_tips(fresh, self._reader()):
                self._tips_since = None
                return
        elif self._menu(fresh) != page:
            return
        if action == "restart" and page == "live_menu":
            if not self.navigator.live_entry_visible(fresh, page) or not self._game_window():
                return
        if not self.foreground():
            self._tips_since = None
            return
        self.check_stop()
        if self.clock() >= self._deadline:
            return
        event = {"page": page, "action": action, "elapsed": round(self.clock() - self._started, 2)}
        self.report["recovery_actions"].append(event)
        if action == "restart":
            self.report["restart_requests"] += 1
            # 重启是一次恢复尝试，期限从发出强停前开始，避免在关停与启动之间耗尽旧期限。
            self._deadline = self.clock() + 60.
            self._stop_for_restart()
            if self.clock() >= self._deadline:
                raise TimeoutError("已确认游戏退出，但登录期限已到，未继续启动")
            self.report["launch_requests"] += 1
            self.device.checked_shell("monkey -p com.sega.pjsekai -c android.intent.category.LAUNCHER 1")
            self._tips_since = None
            self._last_title = float("-inf")
            event["relaunch_sent"] = True
            self.safe_log("已确认日服游戏退出并重新发出启动请求，等待标题和主页")
        else:
            if page == "tips":
                self._tips_actions += 1
            else:
                self.report["menu_backs"] += 1
            self.check_stop()
            try:
                if action == "tap":
                    self.device.tap(1100, 535)
                else:
                    (getattr(self.device, "checked_back", None) or self.device.back)()
            except InterruptedError:
                raise
            except (RuntimeError, OSError) as error:
                event["error"] = str(error)
                self.safe_log(f"返回主页输入回执异常，将重新核对画面（{error}）")
            else:
                self.safe_log(f"已对{label}{method}，等待页面变化")
        persist()
        self.pause(1.)

    def _relaunch_after_update(self, persist):
        # 只拉起已被系统结束的日服，不再点击 UU。即使回执丢失也占用本次重启预算。
        event = {"page": "uu", "action": "relaunch_after_update",
                 "elapsed": round(self.clock() - self._started, 2)}
        self.check_stop()
        if self.clock() >= self._deadline:
            return
        self.report["recovery_actions"].append(event)
        self.report["restart_requests"] += 1
        self.report["launch_requests"] += 1
        # 冷启动从本次拉起开始计时，沿用原报告和操作次数，后续失焦不能再次续期。
        self._deadline = self.clock() + 60.
        try:
            self.device.checked_shell("monkey -p com.sega.pjsekai -c android.intent.category.LAUNCHER 1")
            event["relaunch_sent"] = True
        except InterruptedError:
            raise
        except (OSError, RuntimeError) as error:
            event["error"] = str(error)
        self.safe_log("系统更新中断了日服启动，已复核 UU 加速并请求重新启动一次，等待游戏主页")
        persist()

    def run(self, *, wait_for_home=False, resume=False, deadline=None, return_home=False, after_data_update=False,
            restarted=False, uu_start=None):
        if resume and hasattr(self, '_session'):
            directory, report = self._session
        else:
            directory = self.report_root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
            make_directory(directory, parents=True)
            report = {"schema_version": 1, "task": "game_login", "completed": False,
                      "started_at": datetime.now().astimezone().isoformat(), "launch_requests": 0,
                      "title_requests": 0, "notice_requests": 0, "network_requests": 0, "date_update_requests": 0,
                      "new_data_requests": 0, "data_download_requests": 0,
                      "popup_requests": 0, "popup_actions": [], "capture_retries": 0, "read_retries": 0,
                      "recovery_actions": [], "restart_requests": 0, "menu_backs": 0}
            # 导航恢复已发过一次启动请求，进程切换期间不能再启动一次。
            if restarted:
                report.update(launch_requests=1, restart_requests=1)
            self._session = directory, report
            self._started = self.clock()
            self._deadline = self._started + 60.
            self._tips_since = None
            self._tips_actions = 0
            self._last_title = self._last_popup = float('-inf')
            self._popup_kind = self._popup_fingerprint = None
            self._popup_attempts = 0
            self._saw_game = uu_start is not None
            self._title_tapped = self._downloading = False
            self._after_data_update = after_data_update
            self._managed_login = wait_for_home or return_home
        self.report = report
        persist = lambda: _write_json(directory / "report.json", report)
        frame = None
        try:
            self.check_stop()
            persist()
            density = self.query("wm density")
            values = re.findall(r"(?:Physical|Override) density: (\d+)", density)
            if not values or values[-1] != "240":
                raise RuntimeError("游戏登录要求当前设备 DPI 为 240")
            if "home" not in self.navigator.templates:
                raise RuntimeError("主页模板缺失，无法安全确认登录完成")
            self._can_update = self.startup and deadline is None and self.launch_game is None
            recover = ((self.startup or return_home) and deadline is None and self.launch_game is None
                       and not self._after_data_update)
            if deadline is not None:
                self._deadline = min(self._deadline, deadline)
            deadline = self._deadline
            stable_home = 0
            uu_pid = uu_start.launched_game_pid() if uu_start is not None and recover else None
            next_exit_check = self._started
            if resume and self.clock() >= deadline:
                # 输入期限耗尽后只读接纳用户已经返回的真实主页；不重置登录预算或重新点标题。
                for _ in range(2):
                    self.check_stop()
                    frame = self.capture()
                    if (not self.foreground()
                            or not self.matches(frame, 'home') or title_screen_visible(frame, self.navigator)
                            or self.playing(frame) or self.popup(frame, managed=True)):
                        raise TimeoutError("登录输入期限已耗尽，等待用户返回实际主页")
                    self.pause(.25)
                self._read(self.device.preflight)
                report.update(completed=True, phase='home_confirmed_after_deadline')
                persist()
                return report
            while self.clock() < deadline:
                self.check_stop()
                # 下载和广告返回后的重登只属于游戏主窗口。外部页面不截图、不计入连续主页。
                require_game = self._downloading or self._after_data_update
                if require_game and not self._game_window():
                    frame = None
                    stable_home = 0
                    self.pause(.75)
                    continue
                frame = self.capture()
                foreground = self._game_window() if require_game else self.foreground()
                if require_game and not foreground:
                    frame = None
                    stable_home = 0
                    self.pause(.75)
                    continue
                if self.clock() >= deadline:
                    break
                title = foreground and title_screen_visible(frame, self.navigator)
                if title:
                    self._managed_login = True
                self._saw_game |= foreground
                if (recover and foreground and not self._managed_login and not title
                        and self.known_notice(frame)):
                    self._managed_login = True
                popup = self.popup(frame, managed=self._managed_login) if foreground else None
                if self._downloading:
                    # 下载确认消失不代表登录完成。仅在明确回到登录流程后恢复常规时间预算。
                    resumed = (foreground and ((not popup and (title or self.matches(frame, "home")))
                               or (popup and popup.kind in ("notice", "reward", "live_reward", "received_items"))))
                    if resumed:
                        self._downloading = False
                        deadline = self._deadline = min(deadline, self.clock() + 60.)
                        self.safe_log("已离开游戏资源下载页，继续确认登录主页")
                    elif not popup or popup.kind != "network":
                        report["last_page"] = "download"
                        stable_home = 0
                        if self.clock() >= self._next_download_log:
                            self._next_download_log = self.clock() + 30.
                            self.safe_log("已请求游戏追加数据，等待下载结束并返回登录流程")
                        self.pause(1.)
                        continue
                tips = (recover and not report["data_download_requests"] and not report["new_data_requests"]
                        and foreground and not title and popup is None and self.known_tips(frame))
                if not tips:
                    self._tips_since = None
                else:
                    self._managed_login = True
                    report["last_page"] = "tips"
                    stable_home = 0
                    if self._tips_since is None:
                        self._tips_since = self.clock()
                        self.safe_log("已识别 TIPS 加载页，等待进入主页")
                    elapsed = self.clock() - self._tips_since
                    # 启动时偶遇其他流程的加载页仅等待。明确要求返回主页或本轮点过标题才可接管。
                    if return_home or wait_for_home or report["title_requests"]:
                        if self._tips_actions == 0 and elapsed >= 10:
                            self._recover_page("tips", "tap", persist)
                        elif self._tips_actions == 1 and elapsed >= 20:
                            self._recover_page("tips", "back", persist)
                        elif (elapsed >= 40 and not report["restart_requests"]
                              and report["title_requests"] < 3):
                            self._recover_page("tips", "restart", persist)
                            deadline = self._deadline
                    self.pause(.25)
                    continue
                if popup:
                    if popup.kind == "blocked" and report.get("last_page") != "blocked":
                        self.safe_log("检测到登录对话框，尚未确认关闭或重试按钮，继续复查")
                    report["last_page"] = popup.kind
                    stable_home = 0
                    if popup.kind != "blocked":
                        self._handle_popup(frame, popup, persist)
                        deadline = self._deadline
                    self.pause(.25)
                    continue
                if return_home and foreground and not title:
                    if self.playing(frame):
                        raise RuntimeError("仍在演奏，未发送返回或重启操作")
                    page = self._menu(frame)
                    if page:
                        stable_home = 0
                        report["last_page"] = page
                        if report["menu_backs"] >= 6:
                            if (recover and page == "live_menu" and not report["restart_requests"]
                                    and not report["title_requests"] and self._game_window()
                                    and self.navigator.live_entry_visible(frame, page)):
                                self._recover_page(page, "restart", persist)
                                deadline = self._deadline
                                continue
                            raise RuntimeError("菜单返回已达六次，仍未确认主页")
                        self._recover_page(page, "back", persist)
                        continue
                if foreground and not self._managed_login:
                    # 已运行的非标题页交给各任务原有安全策略，包括准备、房内、演奏和未知页。
                    self._read(self.device.preflight)
                    report.update(completed=True, phase="already_running")
                    persist()
                    return report
                report["last_page"] = "title" if title else "waiting" if foreground else "background"
                if foreground and not title and self.matches(frame, "home") and not self.playing(frame):
                    report["last_page"] = "home"
                    stable_home += 1
                    if stable_home >= 2:
                        self._read(self.device.preflight)
                        report.update(completed=True, phase="home_confirmed")
                        persist()
                        self.safe_log("日服游戏登录已确认实际主页，继续当前任务")
                        return report
                else:
                    stable_home = 0
                if (not foreground and uu_pid and not report["restart_requests"]
                        and not report["title_requests"] and not report["popup_requests"]
                        and self.clock() >= next_exit_check):
                    next_exit_check = self.clock() + 2.
                    if uu_start.confirmed_update_exit(uu_pid):
                        self._relaunch_after_update(persist)
                        deadline = self._deadline
                elif not foreground and not self._saw_game and report["launch_requests"] == 0:
                    self._managed_login = True
                    report["launch_requests"] += 1
                    persist()
                    self.check_stop()
                    self.safe_log("当前日服未在前台，启动游戏并等待标题登录")
                    self.check_stop()
                    if self.clock() >= deadline:
                        break
                    # 启动指定日服包，不强停用户的其他前台应用。
                    if self.launch_game is None:
                        self.device.shell("monkey -p com.sega.pjsekai -c android.intent.category.LAUNCHER 1")
                    else:
                        self.launch_game()
                elif (title and report["title_requests"] < 3
                      and self.clock() - self._last_title >= 5.):
                    # shell 检查可能经历页面切换，点击前必须重新取帧并再次确认标题。
                    fresh = self.capture()
                    self.check_stop()
                    if (not title_screen_visible(fresh, self.navigator)
                            or self.popup(fresh, managed=True) or not self.foreground()):
                        self.pause(.25)
                        continue
                    report["title_requests"] += 1
                    self._last_title = self.clock()
                    persist()
                    self.check_stop()
                    self.safe_log("已确认游戏登录页，点击 TAP TO START 登录")
                    self.check_stop()
                    if self.clock() >= deadline:
                        break
                    try:
                        self.device.tap(640, 620)
                        self._title_tapped = True
                    except InterruptedError:
                        raise
                    except (RuntimeError, OSError) as error:
                        # 协力与结算恢复由原调用方接管异常。普通登录仅在新帧仍为标题时重试。
                        if resume:
                            raise
                        self.check_stop()
                        report.setdefault("title_input_errors", []).append(str(error))
                        self.safe_log("标题点击回执异常，重新确认当前页面，仍在标题时再尝试")
                self.pause(.25)
            raise TimeoutError(f"游戏启动与登录在 {self.clock() - self._started:.0f} 秒内未确认实际主页，"
                               f"末页 {report.get('last_page')}，弹窗操作 {report['popup_requests']} 次，"
                               f"恢复操作 {len(report['recovery_actions'])} 次，重启 {report['restart_requests']} 次")
        except Exception as error:
            report.update(error=f"{type(error).__name__}: {error}", cancelled=self.stop_requested())
            if enabled() and isinstance(error, TimeoutError) and frame is not None and not report["cancelled"]:
                try:
                    if self.foreground():
                        write_image(directory / "last-frame.png", frame)
                        report["last_frame"] = "last-frame.png"
                except Exception as diagnostic_error:
                    self.safe_log(f"登录现场保存失败（{diagnostic_error}）")
            raise
        finally:
            self._can_update = False
            report["finished_at"] = datetime.now().astimezone().isoformat()
            persist()


def login_at_task_start(context, root, log_message=None, *, device=None, return_home=False):
    root = Path(root)
    if device is None:
        device = MaaDevice(context.tasker.controller)
    config = Path(os.environ.get("MAAPJSK_TEMPLATE_CONFIG", root / "config/maapjsk-templates.json"))
    navigator = Navigator(device, config, stop_requested=lambda: bool(context.tasker.stopping))
    return GameLogin(device, navigator, root / "debug/game-login-runs",
                     stop_requested=lambda: bool(context.tasker.stopping), log_message=log_message,
                     ocr_root=root / "resource/models/song_title_ocr", startup=True).run(return_home=return_home)
