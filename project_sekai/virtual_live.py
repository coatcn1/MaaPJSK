from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
from uuid import uuid4

import cv2

from .diagnostics import make_directory, write_json
from .device import navigation_read, navigation_request
from .navigator import ENTRY_RESTART_AFTER
from .uu_game_start import GAME, focused_app
from .virtual_live_pages import VirtualPages

JST = timezone(timedelta(hours=9))
NEXT_HOUR = "下一个整点"


def parse_time(value):
    if value == NEXT_HOUR:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"(?:[01]?[0-9]|2[0-3])[:：][0-5][0-9]", value):
        raise ValueError("开演时间请填下一个整点或本地 24 小时制时间，如 20:30")
    return tuple(map(int, value.replace("：", ":").split(":")))


def resolve_time(value, now):
    parts = parse_time(value)
    if parts is None:
        return now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    target = now.replace(hour=parts[0], minute=parts[1], second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return target


class VirtualLive:
    def __init__(self, login, report_root, *, now=None):
        self.login, self.device = login, login.device
        self.pages, self.root = VirtualPages(login), Path(report_root)
        self.now = now or (lambda: datetime.now().astimezone())
        self.clock, self.pause, self.log = login.clock, login.pause, login.safe_log

    def remaining(self):
        return self.target.timestamp() - self.now().timestamp()

    def check(self):
        self.login.check_stop()
        if self.clock() >= self.deadline:
            raise TimeoutError("已超出本场入场及离场的等待时间")
        if abs(self.remaining() - (self.open_at - self.clock())) > 15:
            raise RuntimeError("系统时间与计时器不一致，请核实本地时间后重新预约")

    def event(self, kind, **values):
        self.report["events"].append({"kind": kind, "at": self.now().isoformat(), **values})
        write_json(self.directory / "report.json", self.report)

    def sample(self):
        self.check()
        frame = navigation_read(self.device.screenshot, check_stop=self.check,
                                retry_log=self.log, pause=self.pause)
        self.check()
        if frame.shape[:2] != (720, 1280):
            raise RuntimeError("虚拟演出要求横屏 1280×720")
        return frame

    def foreground(self):
        self.check()
        if focused_app(self.device.checked_shell("dumpsys window"))[0] != GAME:
            raise RuntimeError("日服游戏已离开前台，停止虚拟演出操作")
        self.check()

    def wait(self, detect, label, timeout=18):
        end = min(self.deadline, self.clock() + timeout)
        last = None
        while self.clock() < end:
            frame = self.sample()
            value = detect(frame)
            if value is not None and value == last and self.clock() < end:
                return frame, value
            last = value
            self.pause(.3)
        raise TimeoutError(f"未确认{label}，已停止操作")

    def tap(self, point, guard, kind):
        self.foreground()
        if not guard(self.sample()):
            raise RuntimeError(f"{kind}前界面已变化，停止操作")
        self.foreground()
        if kind in {"open_live", "open_virtual"}:
            navigation_request(lambda: self.device.tap(*point), self.log)
        else:
            self.device.tap(*point)
        self.event(kind)
        self.pause(.55)

    def until(self, advance):
        notice_at = self.clock() + 300
        while (delay := self.remaining() - advance) > 0:
            self.check()
            if self.clock() >= notice_at:
                self.log(f"预约仍在等待，约 {int(delay)} 秒后开始入场准备")
                notice_at = self.clock() + 300
            self.pause(min(30., delay))
        self.check()

    def time_matches(self, seconds):
        return seconds is not None and abs(self.remaining() - seconds) <= 16

    @staticmethod
    def banner(frame, y):
        return cv2.resize(frame[y - 105:y + 4, 648:1020], (112, 32), interpolation=cv2.INTER_AREA)

    def select_show(self):
        pages = self.pages
        initial, rows = self.wait(lambda f: pages.calendars(f) or None, "可见场次的日历按钮")
        for index, point in enumerate(rows):
            self.check()
            if self.remaining() <= 0:
                raise TimeoutError("已到开演时间，未能在开演前核实场次")
            y = point[1]
            poster = self.banner(initial, y)

            def same_row(frame, original=poster, row_y=y):
                return (pages.calendars(frame) == rows and
                        cv2.absdiff(original, self.banner(frame, row_y)).mean() < 10)

            self.tap(point, same_row, "open_calendar")
            # False 表示两帧均已识别日程页、但未看到预约场次。None 表示页面未知，不能推进。
            _, match = self.wait(lambda f: pages.scheduled(f, self.japan), "日程及日本开演时间")
            self.event("schedule", row=index + 1, match=match)
            self.tap((638, 655), lambda f, expected=match: pages.scheduled(f, self.japan) is expected,
                     "close_calendar")
            self.wait(lambda f: same_row(f) or None, "日程对应的原海报")
            if match:
                self.log(f"已核对第 {index + 1} 张海报，日服 {self.japan:%m/%d %H:%M}，正在进房")
                self.tap((835, y - 55), same_row, "choose_show")
                return
        raise RuntimeError(f"可见海报中未找到日服 {self.japan:%m/%d %H:%M} 场次，未进入其他房间")

    def room(self):
        p = self.pages

        def destination(frame):
            if p.lobby_time(frame) is not None:
                return "lobby"
            if p.download(frame):
                return "download"
            return None

        _, page = self.wait(destination, "追加数据下载提示或等候区", 90)
        if page == "download":
            self.log("已确认所选场次的追加数据下载提示")
            self.tap((760, 541), p.download, "download")
            self.wait(lambda f: p.lobby_time(f) is not None or None, "下载后的等候区", 180)

    def enter(self):
        p = self.pages
        frame, page = self.wait(p.location, "主页、演出菜单、虚拟演出列表或倒计时")
        if page == "receipt":
            self.tap((636, 501), p.reward, "previous_receipt")
            frame, page = self.wait(lambda f: "home" if p.location(f) == "home" else None, "游戏主页")
        # 主页与菜单都可能吞掉点击。只有实际切页才换操作，重登不能推迟预约或重复入场确认。
        if page in {"home", "menu"}:
            end = min(self.open_at, self.clock() + 18)
            requests = {"home": 0, "menu": 0}
            restarted = False
            while page in requests:
                if self.clock() >= end:
                    raise TimeoutError("虚拟演出入口持续无响应")
                if requests[page] >= ENTRY_RESTART_AFTER and not restarted and self.remaining() > 60:
                    restarted = True
                    entry = "home" if page == "home" else "live_menu"
                    if self.login.navigator.restart_stalled_entry(entry, deadline=self.open_at):
                        self.event("entry_restarted")
                        end = min(self.open_at, self.clock() + 18)
                else:
                    requests[page] += 1
                    if page == "home":
                        self.tap((1194, 649), lambda f: p.location(f) == "home", "open_live")
                    else:
                        self.tap((748, 587), p.live_menu, "open_virtual")
                _, page = self.wait(p.location, "演出菜单或虚拟演出列表", end - self.clock())
            if page not in {"list", "lobby", "stage"}:
                raise RuntimeError("虚拟演出入口页面已变化，未继续入场")
        if page == "list":
            self.select_show()
            self.room()
            page = "lobby"
        if page == "lobby":
            frame, _ = self.wait(lambda f: p.lobby_time(f) is not None or None, "等候区倒计时")
            if not self.time_matches(p.lobby_time(frame)):
                raise RuntimeError("等候区倒计时与预约场次不符，未入场")
            self.tap((1185, 160), lambda f: self.time_matches(p.lobby_time(f)), "enter_room")
            self.wait(lambda f: p.enter_prompt(f) or None, "入场确认")
            self.tap((760, 425), p.enter_prompt, "confirm_entry")
        frame, _ = self.wait(lambda f: (p.stage_hud(f) and p.stage_time(f) is not None) or None,
                             "场内开演倒计时", 65)
        count = p.stage_time(frame)
        if not self.time_matches(count):
            raise RuntimeError("场内倒计时与预约时间不符，保留现场")
        self.event("inside", seconds=count)
        self.log(f"已入场，距开演约 {count} 秒，等待舞台角色登场")

    def watch_opening(self):
        self.until(3)
        # 角色出场必须跨帧出现在相近位置；起始倒计时归零或灯亮都不足以单独触发退场。
        previous = ()
        while self.clock() < self.deadline - 90:
            frame = self.sample()
            current = self.pages.performers(frame) if self.remaining() <= 0 else ()
            if any(abs(x - u) < 44 and abs(y - v) < 28 for x, y in current for u, v in previous):
                self.event("performers", positions=current)
                self.log("已确认舞台角色登场，正在核对中途退场和奖励提示")
                return
            previous = current
            self.pause(.6)
        raise TimeoutError("未能可靠确认角色登场，已留在场内，不提前退场")

    def leave(self):
        p = self.pages
        self.tap((58, 54), lambda f: bool(p.performers(f)), "open_exit")
        self.wait(lambda f: p.exit_prompt(f) or None, "中途退场后仍可从主页领取奖励的提示")
        self.tap((760, 541), p.exit_prompt, "confirm_exit")
        self.wait(lambda f: p.lobby(f) or None, "离场后的等候区", 35)
        self.report["left_stage"] = True
        self.tap((42, 42), p.lobby, "leave_lobby")
        self.wait(lambda f: p.leave_lobby_prompt(f) or None, "退出等候区确认")
        self.tap((760, 425), p.leave_lobby_prompt, "confirm_leave_lobby")
        _, page = self.wait(lambda f: "home" if p.home(f) else ("list" if p.listing(f) else None),
                            "返回主页或虚拟演出列表", 45)
        # 主页可能先弹出上一场的奖励，不能将它计入本场。
        self.event("returned", page=page)
        self.log("已离场。本场参加奖励由游戏在演出结束后发放，请在主页查看")

    def run(self, value):
        started = self.now()
        self.target = resolve_time(value, started)
        self.japan = self.target.astimezone(JST)
        self.open_at = self.clock() + (self.target.timestamp() - started.timestamp())
        self.deadline = self.open_at + 210
        self.directory = self.root / (started.strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
        make_directory(self.directory, parents=True)
        self.report = {"schema_version": 1, "task": "virtual_live", "completed": False,
                       "target": self.target.isoformat(), "japan": self.japan.isoformat(),
                       "left_stage": False, "reward_confirmed": False, "events": []}
        try:
            self.check()
            self.event("scheduled")
            self.log(f"预约本地 {self.target:%m/%d %H:%M}（日服 {self.japan:%m/%d %H:%M}），"
                     "提前 8 分钟进场准备，请保持任务运行")
            self.until(8 * 60)
            self.report["login"] = self.login.run(deadline=self.open_at)
            self.foreground()
            self.enter()
            self.watch_opening()
            self.leave()
            self.check()
            self.report["completed"] = True
            return self.report
        except Exception as error:
            self.report["error"] = str(error)
            raise
        finally:
            self.report["ended_at"] = self.now().isoformat()
            write_json(self.directory / "report.json", self.report)
