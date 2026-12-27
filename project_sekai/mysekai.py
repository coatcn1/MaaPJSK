from __future__ import annotations

from collections import Counter
from datetime import datetime
import math
from pathlib import Path
from uuid import uuid4

from .diagnostics import make_directory, write_json
from .mysekai_chest import RuinsRoute, try_blueprint_box
from .mysekai_footprint import Footprint
from .mysekai_harvest import Harvest
from .mysekai_motion import GroundTracker, PatrolPath
from .mysekai_pages import MySekaiPages, SITES, field_hud
from .mysekai_patrol import MappedPatrol
from .mysekai_report import MATERIAL_NAMES, confirmed_items, write_route
from .mysekai_resources import field_order
from .mysekai_vision import energy
from .mysekai_visitors import VisitorPatrol
from .song_identity import write_image
from .uu_game_start import GAME, focused_app


MODES = ("daily", "talk", "record", "gather", "gather_reserve", "pickup")


class MySekai:
    def __init__(self, login, report_root):
        self.login = login
        self.device = login.device
        self.pages = MySekaiPages(login.navigator, login.ocr)
        self.report_root = Path(report_root)
        self.clock, self.pause, self.log = login.clock, login.pause, login.safe_log
        self.tracker = GroundTracker()
        self.last_frame = None
        self.visible_materials = Counter()
        self.footprint = None

    def check(self):
        self.login.check_stop()
        if self.clock() >= self.deadline:
            raise TimeoutError("家园行动已达到本次时间上限")

    def save(self):
        write_json(self.directory / "report.json", self.report)

    def evidence(self, label, frame=None):
        image = self.last_frame if frame is None else frame
        if image is not None:
            write_image(self.directory / (label + ".png"), image)

    def event(self, kind, *, deferred=False, **values):
        self.report["events"].append(dict(kind=kind, t=round(self.clock() - self.started, 2),
                                          site=self.site, **values))
        # 沿途观察不能让整份报告的磁盘写入延后松杆。停步事件或任务收尾会一起保存。
        if not deferred:
            self.save()

    def sample(self):
        self.check()
        frame = self.device.screenshot()
        self.check()
        self.previous_frame = self.last_frame
        self.last_frame = frame
        return frame if self.pages.check_safe(frame) else None

    def foreground(self):
        self.check()
        if focused_app(self.device.checked_shell("dumpsys window"))[0] != GAME:
            raise RuntimeError("日服游戏已离开前台，停止家园操作")
        self.check()

    def wait(self, detect, label, *, timeout=15, stable=2, receipts=False):
        # 读取同一动作的两张独立截图。加载、遮罩和目标变化都不能复用上一帧的坐标。
        deadline = min(self.deadline, self.clock() + timeout)
        count, last = 0, None
        acknowledged = set()
        while self.clock() < deadline:
            frame = self.sample()
            current = detect(frame) if frame is not None else None
            if receipts and not current and frame is not None and self.site in SITES and self.site != "garden":
                message = self.pages.reward_banner(frame)
                if message and message not in acknowledged and len(acknowledged) < 4:
                    self.pause(.16)
                    fresh = self.sample()
                    if fresh is not None and self.pages.reward_banner(fresh) == message:
                        self.foreground()
                        if self.clock() >= deadline:
                            break
                        self.device.tap(243, 348)
                        acknowledged.add(message)
                        if message.startswith("レコードを獲得しました"):
                            self.report["record_obtained"] = True
                        self.event("reward", text=message)
                        self.evidence("reward-" + str(len(self.report["events"])), fresh[228:491])
                        self.log("家园获得提示　" + message)
                        self.pause(.55)
                    count, last = 0, None
                    continue
            if current:
                count = count + 1 if current == last else 1
                if count >= stable:
                    self.foreground()
                    if self.clock() >= deadline:
                        break
                    return current, frame
            else:
                count = 0
            last = current
            self.pause(.18 if current else .35)
        raise TimeoutError(f"家园画面未确认{label}，停止本次操作")

    def click(self, detect, label, *, timeout=8):
        point, _ = self.wait(detect, label, timeout=timeout)
        self.check()
        self.device.tap(*point)
        self.event("tap", action=label, point=point)
        self.pause(.4)

    def on_site(self, frame):
        if not field_hud(frame):
            return False
        if self.site == "garden":
            return self.pages.garden(frame)
        return self.site in SITES and not self.pages.garden(frame)

    def enter(self):
        def initial(frame):
            if self.pages.garden(frame):
                return "garden"
            if field_hud(frame):
                return "field"
            if self.pages.home(frame):
                return "home"
            return None

        start, _ = self.wait(initial, "游戏主页、自宅或家园野外", timeout=18)
        if start == "home":
            # 进入家园和切换到其他活动可能发生在同一前台。提交前仍须能读到主页上的家园入口。
            fresh = self.sample()
            if fresh is None or not self.pages.home(fresh):
                raise RuntimeError("主页上的家园入口已变化，停止进入")
            self.foreground()
            self.check()
            self.device.tap(990, 649)
            self.event("tap", action="进入 MySEKAI")
            self.evidence("entry", fresh[605:690, 900:1100])
            self.pause(1.)
        self.site = "garden"
        if start == "field":
            self.click(lambda f: (48, 48) if field_hud(f) else None, "核对家园位置")
            self.site, _ = self.wait(self.pages.current_site, "地图定位", timeout=7)
            self.click(lambda f: self.pages.map_back(f, self.site), "收起家园地图")
        self.wait(self.on_site, SITES[self.site].label, timeout=60)
        self.path = PatrolPath()
        self.visible_materials.clear()
        self.event("arrived")
        self.log(f"已进入 MySEKAI {SITES[self.site].label}")

    def menu_energy(self, *, leave=False):
        self.click(lambda f: (1232, 48) if self.on_site(f) else None, "打开家园菜单")

        def read(frame):
            if self.pages.menu(frame):
                value = energy(frame, (1112, 109))
                if value is not None:
                    return (round(value * 100),)
            return None

        (percent,), _ = self.wait(read, "体力环", timeout=7)
        self.report["energy_percent"] = percent
        self.event("energy", energy_percent=percent)
        self.log(f"家园体力环约剩余 {percent}%")
        if not leave:
            self.click(self.pages.close_menu, "关闭家园菜单")
            self.wait(self.on_site, "可移动场景")
        return percent

    def leave(self):
        remaining = self.menu_energy(leave=True)
        self.report["energy_depleted"] = remaining == 0
        self.click(self.pages.exit_home, "返回游戏主页")
        self.wait(self.pages.home, "游戏主页", timeout=60)
        self.event("home")
        self.log("已从 MySEKAI 返回游戏主页")

    def find_visitors(self):
        patrol = VisitorPatrol(self)
        chats = []
        while len(chats) < 5 and patrol.seek():
            chats.append(patrol.finish_talk())
        self.report["dialogues"] = chats
        self.log(f"自宅巡路完成，确认 {len(chats)} 段对话")

    def open_map(self):
        self.click(lambda f: (48, 48) if self.on_site(f) else None, "打开家园地图")
        location, frame = self.wait(self.pages.current_site, "地图定位", timeout=7)
        if location != self.site:
            raise RuntimeError("家园地图的当前位置与计划不符")
        weather = self.pages.weather(frame)
        if weather and self.report.get("weather") != weather:
            self.report["weather"] = weather
            self.event("weather", name=weather)
            self.log(f"家园天气为{weather}，按地物轮廓寻路")

    def travel(self, destination):
        if destination == self.site:
            return
        site = SITES[destination]
        self.open_map()
        self.click(lambda f: self.pages.destination(f, destination)
                   if self.pages.current_site(f) == self.site else None, "传送到" + site.label)
        self.site = destination
        self.pause(.8)
        self.wait(self.on_site, site.label, timeout=45)
        # 野外各区域有相同的界面。传送后重新核对 HERE 位置，不以加载结束作为到达证明。
        self.open_map()
        self.click(lambda f: self.pages.map_back(f, self.site), "收起家园地图")
        self.wait(self.on_site, site.label)
        self.path = PatrolPath()
        self.visible_materials.clear()
        self.event("arrived")
        self.log(f"已到达{site.label}")

    def note_materials(self, *, settle=False, sample_more=True):
        # 提示有滑入动画。不同的行可以错开出现，逐条做双帧确认，旧提示未退场前不重复计数。
        if self.site == "garden":
            return False
        previous = self.pages.materials(self.previous_frame)
        current = self.pages.materials(self.last_frame)
        found = False
        for index in range(4):
            # 同种物品可能分为两行各 ×1。按同时可见的行数去重，不能把相同内容合并成一件。
            old, new = Counter(previous), Counter(current)
            self.visible_materials &= old | new
            receipts = (old & new) - self.visible_materials
            if receipts:
                self.evidence("items-" + str(len(self.report["events"])), self.last_frame[181:405, :428])
                self.visible_materials.update(receipts)
                for (name, size), count in receipts.items():
                    amount = size * count
                    self.event("material", name=name, amount=amount)
                    self.log(f"家园拾取　{MATERIAL_NAMES.get(name, name)} ×{amount}")
                found = True
            if not sample_more or index == 3 or (current == previous and (not settle or current or index >= 1)):
                break
            self.pause(.16)
            frame = self.sample()
            if frame is None or not self.on_site(frame):
                break
            previous, current = current, self.pages.materials(frame)
        return found

    def move(self, dx, dy, duration_ms, *, tracked=None):
        if not 100 <= duration_ms <= 1500 or not (0 < math.hypot(dx, dy) <= 180):
            raise ValueError("家园摇杆方向或时长超出范围")
        # 起点固定在摇杆区域，单步有时限。移动结束后核对场景，拒绝在未知页面继续执行路径。
        _, before = self.wait(self.on_site, "可移动场景", timeout=5)
        self.check()
        self.device.checked_swipe(260, 500, 260 + dx, 500 + dy, duration_ms)
        first = self.tracker.features(before)
        self.pause(.42)
        _, after = self.wait(self.on_site, "移动结束", timeout=14, receipts=True)
        # 后续拾取提示可能需要多看一帧，单独保留本次位移的两张站定画面。
        first_still = self.previous_frame
        self.note_materials()
        motion = self.tracker.estimate(first, self.tracker.features(after))
        if motion is None:
            motion = self.tracker.ground_shift(before, after)
        tracking = ("ground" if motion.ground else "features") if motion else None
        if motion is None and tracked is not None:
            origin, locate = tracked
            candidates = locate(first_still, after)
            motion = self.tracker.landmark_shift(origin, candidates, (dx, dy, duration_ms))
            if motion:
                tracking = "landmark"
        self.path.observe(motion, dx, dy, duration_ms)
        delta = [round(motion.dx, 1), round(motion.dy, 1), motion.inliers] if motion else None
        self.event("move", swipe=[dx, dy, duration_ms], delta=delta,
                   tracker=tracking,
                   position=[round(self.path.x), round(self.path.y)])
        if self.site == "ruins" and self.report["mode"] in ("daily", "record") and "ruins_chest_action" not in self.report:
            self.evidence("ruins-last")
            self.evidence(f"ruins-step-{len(self.path.history) % 3}")
        return after, motion

    def patrol(self, mode):
        harvest = Harvest(self)
        if mode in ("daily", "talk"):
            self.travel("garden")
            self.find_visitors()
        if mode != "talk" and not self.menu_energy() and mode != "pickup":
            self.log("家园体力已空，本次不再采集")
            self.report["field_actions"] = 0
            return
        if mode in ("daily", "record"):
            if self.site == "ruins":
                self.travel("garden")
            self.travel("ruins")
            station = RuinsRoute(self, harvest)
            prepared = station.prepare()
            if prepared and mode == "daily" and self.report["energy_percent"] > 4:
                self.report["blueprint_chest_action"] = try_blueprint_box(self, harvest)
            opened = prepared and station.find()
            self.report["ruins_chest_action"] = opened
            if not opened:
                self.log("未确认可开启的遗迹白箱，已跳过")
        if mode in ("daily", "gather", "gather_reserve", "pickup"):
            if not self.report.get("weather") and not harvest.end_search:
                self.open_map()
                self.click(lambda f: self.pages.map_back(f, self.site), "收起家园地图")
                self.wait(self.on_site, "可移动场景")
            order = field_order(self.report.get("weather"))
            if mode == "pickup" and self.site in order:
                order = (self.site,) + tuple(s for s in order if s != self.site)
            self.event("priority_order", areas=order)
            patrol = MappedPatrol(self, harvest)
            for destination in order:
                if harvest.end_search or self.clock() >= self.deadline - 120:
                    break
                target = "遗留掉落" if mode == "pickup" else "优先采集物"
                self.log(f"{SITES[destination].label}沿已测路线寻找{target}")
                patrol.survey(destination)
                patrol.resume()
            patrol.resume(last=True)
            patrol.revisit_all(order)
            self.report["energy_depleted"] = harvest.empty
            if mode == "pickup":
                self.log("已结束拾取巡路，本次没有点击采集或开箱")
            elif mode == "gather_reserve" and harvest.end_search and not harvest.empty:
                self.log("已为下一次开箱预留少量家园体力")
            elif not harvest.empty:
                self.log("已结束本轮巡路，未确认体力耗尽")
        self.report["field_actions"] = harvest.actions

    def outcome(self, mode):
        # 返回游戏主页只说明完成了收尾。单项寻箱必须实际开箱，不能把跳过目标计为成功。
        if mode == "record" and not self.report.get("ruins_chest_action"):
            return "未能确认开启遗迹白箱"
        if mode == "record" and not self.report.get("record_obtained"):
            return "已开箱，未能确认获得唱片"
        if mode == "pickup" and not any(e["kind"] == "waypoint" and e.get("reason") == "arrived"
                                        for e in self.report["events"]):
            return "未到达可确认的野外观察点"
        if mode == "gather_reserve" and self.report.get("energy_percent", 100) <= 13:
            return None
        if mode in ("gather", "gather_reserve") and not self.report.get("energy_depleted") and not self.report.get("field_actions"):
            return "仍有家园体力，本次未找到可确认的徒手采集点"
        return None

    def run(self, mode):
        if mode not in MODES:
            raise ValueError("家园行动模式无效")
        self.started = self.clock()
        self.deadline = self.started + 1200
        self.footprint = Footprint()
        self.site = None
        self.last_frame = None
        self.visible_materials.clear()
        self.directory = self.report_root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
        make_directory(self.directory, parents=True)
        self.report = {"schema_version": 1, "task": "mysekai", "mode": mode, "completed": False,
                       "events": [], "started_at": datetime.now().astimezone().isoformat()}
        try:
            self.check()
            self.report["login"] = self.login.run()
            self.enter()
            self.patrol(mode)
            self.leave()
            self.check()
            issue = self.outcome(mode)
            if issue:
                self.report["error"] = issue
                self.log("家园行动未完成，" + issue)
            else:
                self.report["completed"] = True
            return self.report
        except Exception as error:
            stopped = self.login.stop_requested()
            self.report.update(cancelled=stopped, error=f"{type(error).__name__}: {error}")
            if self.last_frame is not None and not stopped:
                write_image(self.directory / "failure.png", self.last_frame)
            raise
        finally:
            self.report["finished_at"] = datetime.now().astimezone().isoformat()
            self.report["confirmed_items"] = confirmed_items(self.report["events"])
            if self.report["confirmed_items"] and not self.login.stop_requested():
                items = "、".join(f"{MATERIAL_NAMES.get(k, k)} ×{v}" for k, v in self.report["confirmed_items"].items())
                self.log("家园已确认收获　" + items)
            self.save()
            try:
                self.report["terrain"] = self.footprint.save(self.directory)
                if self.report["terrain"]:
                    self.save()
            except (OSError, RuntimeError, ValueError, MemoryError) as error:
                self.log(f"家园地面拼图写入失败，{error}")
            finally:
                self.footprint = None
            try:
                path = self.directory / "route.html"
                if write_route(path, self.report) and not self.login.stop_requested():
                    self.log(f"家园巡路回放　{path}")
            except OSError as error:
                self.log(f"家园路线图写入失败，{error}")
