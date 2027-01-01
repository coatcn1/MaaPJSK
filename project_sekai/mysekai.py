from __future__ import annotations

from collections import Counter
from datetime import datetime
import math
from pathlib import Path
from uuid import uuid4

from .device import DeviceReadError, navigation_read
from .diagnostics import make_directory, write_json
from .mysekai_chest import RuinsRoute, try_blueprint_box
from .mysekai_footprint import Footprint
from .mysekai_harvest import Harvest
from .mysekai_motion import GroundTracker, MapMemoryError, PatrolPath
from .mysekai_pages import MySekaiPages, PageWaitTimeout, SITES, field_hud
from .mysekai_patrol import PATROLS, MappedPatrol
from .mysekai_report import MATERIAL_NAMES, confirmed_items, patrol_progress, progress_text, write_route
from .mysekai_resources import WEATHER_MATERIALS, field_order
from .mysekai_vision import MENU_ENERGY_CENTER, energy, held_joystick
from .mysekai_visitors import VisitorPatrol
from .navigator import ENTRY_RESTART_AFTER
from .song_identity import write_image
from .uu_game_start import GAME, focused_app


MODES = ("daily", "talk", "record", "gather", "gather_reserve", "pickup")


def _finish_at_menu(mode, remaining):
    # 仅捡遗留物和寻找遗留唱片允许空体力继续行走。
    return (mode in ("daily", "gather") and remaining == 0) or (mode == "gather_reserve" and remaining <= 13)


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
        self.visitors = None
        self.menu_pending = self.exit_requested = False
        self.exit_energy = None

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

    def read_still(self):
        # 仅在松杆后重新请求截图。推杆期间等待重试会延长移动，仍由导航层立即松杆。
        return navigation_read(self.sample, check_stop=self.check, pause=self.pause, retry_log=self.log)

    def foreground(self):
        self.check()
        if focused_app(self.device.checked_shell("dumpsys window"))[0] != GAME:
            raise RuntimeError("日服游戏已离开前台，停止家园操作")
        self.check()

    def _dismiss_panel(self, panel, *, retry):
        kind, _, point = panel
        name = "地图" if kind == "map" else "家园菜单"
        method = "关闭按钮" if retry else "ESC"
        self.check()
        try:
            if retry:
                self.device.tap(*point)
            else:
                self.device.checked_back()
        except InterruptedError:
            raise
        except (OSError, RuntimeError) as error:
            self.check()
            self.log(f"{name}返回回执异常，重新检查画面（{error}）")
        self.event("panel_recovery", action=name, method=method)
        self.log(f"仍在{name}，已尝试{method}，等待场景恢复")
        self.pause(.65)

    def _center_stick(self):
        # 部分控制器重连后单独发 UP 没有游戏侧效果。只在固定原点完成一组按下和抬起，不发方向。
        self.check()
        try:
            self.device.joystick_down()
            self.pause(.1)
        finally:
            self.device.joystick_up()
        self.check()
        self.event("stick_reset", released=True)
        self.log("家园摇杆仍在，已在原点复位，等待画面确认")
        self.pause(.5)

    def wait(self, detect, label, *, timeout=15, stable=2, receipts=False, dismiss_panels=False,
             verify_stick=False):
        # 读取同一动作的两张独立截图。加载、遮罩和目标变化都不能复用上一帧的坐标。
        deadline = min(self.deadline, self.clock() + timeout)
        count, last = 0, None
        acknowledged = {}
        failures = 0
        panels = []
        last_panel = None
        last_stick = None
        reset = False
        while self.clock() < deadline:
            try:
                frame = self.sample()
            except InterruptedError:
                raise
            except (DeviceReadError, OSError):
                # 读失败后丢弃上一张证据，先取得两次新的观察，再考虑发送输入。
                self.check()
                failures += 1
                if failures >= 3:
                    raise
                count, last = 0, None
                last_panel = last_stick = None
                self.log(f"家园{label}截图失败，重新读取（{failures}/2）")
                self.pause(.25)
                continue
            failures = 0
            current = detect(frame) if frame is not None else None
            if verify_stick:
                # 只在接续现场或本次松杆回执成功后检查。等待中若内圈仍在移动，不抢方向，
                # 也不能把带摇杆的截图交给导航当成站定画面。
                stick = held_joystick(frame) if current and field_hud(frame) else None
                if stick:
                    count, last, last_panel = 0, None, None
                    if last_stick and math.dist(last_stick, stick) <= 4.:
                        if reset:
                            raise RuntimeError("家园摇杆复位后仍未消失，停止后续输入")
                        self.foreground()
                        if self.clock() >= deadline:
                            break
                        self._center_stick()
                        reset, last_stick = True, None
                    else:
                        last_stick = stick
                        self.pause(.28)
                    continue
                last_stick = None
            if dismiss_panels and len(panels) < 2:
                # 仅在明确等待可移动场景时处理。打开地图、读体力和挑选传送目标时不触发。
                panel = self.pages.return_panel(frame, self.site) if frame is not None and not current else None
                if panel and panel == last_panel:
                    self.foreground()
                    if self.clock() >= deadline:
                        break
                    self._dismiss_panel(panel, retry=panel in panels)
                    panels.append(panel)
                    count, last, last_panel = 0, None, None
                    continue
                last_panel = panel
            if receipts and not current and frame is not None and self.site != "garden":
                message = self.pages.reward_banner(frame)
                count_sent, when = acknowledged.get(message, (0, 0.))
                if message and (count_sent == 0 and len(acknowledged) < 4
                                or count_sent == 1 and self.clock() - when >= 1.6):
                    self.pause(.16)
                    fresh = self.read_still()
                    if fresh is not None and self.pages.reward_banner(fresh) == message:
                        self.foreground()
                        if self.clock() >= deadline:
                            break
                        self.navigation_input((243, 348), "收起获得提示")
                        acknowledged[message] = count_sent + 1, self.clock()
                        if count_sent:
                            self.event("reward_retry", text=message)
                            self.log("获得提示仍在，已复核并再次尝试收起")
                        else:
                            # 启动时挡住场景的提示来自上次行动。先收起再看地图，不给本轮记一份收获。
                            resumed = self.site is None
                            if not resumed and message.startswith("レコードを獲得しました"):
                                self.report["record_obtained"] = True
                            self.event("reward_resumed" if resumed else "reward", text=message)
                            self.evidence("reward-" + str(len(self.report["events"])), fresh[228:491])
                            self.log(("接续上次获得提示　" if resumed else "家园获得提示　") + message)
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
        raise PageWaitTimeout(f"家园画面未确认{label}")

    def navigation_input(self, point, label):
        # 只用于可重新观察的页面导航。采集、开箱等会消耗体力的操作仍须检查原始回执。
        self.check()
        try:
            self.device.tap(*point)
        except InterruptedError:
            raise
        except (OSError, RuntimeError) as error:
            self.check()
            self.event("navigation_input_error", action=label, error=str(error))
            self.log(f"家园{label}回执异常，重新确认页面（{error}）")

    def click(self, detect, label, *, timeout=8):
        point, _ = self.wait(detect, label, timeout=timeout)
        self.check()
        self.device.tap(*point)
        self.event("tap", action=label, point=point)
        self.pause(.4)

    def navigate(self, button, action, target, label, *, timeout, confirmed=None, destination=None, from_home=False):
        # 地图、菜单、传送及进出家园有明确的前后页面。只重试原页上经两张新帧重新确认的同一
        # 按钮。每次重试沿用原期限，不重放采集、开箱等操作。
        point = confirmed or self.wait(button, action, timeout=8)[0]
        self.navigation_input(point, action)
        self.event("tap", action=action, point=point)
        if destination:
            self.site = destination
        self.pause(1.2 if destination else .4)
        deadline = min(self.deadline, self.clock() + timeout)
        retry_after = self.clock() + 1.6

        def observe(frame):
            current = target(frame)
            if current:
                return "arrived", current
            if self.clock() >= retry_after and button(frame) == point:
                return "retry", point
            return None

        requests, restart_checked = 1, False
        while True:
            (state, value), frame = self.wait(observe, label, timeout=deadline-self.clock(),
                                             dismiss_panels=bool(destination))
            if state == "arrived":
                return value, frame
            if from_home and requests >= ENTRY_RESTART_AFTER and not restart_checked:
                restart_checked = True
                if self.login.navigator.restart_stalled_entry("home", deadline=self.deadline):
                    self.event("entry_restarted")
                    deadline = min(self.deadline, self.clock() + timeout)
                continue
            requests += 1
            self.navigation_input(value, action)
            self.event("navigation_retry", action=action, point=value)
            self.log(f"家园{action}没有切页，复核原按钮后第 {requests} 次尝试")
            self.pause(.6)
            retry_after = self.clock() + 1.6

    def close_panel(self, button, label):
        point, _ = self.wait(button, label, timeout=8)
        self.navigation_input(point, label)
        self.event("tap", action=label, point=point)
        self.pause(.4)
        self.wait(self.on_site, "可移动场景", dismiss_panels=True)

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
            if self.pages.talk_page(frame):
                return "talk"
            return None

        start, _ = self.wait(initial, "游戏主页、自宅、人物对话或家园野外", timeout=18,
                             dismiss_panels=True, receipts=True, verify_stick=True)
        if start == "home":
            # 进入家园和切换到其他活动可能发生在同一前台。提交前仍须能读到主页上的家园入口。
            fresh = self.read_still()
            if fresh is None or not self.pages.home(fresh):
                raise RuntimeError("主页上的家园入口已变化，停止进入")
            self.foreground()
            self.navigate(lambda f: (990, 649) if self.pages.home(f) else None, "进入 MySEKAI",
                          self.on_site, SITES["garden"].label, timeout=60, confirmed=(990, 649),
                          destination="garden", from_home=True)
            self.evidence("entry", fresh[605:690, 900:1100])
        elif start != "field":
            self.site = "garden"
        if start == "talk":
            self.log("发现上次未结束的家园对话，先处理当前页面")
            self.event("talk_resumed", action="继续上次家园对话")
            self.visitors = VisitorPatrol(self)
            self.visitors.finish_talk()
        if start == "field":
            self.site, _ = self.navigate(lambda f: (48, 48) if field_hud(f) else None, "核对家园位置",
                                         self.pages.current_site, "地图定位", timeout=7)
            self.close_panel(lambda f: self.pages.map_back(f, self.site), "收起家园地图")
        elif start != "home":
            self.wait(self.on_site, SITES[self.site].label, timeout=60, dismiss_panels=True)
        self.path = PatrolPath()
        self.visible_materials.clear()
        self.event("arrived")
        self.log(f"已进入 MySEKAI {SITES[self.site].label}")

    def menu_energy(self, *, leave=False):
        def read(frame):
            if self.pages.menu(frame):
                value = energy(frame, MENU_ENERGY_CENTER)
                if value is not None:
                    return (round(value * 100),)
            return None

        self.menu_pending = True
        (percent,), _ = self.navigate(lambda f: (1232, 48) if self.on_site(f) else None, "打开家园菜单",
                                      read, "体力环", timeout=7)
        self.menu_pending = False
        self.report["energy_percent"] = percent
        self.event("energy", energy_percent=percent)
        self.log(f"家园体力环约剩余 {percent}%")
        if not leave and _finish_at_menu(self.report.get("mode"), percent):
            self.exit_energy = percent
        elif not leave:
            self.close_panel(self.pages.close_menu, "关闭家园菜单")
        return percent

    def leave(self):
        # 起步或采集后复核已达停止条件，沿用仍打开的菜单。退出按钮和游戏主页仍由新帧确认。
        remaining = self.exit_energy if self.exit_energy is not None else self.menu_energy(leave=True)
        self.exit_energy = None
        self.report["energy_depleted"] = remaining == 0
        self.exit_from_menu()

    def exit_from_menu(self, confirmed=None):
        self.exit_requested = True
        self.navigate(self.pages.exit_home, "返回游戏主页", self.pages.home, "游戏主页", timeout=60,
                      confirmed=confirmed)
        self.report["home_confirmed"] = True
        self.event("home")
        self.log("已从 MySEKAI 返回游戏主页")

    def recover_wait_timeout(self):
        # 只在已确认的家园场景或有完整主页按钮的菜单收尾。菜单未打开、返回未生效时，
        # 不得重新分配原导航已用尽的请求次数。用户停止、松杆异常不进入这个分支。
        def location(frame):
            if self.pages.home(frame):
                return "home", None
            if self.site not in SITES or self.exit_requested:
                return None
            button = self.pages.exit_home(frame)
            if button:
                return "menu", button
            if not self.menu_pending and self.on_site(frame) and held_joystick(frame) is None:
                return "scene", (1232, 48)
            return None

        self.check()
        if self.last_frame is None or not self.pages.check_safe(self.last_frame):
            return False
        source = location(self.last_frame)
        if not source:
            return False
        if source[0] != "home":
            self.log("等待家园页面超时，复核能否安全退出，不再重复采集或开箱")
        for _ in range(2):
            self.pause(.2)
            frame = self.read_still()
            if frame is None or location(frame) != source:
                return False
            self.foreground()
        page, point = source
        if page == "home":
            self.report["home_confirmed"] = True
            self.event("home", after_timeout=True)
            return True
        self.event("return_recovery", source=page, deferred=True)
        if page == "scene":
            self.navigation_input(point, "打开家园菜单")
            self.pause(.4)
            point, _ = self.wait(self.pages.exit_home, "家园菜单的主页按钮", timeout=7)
        self.exit_from_menu(confirmed=point)
        return True

    def find_visitors(self):
        patrol = self.visitors or VisitorPatrol(self)
        chats = self.report.setdefault("dialogues", [])
        while len(chats) < 5 and patrol.seek():
            patrol.finish_talk()
        names = self.report.setdefault("dialogue_speakers", [])
        self.log(f"自宅巡路完成，共 {len(chats)} 段对话，确认 {len(names)} 个不同姓名")

    def open_map(self):
        location, frame = self.navigate(lambda f: (48, 48) if self.on_site(f) else None, "打开家园地图",
                                        self.pages.current_site, "地图定位", timeout=7)
        if location != self.site:
            raise RuntimeError("家园地图的当前位置与计划不符")
        weather = self.pages.weather(frame)
        if weather and self.report.get("weather") != weather:
            self.report["weather"] = weather
            self.event("weather", name=weather)
            material = WEATHER_MATERIALS.get(weather)
            if material and self.report.get("mode") in ("daily", "gather", "gather_reserve"):
                self.log(f"家园天气为{weather}，优先寻找可能掉落{MATERIAL_NAMES[material]}的发光堆")
            else:
                self.log(f"家园天气为{weather}，按地物轮廓寻路")

    def travel(self, destination):
        if destination == self.site:
            return
        site = SITES[destination]
        self.open_map()
        origin = self.site
        self.navigate(lambda f: self.pages.destination(f, destination)
                      if self.pages.current_site(f) == origin else None, "传送到" + site.label,
                      self.on_site, site.label, timeout=45, destination=destination)
        # 野外各区域有相同的界面。传送后重新核对 HERE 位置，不以加载结束作为到达证明。
        self.open_map()
        self.close_panel(lambda f: self.pages.map_back(f, self.site), "收起家园地图")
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
            frame = self.read_still()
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
        _, after = self.wait(self.on_site, "移动结束", timeout=14, receipts=True, verify_stick=True)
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
        pickup_only = False
        if mode != "talk":
            remaining = self.menu_energy()
            if _finish_at_menu(mode, remaining):
                self.log("家园体力已空，本次不再采集" if not remaining else "已为下一次开箱预留少量家园体力")
                self.report["field_actions"] = 0
                return
            if not remaining and mode == "record":
                self.log("家园体力已空，前往车站只检查遗留掉落，不开箱")
                pickup_only = True
        if mode in ("daily", "record"):
            if self.site == "ruins":
                self.travel("garden")
            self.travel("ruins")
            station = RuinsRoute(self, harvest)
            prepared = station.prepare()
            if prepared and mode == "daily" and self.report["energy_percent"] > 4:
                self.report["blueprint_chest_action"] = try_blueprint_box(self, harvest)
                harvest.verify_energy()
            opened = prepared and station.find(pickup_only=pickup_only)
            self.report["ruins_chest_action"] = opened
            if mode == "daily":
                harvest.verify_energy()
            if self.report.get("record_recovered"):
                self.log("已确认拾取遗迹白箱旁的遗留唱片")
            elif not opened:
                self.log("未确认可开启的遗迹白箱，已跳过")
        if mode in ("daily", "gather", "gather_reserve", "pickup"):
            if not self.report.get("weather") and not harvest.end_search:
                self.open_map()
                self.close_panel(lambda f: self.pages.map_back(f, self.site), "收起家园地图")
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
        # 站台遗留唱片可以直接拾取。没有获得提示，不能把跳过、回主页或靠近光圈计作成功。
        if mode == "record" and self.report.get("record_recovered") and self.report.get("record_obtained"):
            return None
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
        self.visitors = None
        self.last_frame = None
        self.menu_pending = self.exit_requested = False
        self.exit_energy = None
        self.visible_materials.clear()
        self.directory = self.report_root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
        make_directory(self.directory, parents=True)
        self.report = {"schema_version": 1, "task": "mysekai", "mode": mode, "completed": False,
                       "events": [], "started_at": datetime.now().astimezone().isoformat()}
        try:
            self.check()
            self.report["login"] = self.login.run()
            try:
                self.enter()
                self.patrol(mode)
                self.leave()
                issue = self.outcome(mode)
            except PageWaitTimeout as error:
                if not self.recover_wait_timeout():
                    raise
                issue = str(error)
            except MapMemoryError as error:
                # 分块计算也无法定位时不再重走或重采。必须经过松杆、前台和新场景复核才能退出家园。
                self.check()
                if self.site not in SITES:
                    raise
                issue = str(error)
                self.log(f"家园{issue}，尝试安全回到游戏主页")
                self.wait(self.on_site, "定位异常后的家园场景", timeout=8, receipts=True, dismiss_panels=True)
                self.leave()
            self.check()
            if issue:
                self.report["error"] = issue
                if self.report.get("home_confirmed"):
                    self.report["skipped"] = True
                    self.log(f"{issue}，已返回主页，跳过未确认目标并继续后续任务")
                else:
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
            progress = patrol_progress(self.report["events"], PATROLS)
            if progress:
                self.report["patrol_progress"] = progress
                if not self.login.stop_requested():
                    self.log(progress_text(progress))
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
