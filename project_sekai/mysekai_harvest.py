from __future__ import annotations

import math

from .mysekai_pages import SITES
from .mysekai_drops import drops
from .mysekai_vision import Target, beams, energy


def stable_targets(first, second, detector=beams):
    previous = tuple(detector(first))
    return [t for t in detector(second)
            if any(math.hypot(t.x - p.x, t.y - p.y) < 26 for p in previous)]


def projected(target, motion):
    if motion is None or target is None:
        return None
    x, y = motion.project(target.x, target.y)
    return Target(round(x), round(y), target.score)


class Harvest:
    def __init__(self, run):
        self.run = run
        self.empty = False
        self.actions = 0
        self.no_hand_at = []
        self.no_usable_energy = False
        self.pending_energy = None

    @property
    def end_search(self):
        # 普通采集默认用到没有体力为止。下次还要开箱时，可以显式保留约一格。
        return self.empty or self.no_usable_energy or (
            self.run.report.get("mode") == "gather_reserve" and self.run.report.get("energy_percent", 100) <= 13)

    def missing_hand(self, point):
        task = self.run
        if self.end_search or task.report.get("energy_percent", 100) > 2:
            return
        # 最后一小段闪电环仍可能显示 1%。只在两个不同位置站定且始终没有徒手按钮后复核菜单。
        if any(site == task.site and math.dist(point, prior) < 120. for site, prior in self.no_hand_at):
            return
        self.no_hand_at.append((task.site, point))
        if len(self.no_hand_at) < 2:
            return
        self.no_hand_at.clear()
        remaining = task.menu_energy()
        self.empty = remaining == 0
        if 0 < remaining <= 2:
            self.no_usable_energy = True
            task.event("low_energy_stop", energy_percent=remaining)
            task.log(f"菜单体力约 {remaining}%，两个采集点都没有徒手按钮，结束采集")

    def _finished(self, action, levels):
        task = self.run
        self.actions += 1
        self.no_hand_at.clear()
        remaining = round(100 * min(levels))
        self.empty = remaining == 0
        previous = task.report.get("energy_percent")
        reserve = task.report.get("mode") == "gather_reserve"
        # 体力环淡出时闪电仍可能清晰，彩色圆环却已消失。先等掉落和横幅处理完，
        # 再用菜单复核会结束巡路的低读数或突降，避免打断正在出现的拾取提示。
        check = self.empty or (reserve and remaining <= 13) or (previous is not None and previous-remaining >= 20)
        self.pending_energy = remaining if check else None
        task.report["energy_percent"] = remaining
        # 拾取时还可能被横幅挡住，先把已经确认完成的动作随事件一同保存。
        task.report["field_actions"] = self.actions
        task.event("action_finished", action=action, energy_percent=remaining, energy_check_pending=check)
        task.log(f"{SITES[task.site].label}已完成{action}，体力环估计剩余 {remaining}%"
                 + ("，拾取后复核菜单" if check else ""))

    def verify_energy(self):
        if self.pending_energy is None:
            return
        task = self.run
        task.wait(task.on_site, "复核体力前的可移动场景", timeout=8, receipts=True, dismiss_panels=True)
        remaining = task.menu_energy()
        self.empty = remaining == 0
        task.event("energy_checked", estimate=self.pending_energy, energy_percent=remaining)
        if remaining != self.pending_energy:
            task.log(f"家园体力已按菜单从估计的 {self.pending_energy}% 更正为 {remaining}%")
        self.pending_energy = None

    def interact(self, button, action):
        task = self.run
        if task.report.get("mode") == "pickup":
            raise RuntimeError("仅拾取遗留物时禁止采集或开箱")

        def ready(frame):
            if task.on_site(frame) and energy(frame) is None:
                return button(frame)
            return None

        task.click(ready, action, timeout=4)
        # 在体力环出现、动作结束并返回野外前都不再点击。不能把已派发输入当成成功。
        end = task.clock() + 9
        levels = []
        clear = 0
        while task.clock() < end:
            frame = task.read_still()
            if frame is not None and task.on_site(frame):
                level = energy(frame)
                if level is not None:
                    levels.append(level)
                clear = clear + 1 if level is None and not button(frame) else 0
                if clear >= 2 and levels:
                    task.foreground()
                    self._finished(action, levels)
                    return frame
            else:
                clear = 0
            task.pause(.16)
        raise RuntimeError(f"{action}结果未确认，保留当前页面，不重试或补充体力")

    def wait_in_ring(self):
        task = self.run
        if task.report.get("mode") == "pickup":
            raise RuntimeError("仅拾取遗留物时不采集音色")
        # 可能在到达圈心的瞬间就出现闪电环。只观察本次停下后的画面，不补点其他操作。
        end = task.clock()+7.
        levels = []
        while task.clock() < end:
            frame = task.read_still()
            if frame is None or not task.on_site(frame):
                break
            value = energy(frame)
            if value is not None:
                levels.append(value)
            elif levels:
                task.wait(task.on_site, "音色采集结束", timeout=5)
                self._finished("等候音色波纹", levels)
                return True
            task.pause(.25)
        task.event("tone_unconfirmed")
        return False


    def pickup(self, target, *, chest=False):
        # 箱子和采集点本身不保证物品已收取。向掉落的光圈走过去，不点场景或追加交互。
        task = self.run
        before = len(task.report["events"])
        task.pause(.42)
        task.wait(task.on_site, "等待掉落物", timeout=10, receipts=True)
        if any(e["kind"] == "reward" for e in task.report["events"][before:]):
            return
        if not chest and task.note_materials(settle=True):
            return
        for attempt in range(4 if chest else 2):
            detector = lambda f: drops(f, broad=chest)
            visible = stable_targets(task.previous_frame, task.last_frame, detector)
            if chest and not visible:
                # 只在松杆站定后为闪烁的光环再留一个观测窗口。奖励已弹出就不再靠近原位置。
                first = task.last_frame
                task.pause(.29)
                _, fresh = task.wait(task.on_site, "复核箱旁掉落", timeout=4, receipts=True)
                if any(e["kind"] == "reward" for e in task.report["events"][before:]):
                    return
                visible = stable_targets(first, fresh, detector)
            if visible:
                point = visible[0]
            elif attempt == 0 and target and target.distance < (225 if chest else 190):
                point = target
            else:
                break
            dx, dy = point.x - 640, (point.y - 417) * 1.42
            if math.hypot(dx, dy) < 23:
                if chest or attempt:
                    break
                # 掉落被帽子遮住时，向一侧轻挪一步以触发拾取。
                dx, dy = 59., -12.
            task.event("pickup_pass", x=point.x, y=point.y, sighted=bool(visible))
            before = len(task.report["events"])
            task.move(*task.path.steer(dx, dy, maximum=970))
            if chest:
                task.evidence(f"ruins-pickup-{attempt + 1}")
            else:
                task.evidence(f"gather-{self.actions}-pickup")
            if any(e["kind"] in ("reward", "material") for e in task.report["events"][before:]):
                break
            if not chest and task.note_materials(settle=True):
                break
