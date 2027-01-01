from __future__ import annotations

from dataclasses import dataclass
import math

from .mysekai_atlas import OVERHEAD
from .mysekai_drops import loose_drops, overhead_drops
from .mysekai_resources import (WEATHER_MATERIALS, cottons, luminous_plants, overhead_barrels,
                                overhead_rings, overhead_spots, toolboxes)
from .mysekai_vision import hand_button


@dataclass(frozen=True)
class Supply:
    name: str
    point: tuple[float, float]
    score: float

    def distance(self, pose):
        return math.hypot(*pose.local(*self.point))


# 满月、彩虹的实测收获和雨夜仍在的零件堆。位置仅给本帧看见的光环排序，
# 不据此生成目标、推断到账，未采样的地点保留为一般发光地面。
_WEATHER_SPOTS = {
    "meadow": ((-1940, 990), (846, -136), (1113, 1551)),
    "ruins": ((-965, -383), (1890, 76)),
}
_PARTS_SPOTS = {
    "meadow": ((272, -698), (177, 1992)),
    "ruins": ((-85, 300), (-777, -975), (-594, -1359), (-283, -1270),
              (-83, -1066), (210, -1368), (1197, 191), (1595, 192)),
}


def ground_kind(site, point, weather):
    if weather in WEATHER_MATERIALS:
        if site == "flowers" or any(math.dist(point, p) < 65. for p in _WEATHER_SPOTS.get(site, ())):
            return "天气素材堆候选"
        if any(math.dist(point, p) < 65. for p in _PARTS_SPOTS.get(site, ())):
            return "零件堆候选"
    return "发光地面"


def scan_supplies(frame, pose, site, weather=None, *, loose_only=False):
    for t in loose_drops(frame):
        yield Supply("遗留掉落", pose.project(t.x, t.y, OVERHEAD), t.score)
    if loose_only:
        return
    spots = overhead_spots(frame, sunset=site == "ruins" and weather == "夕焼け")
    for t in spots:
        point = pose.project(t.x, t.y, OVERHEAD)
        yield Supply(ground_kind(site, point, weather), point, t.score)
    if site in ("meadow", "flowers"):
        # 同一处同时看到花团和花瓣堆光环时按堆处理。花田雨夜的绣球也有白棉的轮廓，
        # 只在原野补采普通棉花，花田保留发光植物、素材堆及已掉落物。
        rare = [t for t in luminous_plants(frame)
                if all(math.hypot(t.x-s.x, t.y-s.y) > 72. for s in spots)]
        for t in rare:
            yield Supply("发光植株", pose.project(t.x, t.y, OVERHEAD), t.score)
        if site == "flowers":
            return
        for t in cottons(frame):
            if all(math.hypot(t.x-h.x, t.y-h.y) > 72. for h in rare+spots):
                yield Supply("棉花", pose.project(t.x, t.y, OVERHEAD), t.score)
    sources = [("工具箱", toolboxes)]
    if site == "beach":
        sources.append(("漂流桶", overhead_barrels))
    if site == "ruins":
        sources.append(("音色波纹", overhead_rings))
    for name, detector in sources:
        for t in detector(frame):
            yield Supply(name, pose.project(t.x, t.y, OVERHEAD), t.score)


PRIORITY = {"遗留掉落": 0, "漂流桶": 0, "发光植株": 0, "音色波纹": 0,
            "天气素材堆候选": .5, "发光地面": 1, "零件堆候选": 1.5, "工具箱": 2, "棉花": 3}
COST = {"天气素材堆候选": 5, "发光地面": 5, "零件堆候选": 5, "漂流桶": 5, "音色波纹": 10}


def supply_priority(report, name):
    # 百分比只用于选路，实际体力一律读界面。体力环存在约 1% 的取样误差，临界时允许走近核实。
    priority = PRIORITY[name]
    if name == "遗留掉落":
        return priority
    if report.get("mode") == "pickup":
        return math.inf
    if name == "漂流桶" and report.get("weather") in WEATHER_MATERIALS:
        priority = 1.5
    remaining = report.get("energy_percent")
    if type(remaining) is not int:
        return priority
    reserve = 10 if report.get("mode") == "gather_reserve" else 0
    budget = remaining - reserve
    if COST.get(name, 2) > budget + 1:
        return math.inf
    # 奇数余量至少留给一次 5% 的光环，其余可由 2% 的植物或工具箱补齐。
    # 优先级始终低于四叶草、木桶和音色，不为凑整放弃这些目标。
    if name == "发光地面" and budget in (5, 7, 9, 11, 13) and report.get("weather") not in WEATHER_MATERIALS:
        return .25
    return priority


def settled_drops(*frames, include_loose=False):
    # 角色停稳后光球仍会旋转。复用读物品名称时已有的截图，容许其中一次光环被挡住。
    earlier, confirmed = [], []
    for index, frame in enumerate(frames):
        if frame is None or any(frame is prior for prior in frames[:index]):
            continue
        current = overhead_drops(frame)
        if include_loose:
            current = current + loose_drops(frame)
        for t in current:
            if (any(math.hypot(t.x-p.x, t.y-p.y) < 26 for p in earlier)
                    and all(math.hypot(t.x-p.x, t.y-p.y) > 55 for p in confirmed)):
                confirmed.append(t)
        earlier.extend(current)
    return confirmed


class Sightings:
    """在地面坐标下比较移动中的连续观察，不以同一屏幕位置代替同一个目标。"""

    def __init__(self, site):
        self.site = site
        self.previous = []
        self.pending = []
        self.skipped = []
        self.retried = []
        self.confirmed = {}
        self.tick = 0

    def new_visit(self):
        # 上次留下的坐标只能用于规划路线。传送或刷新后，要重新看到物品才可以靠近并交互。
        self.previous.clear()
        self.confirmed.clear()

    def recent(self, supply):
        seen = self.confirmed.get(supply)
        return seen is not None and self.tick - seen <= 3

    def skip(self, point, *, loose=False):
        # 摘下植株后，材料可能正好落在原地。采过的植株与捡过的光球分别去重。
        def keep(s):
            return (s.name == "遗留掉落") != loose or math.dist(point, s.point) > 90.

        self.skipped.append((point, loose))
        self.pending = [s for s in self.pending if keep(s)]
        self.confirmed = {s: n for s, n in self.confirmed.items() if keep(s)}

    def forget_drop(self, point):
        # 同一次拾取经过的相邻旧位置不再作为回访目标。没捡到时，新观察仍能让它重新入队。
        for item in self.pending[:]:
            if item.name == "遗留掉落" and math.dist(point, item.point) < 60.:
                self.pending.remove(item)
                self.confirmed.pop(item, None)

    def defer_approach(self, item):
        # 只在尚未发出徒手请求时撤销本次占位。音色和地面掉落可能走近就触发，
        # 不纳入这个分支。旧位置只能用于规划，须再看见两次才允许重新靠近。
        if item.name in ("音色波纹", "遗留掉落") or any(math.dist(p, item.point) <= 90. for p in self.retried):
            return False
        self.retried.append(item.point)
        self.skipped.remove((item.point, False))
        self.previous.clear()
        self.pending.append(item)
        return True

    def observe(self, frame, pose, weather=None, *, loose_only=False):
        self.tick += 1
        discovered = []
        seen = list(scan_supplies(frame, pose, self.site, weather, loose_only=loose_only))
        for s in seen:
            if not any(p.name == s.name and math.dist(p.point, s.point) < 42. for p in self.previous):
                continue
            loose = s.name == "遗留掉落"
            if any(is_drop == loose and math.dist(p, s.point) < 90. for p, is_drop in self.skipped):
                continue
            duplicate = next((i for i, p in enumerate(self.pending)
                              if (p.name == "遗留掉落") == loose and math.dist(p.point, s.point) < 80.), None)
            if duplicate is None:
                self.pending.append(s)
                self.confirmed[s] = self.tick
                discovered.append(s)
            else:
                old = self.pending[duplicate]
                if not self.recent(old) or (PRIORITY[s.name], -s.score) < (PRIORITY[old.name], -old.score):
                    self.confirmed.pop(old, None)
                    self.pending[duplicate] = s
                    self.confirmed[s] = self.tick
                    if PRIORITY[s.name] < PRIORITY[old.name]:
                        discovered.append(s)
                elif old.name == s.name:
                    self.confirmed[old] = self.tick
        self.previous = seen
        return discovered


class FieldSupplies:
    def __init__(self, task, navigator, harvest):
        self.task, self.nav, self.harvest = task, navigator, harvest
        self.sightings = Sightings(task.site)

    def watch(self, frame, pose):
        new = self.sightings.observe(frame, pose, self.task.report.get("weather"),
                                     loose_only=self.task.report.get("mode") == "pickup")
        for item in new:
            self.task.event("observed", deferred=True, resource=item.name, point=list(map(round, item.point)))

    def near(self, priority=3):
        def rank(s):
            return supply_priority(self.task.report, s.name)

        return sorted((s for s in self.sightings.pending if self.sightings.recent(s)
                       and rank(s) <= priority and s.distance(self.nav.pose) < 530.),
                      key=lambda s: (rank(s), s.distance(self.nav.pose)))

    def scan(self, *, after_move=False):
        task = self.task
        # 刚定位或松开摇杆时，导航已等待两帧并用最后一帧完成配准。只在原图仍在时复用这对观察。
        # 采集前的 scan 不走此分支，手掌按钮和场景仍需另外复查。
        if (after_move and task.last_frame is not None and task.previous_frame is not None
                and task.previous_frame is not task.last_frame and self.nav.tracker.last_frame is task.last_frame):
            task.check()
            frame = task.last_frame
        else:
            _, frame = task.wait(task.on_site, "俯拍采集点", timeout=6)
            if not self.nav.tracker.update(frame, 100., settle=True):
                return False
        self.watch(task.previous_frame, self.nav.pose)
        self.watch(frame, self.nav.pose)
        # 沿途可能直接穿过物品。只复用站定时的两帧，及时清掉上一批已消失的同名提示。
        task.note_materials(sample_more=False)
        return True

    def collect(self, supply):
        task, nav, harvest = self.task, self.nav, self.harvest
        if task.report.get("mode") == "pickup" and supply.name != "遗留掉落":
            return "skip"
        if harvest.end_search or supply not in self.near():
            return "skip"
        self.sightings.skip(supply.point, loose=supply.name == "遗留掉落")
        task.event("sighting", resource=supply.name, point=list(map(round, supply.point)),
                   pose=nav.pose.data(), score=round(supply.score, 3))
        if supply.name == "遗留掉落":
            # 已散落的物品只需靠近。附近即使同时有徒手按钮，也不能把拾取变成新的采集。
            result = self.pickup(supply)
            if result == "receipt":
                for other in self.near(0):
                    if other.name == "遗留掉落" and math.dist(supply.point, other.point) < 207.:
                        self.sightings.forget_drop(other.point)
            return result

        def interrupted(reason):
            if self.sightings.defer_approach(supply):
                task.event("approach_deferred", resource=supply.name, point=list(map(round, supply.point)),
                           reason=reason)
                task.log(f"尚未采集{supply.name}，重新定位后将复查一次")
            return reason

        for attempt in range(3):
            if not self.scan():
                return interrupted("lost")
            distance = supply.distance(nav.pose)
            if supply.name == "音色波纹" and distance <= 81. and not hand_button(task.last_frame):
                return self.pickup(supply) if harvest.wait_in_ring() else "skip"
            # 人物会挡住脚下的物品，走近后沿用之前经两帧确认的地面位置，同时必须有徒手按钮。
            # 同一丛中相邻两株只隔约 140 个地面单位。进入目标近侧后才允许用手，避免摘到旁边的普通植株。
            reach = 65. if supply.name in ("发光植株", "棉花") else 149.
            if distance <= reach and hand_button(task.previous_frame) and hand_button(task.last_frame):
                task.evidence(f"gather-{harvest.actions+1}-near")
                harvest.interact(hand_button, "徒手采集" + supply.name)
                return self.pickup(supply)
            if distance < 32. or distance > 580. or attempt == 2:
                break
            result = nav.travel([supply.point], radius=37., seconds=2.7)
            if result in ("lost", "blocked"):
                return interrupted(result)
        task.event("missed", resource=supply.name, pose=nav.pose.data())
        if (distance <= 85. and supply.name in ("工具箱", "棉花", "发光植株")
                and not hand_button(task.last_frame) and not hand_button(task.previous_frame)):
            harvest.missing_hand(supply.point)
        return "skip"

    def pickup(self, supply, *, chest=False):
        task, nav = self.task, self.nav
        before = len(task.report["events"])
        loose = supply.name == "遗留掉落"
        label = f"loose-{before}" if loose else f"gather-{self.harvest.actions}"
        task.pause(.4)
        for attempt in range(4):
            task.wait(task.on_site, "俯拍拾取", timeout=10, receipts=True)
            first = task.previous_frame
            task.note_materials(settle=True)
            if not task.on_site(task.last_frame):
                task.wait(task.on_site, "拾取结果", timeout=8, receipts=True)
                first = None
            if not nav.tracker.update(task.last_frame, 125., settle=True):
                return "lost"
            task.evidence(f"{label}-pickup-{attempt}")
            if attempt == 3:
                break
            visible = settled_drops(first, task.previous_frame, task.last_frame, include_loose=loose)
            points = [nav.pose.project(t.x, t.y, OVERHEAD) for t in visible]
            points = [p for p in points if math.dist(p, supply.point) < (345 if chest else 254)]
            if points:
                # 两件相近掉落通常走到中间就能一起收取。间隔较大的分次走近，避免卡在中点。
                closest = min(points, key=lambda p: math.hypot(*nav.pose.local(*p)))
                group = [p for p in points if math.dist(p, closest) < 207.]
                goal = tuple(sum(p[i] for p in group)/len(group) for i in (0, 1))
                # 贴在一起的物品可能分两次弹出提示。先走到中间，再确认场上是否仍有光环。
                if math.hypot(*nav.pose.local(*goal)) < 34.:
                    goal = max(group, key=lambda p: math.hypot(*nav.pose.local(*p)))
                for point in group:
                    self.sightings.forget_drop(point)
            elif attempt == 0 and not loose and not any(
                    e["kind"] in ("material", "reward") for e in task.report["events"][before:]):
                goal = supply.point
            else:
                break
            if math.hypot(*nav.pose.local(*goal)) < 34:
                break
            task.event("pickup_pass", point=list(map(round, goal)), pose=nav.pose.data(), sighted=bool(points))
            result = nav.travel([goal], radius=33., seconds=2., picking_up=True)
            if result in ("lost", "blocked"):
                return result
        confirmed = any(e["kind"] in ("material", "reward") for e in task.report["events"][before:])
        return "receipt" if confirmed else "unconfirmed"
