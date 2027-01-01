from __future__ import annotations

import math
from pathlib import Path

from .mysekai_atlas import OVERHEAD, Pose, TerrainAtlas, wrap
from .mysekai_navigation import FieldNavigator
from .mysekai_pages import SITES
from .mysekai_resources import RAIN, outside_controls, toolboxes
from .mysekai_routes import TerrainGraph, retreat_point, short_retreat
from .mysekai_supplies import FieldSupplies, supply_priority


MAPS = Path(__file__).resolve().parents[1]/"resource"/"mysekai"

# 巡查区域的途经点。实际方向由落地视角和实测路网决定，随机采集物不存进固定地图。
PATROLS = {
    # 东侧矿石会同时封住两条相邻直线。由南岸进入东南角，西岸只走到河弯，
    # 不穿过河边的灌木去找另一侧的旧观察点。
    "meadow": ((-1604, 553), (-2500, 717), (-1569, -363), (-1176, -227), (-735, -1363),
               (526, -994), (1234, -718), (1675, 107), (1350, -421), (42, -40), (308, 1046),
               (-843, 2046), (-1208, 1690), (634, 1945), (1504, 1171), (1922, 873), (2193, 1287)),
    # 先穿过南岸花丛，再沿外圈去北岛。仅走外圈时，摇杆和角色会挡住内侧的掉落。
    "flowers": ((-790, 896), (194, 1287), (-991, 836), (-1946, 487), (-1677, 1629), (-812, 2315),
                (686, 2178), (2424, 1819), (2078, 923), (992, 1166), (154, 516), (-60, -349),
                (114, -1578), (1490, -2059), (369, -2917), (-810, -3047), (-754, -2336)),
    # 北侧沙滩有两条通道。高差附近不从一端直接跨到另一端。
    "beach": ((1334, -943), (2399, -746), (2595, 691), (1663, 1642), (171, 1746), (87, 1007),
              (-961, 1537), (-1904, 877), (-1568, 96), (-2188, -999), (-1794, -2148), (-1146, -2700),
              (-293, -1490), (47, -274), (171, -1389), (249, -2512)),
    # 西边两处废料堆在路网外侧。沿原路在最靠西的弯道停步，避开摇杆遮挡。
    "ruins": ((-1383, 700), (-1508, 108), (-1340, -498), (-196, -1320), (962, -749), (468, 330),
              (1158, 446), (1602, -584)),
}


def survey_goals(site, report):
    route = PATROLS[site]
    if report.get("mode") != "pickup" and report.get("weather") in RAIN:
        # 实机见过虹光植株的是原野东南角、花田北岛。先看这两段，未确认收获再走余下路段。
        start = {"meadow": 10, "flowers": 11}.get(site, 0)
        return route[start:] + route[:start]
    return route


# 同一路线在不同朝向下的可见范围差别很大，按路网、摇杆和人物遮挡择取几组观察方向。
# 角度相对于各自的地图原点，不能直接当成屏幕拖动的角度。
SURVEY_HEADINGS = {
    "meadow": (58., -74.),
    "flowers": (64., 120., -74.),
    "beach": (38., 126., -176., -58.),
    "ruins": (-155., -12.),
}


def overhead_camera(task):
    if task.site not in PATROLS:
        raise RuntimeError("只在已确认的野外区域调整镜头")
    # 传送可能保留上次的俯仰角。沿右侧空白区拖到俯拍上限，保留水平方向供地图配准。
    for _ in range(2):
        task.wait(task.on_site, "调整俯拍视角", timeout=6)
        task.check()
        task.device.checked_swipe(872, 118, 872, 414, 455)
        task.pause(.37)


def survey_camera(task, nav):
    """在已确认的传送点调整左右视角，每次都用底图重新测朝向。"""
    site, origin = task.site, nav.pose
    if (site not in SURVEY_HEADINGS or site != nav.tracker.atlas.site
            or nav.tracker.camera.projection != OVERHEAD or origin is None):
        return False
    if math.hypot(origin.x, origin.y) > 94. or nav.tracker.support < 42:
        return True
    target = min(SURVEY_HEADINGS[site], key=lambda angle: abs(wrap(angle-origin.yaw)))

    def turn(dx):
        task.wait(task.on_site, "确认野外转向位置", timeout=5)
        task.foreground()
        task.check()
        x = 429 if dx > 0 else 1039
        task.device.checked_swipe(x, 201, x+dx, 201, round(220+abs(dx)*.48))
        task.pause(.48)
        return nav.locate(landing=True)

    for _ in range(2):
        before = nav.pose
        delta = wrap(target-before.yaw)
        if abs(delta) <= 10.:
            break
        # 实测转动会有几度差异。推算的角度只用于选拖动长度，不直接写入导航位置。
        dx = max(-610, min(610, round(delta/.072)))
        after = turn(dx)
        if after is None or origin.distance(after) > 55.:
            # 只动过视角，仍在同一传送点。逆向拖回一次，不能沿用转动前的坐标出发。
            after = turn(-dx)
            if after is None or origin.distance(after) > 55.:
                return False
            task.event("survey_view", target=target, pose=after.data(), restored=True)
            break
        task.event("survey_view", target=target, pose=after.data(), restored=False)
        if abs(wrap(target-after.yaw)) > abs(delta)-5.:
            break
    return True


def batch_points(points, limit=1830.):
    selected = []
    distance = 0.
    for point in points[1:]:
        previous = selected[-1] if selected else points[0]
        length = math.dist(previous, point)
        if distance + length > limit:
            # 落点在路口旁时，第一点可能只隔两三像素。必须把后面的长路段也纳入本次移动，
            # 否则会反复得到“已经抵达起点”，实际没有推过摇杆。
            if distance < min(180., limit):
                ratio = (limit-distance)/length
                selected.append(tuple(a+(b-a)*ratio for a, b in zip(previous, point)))
            break
        selected.append(point)
        distance += length
    return selected


def clear_sight(point, position, yaw):
    # 只用来挑观测位置。留出摇杆、人物、互动按钮及停步误差，实际采集仍需现场两帧确认。
    if math.dist(point, position) >= 465.:
        return False
    x, y = Pose(*position, yaw).screen(*point, projection=OVERHEAD)
    return (85 < x < 1146 and 81 < y < 634 and outside_controls(x, y)
            and not (x > 902 and y > 340 or x < 474 and y > 325 or 510 < x < 775 and 196 < y < 485))


def revisit_stops(graph, pose, goal, point, *, forbidden=()):
    # 最近的道路节点可能正好把物品挡在人物背后。只从原来就会经过的最后一段路中选择提前停步点。
    # 遇到急弯或隔岸的物品不截断路径。如果提前看不到物品，仍沿原路线到终点复查一次。
    origin = pose.x, pose.y
    if math.dist(origin, goal) < 200. or clear_sight(point, goal, pose.yaw):
        return (goal,)
    options = []
    for distance, stop in graph.approach_nodes(origin, goal, forbidden=forbidden):
        if distance > 395.:
            break
        if distance < 115. or math.dist(origin, stop) < 154. or not clear_sight(point, stop, pose.yaw):
            continue
        direct = math.dist(point, stop)
        if direct + 142. <= distance + math.dist(goal, point):
            continue
        x, y = stop
        visible = sum(clear_sight(point, (x+dx, y+dy), pose.yaw)
                      for dx, dy in ((65., 0.), (-65., 0.), (0., 65.), (0., -65.)))
        if visible >= 2:
            options.append((visible, -abs(direct-253.), stop))
    return (max(options)[2], goal) if options else (goal,)


class MappedPatrol:
    """以实走的道路连接观察点。先找高价值物品，再回访途中记下的普通徒手采集点。"""

    def __init__(self, task, harvest, *, directory=MAPS):
        self.task, self.harvest = task, harvest
        self.directory = directory
        self.nav = self.graph = self.supplies = None
        self.history = {}
        self.unfinished = {}
        self.priority = 1
        self.forbidden = set()
        self.blocked_roads = {}
        self.obstructions = {}
        self.boxes = []

    def ready(self):
        return (not self.harvest.end_search and self.harvest.actions < 55
                and self.task.clock() < self.task.deadline-95.)

    @property
    def position(self):
        return self.nav.pose.x, self.nav.pose.y

    def enter(self, site):
        task = self.task
        if site not in PATROLS:
            raise ValueError("野外路线区域无效")
        if task.site == site and self.nav and self.nav.tracker.atlas.site == site and self.nav.pose:
            return True
        atlas = TerrainAtlas.load(self.directory/(site+".npz"), site)
        landing = task.site != site
        task.travel(site)
        overhead_camera(task)
        self.graph = TerrainGraph(atlas)
        self.forbidden = self.blocked_roads.setdefault(site, set())
        self.boxes.clear()
        task.event("atlas", overhead=True, **self.graph.picture())
        self.nav = FieldNavigator(task, atlas)
        self.supplies = FieldSupplies(task, self.nav, self.harvest)
        initial = site not in self.history
        if not initial:
            self.supplies.sightings = self.history[site]
            self.supplies.sightings.new_visit()
        self.history[site] = self.supplies.sightings
        if not self.nav.locate(landing=landing):
            task.log(f"{SITES[site].label}未能与地图对齐，不从未知位置出发")
            self.nav = None
            return False
        if not self.supplies.scan(after_move=True):
            self.nav = None
            return False
        original = task.last_frame
        if initial and landing and not survey_camera(task, self.nav):
            self.nav = None
            task.log(f"{SITES[site].label}调整视角后无法重新定位，跳过这一区域")
            return False
        x, y, angle = self.nav.pose.data()
        task.log(f"{SITES[site].label}已定位 ({round(x)}, {round(y)})，视角 {angle:.1f}°")
        return original is task.last_frame or self.supplies.scan(after_move=True)

    def watch(self, frame, pose):
        self.supplies.watch(frame, pose)
        return bool(self.supplies.near(self.priority))

    def gather_nearby(self):
        for _ in range(8):
            if not self.ready():
                return "done"
            objects = self.supplies.near(self.priority)
            if not objects:
                return "clear"
            self.nav.walk_again()
            saved = self.position
            result = self.supplies.collect(objects[0])
            self.harvest.verify_energy()
            if result == "lost":
                return result
            if not self.ready():
                return "done"
            # 偏离巡查道路时回到刚才的观测点，避免沿采集物连续追到未知区域。
            near = self.graph.nearest_lane(self.position)
            if result == "blocked" or not near or near[0] > 180.:
                back = self.nav.travel([saved], radius=105., seconds=3.2)
                if back not in ("arrived", "overshoot"):
                    return back
                # 掉落可能落在回程方向，直到回到路上才被拾取。用松杆后的两帧核对，
                # 原来的去重记录继续生效，不能因为没读到提示再次采集。
                if self.task.note_materials(settle=True):
                    result = "receipt"
            if result == "unconfirmed":
                self.task.log("未能确认拾取提示，跳过这处掉落并继续巡路")
        return "clear"

    def check_boxes(self):
        task, nav = self.task, self.nav
        a, b = task.previous_frame, task.last_frame
        if a is None or b is None or a is b or nav.tracker.last_frame is not b:
            return
        # 避免把手指按下时的摇杆图案认成障碍，也不改变仅捡遗留物模式的可交互物列表。
        current = toolboxes(b, stationary_obstacles=True)
        if not current:
            return
        previous = toolboxes(a, stationary_obstacles=True)
        for box in current:
            if not any(math.hypot(box.x-p.x, box.y-p.y) <= 24. for p in previous):
                continue
            center = nav.pose.project(box.x, box.y, OVERHEAD)
            if all(math.dist(other, center) > 90. for other in self.boxes):
                self.boxes.append(center)

    def navigate(self, goal):
        nav = self.nav
        target = self.graph.nearest_node(goal)
        if target is None:
            return "unmapped"
        goal = self.graph.points[target]
        for _ in range(16):
            result = self.gather_nearby()
            if result != "clear":
                return result
            if math.dist(self.position, goal) < 140.:
                return "arrived"
            route = self.graph.path(self.position, goal, forbidden=self.forbidden)
            self.check_boxes()
            if self.boxes:
                alternate = self.graph.avoid_boxes(self.position, goal, route, self.boxes, forbidden=self.forbidden)
                if alternate != route:
                    route = alternate
                    self.task.event("detour", reason="toolbox", goal=goal, points=self.boxes.copy())
            points = batch_points([self.position, *route])
            if not points:
                return "unreachable"
            origin = self.position
            result = nav.travel(points, radius=112., seconds=8.6, observe_target=self.watch)
            if result == "lost":
                return result
            if result == "blocked":
                nav.walk_again()
                nav.allow_dash = False
                # 同一障碍可能挡住几次测绘留下的重叠边。按碰撞次数计预算，换区再回来也不重置。
                edge = self.graph.blocked_edge(self.position, goal, forbidden=self.forbidden)
                count = self.obstructions.get(self.task.site, 0)
                if not edge or count >= 2 or edge in self.forbidden:
                    return "blocked"
                self.obstructions[self.task.site] = count+1
                lanes = self.graph.blocked_lanes(self.position, edge, nav.blocked_heading)
                self.forbidden.update(lanes)
                back = retreat_point(nav.last_path)
                start = back or self.position
                detour = self.graph.path(start, goal, forbidden=self.forbidden)
                if back is None:
                    back = short_retreat(nav.last_path, detour)
                self.task.event("obstruction", pose=nav.pose.data(), goal=list(goal), edge=list(edge),
                                lanes=sorted(lanes), retreat=back)
                self.task.evidence(f"{self.task.site}-blocked-{count+1}")
                if not detour:
                    return "blocked"
                extra = sum(math.dist(a, b) for a, b in zip([start]+detour, detour))
                if extra > math.dist(start, goal)+4600.:
                    # 海滩岔路受阻后沿岸回绕可能比传送多走一整圈，留到下一站后从落点接续。
                    return "blocked"
                if math.dist(origin, self.position) < 80.:
                    continue
                if back is None:
                    return "blocked"
                radius = 45. if math.dist(back, self.position) < 160. else 110.
                if nav.travel([back], radius=radius, seconds=2.5) not in ("arrived", "overshoot"):
                    return "blocked"
            if result != "target" and not self.supplies.scan(after_move=True):
                return "lost"
        return "limit"

    def survey(self, site, *, goals=None, resuming=False):
        if not self.ready():
            return
        plan = survey_goals(site, self.task.report)
        itinerary = plan if goals is None else tuple(goals)
        if not self.enter(site):
            # 接续任务时可能站在浅海等无法和底图匹配的地方。先去下一区域，
            # 再从已知传送点重试一次，沿用巡路中途丢定位的次数与时间限制。
            if not resuming and itinerary:
                self.unfinished[site] = itinerary
                self.task.event("survey_deferred", planned=len(itinerary))
                self.task.log(f"{SITES[site].label}起点未定位，稍后从传送点重新确认")
            return
        # 雨天先在两片草地找虹光植株。到遗迹、海滩后可以顺路采堆，减少来回传送。
        weather = self.task.report.get("weather")
        clover = site in ("meadow", "flowers") and weather in RAIN
        tone = site == "ruins" and weather == "晴れ"
        self.priority = 0 if clover or tone else 1
        start = self.harvest.actions
        reached = 0
        offset = 0
        if resuming and itinerary and itinerary == plan[-len(itinerary):]:
            offset = len(plan)-len(itinerary)
        nav = self.nav
        nav.allow_dash = not resuming and not self.forbidden
        self.task.event("itinerary", goals=itinerary, resuming=resuming)
        first_event = len(self.task.report.get("events", ()))
        for index, goal in enumerate(itinerary):
            if not self.ready():
                break
            # 到达耗时较长时也能从任务面板看出要去哪里。这里不把出发计成到达。
            self.task.log(f"{SITES[site].label}巡路 {offset+index+1}/{offset+len(itinerary)}　"
                          f"前往 ({goal[0]:.0f}, {goal[1]:.0f})")
            result = self.navigate(goal)
            self.task.event("waypoint", goal=goal, reason=result, pose=self.nav.pose.data())
            if result == "arrived":
                reached += 1
                if (clover and self.task.report.get("mode") != "pickup"
                        and any(e["kind"] == "material" and e["name"] == "四葉のクローバー"
                                for e in self.task.report.get("events", ())[first_event:])):
                    self.task.log(f"{SITES[site].label}已确认拾取四叶草，结束本区优先巡查")
                    break
            elif result in ("lost", "blocked", "limit", "done"):
                if result != "done":
                    if not resuming and result in ("lost", "blocked"):
                        # 树冠遮挡时不能沿用最后一个位置。先巡查别处，再从传送点重新寻路一次。
                        self.unfinished[site] = itinerary[index:]
                        self.task.log(f"{SITES[site].label}中断，已记下剩余 {len(itinerary)-index} 个观察点")
                    else:
                        self.task.log(f"{SITES[site].label}路线受阻或定位不足，停止当前路段")
                    self.nav = None
                break
        nav.walk_again()
        nav.allow_dash = False
        self.task.log(f"{SITES[site].label}到达 {reached}/{len(itinerary)} 个观察点，"
                      f"已记下 {len(self.history[site].pending)} 处待复查目标")
        self.task.event("priority_end", actions=self.harvest.actions-start, reached=reached, planned=len(itinerary),
                        pending=len(self.history[site].pending))

    def resume(self, *, last=False):
        for site in list(self.unfinished):
            if not self.ready() or self.task.clock() >= self.task.deadline-135:
                return
            if self.task.site == site:
                if not last:
                    continue
                # 地图不能传送到当前所在区域。最后一站没有后续传送时，借自宅回到落点。
                self.task.travel("garden")
            goals = self.unfinished.pop(site)
            self.task.log(f"{SITES[site].label}从传送点重新定位，继续未走完的路线")
            self.survey(site, goals=goals, resuming=True)

    def revisit_goal(self, memory):
        # 两岸的直线距离很短，但走过去要绕桥。按能走通的路径比较同优先级采集点。
        origin = self.position
        best = choice = None
        costs = {}
        for supply in memory.pending:
            priority = supply_priority(self.task.report, supply.name)
            if not math.isfinite(priority) or best and priority > best[0]:
                continue
            lane = self.graph.nearest_lane(supply.point)
            if lane is None or lane[0] > 525.:
                continue
            goal = min((self.graph.points[i] for i in lane[2:]), key=lambda p: math.dist(supply.point, p))
            if goal not in costs:
                path = self.graph.path(origin, goal, forbidden=self.forbidden)
                costs[goal] = sum(math.dist(a, b) for a, b in zip([origin]+path, path)) if path else math.inf
            if not math.isfinite(costs[goal]):
                continue
            rank = priority, costs[goal] + math.dist(goal, supply.point)
            if best is None or rank < best:
                best, choice = rank, (supply, goal)
        return choice

    def revisit_order(self, order):
        # 先回到有高优先级物品的区域。相同优先级优先就近回访，少做一次传送。
        def rank(site):
            pending = self.history[site].pending
            return min(supply_priority(self.task.report, s.name) for s in pending), site != self.task.site

        available = [site for site in reversed(order) if site in self.history and self.history[site].pending]
        return sorted((site for site in available if math.isfinite(rank(site)[0])), key=rank)

    def revisit(self, site, *, ceiling=3):
        memory = self.history.get(site)
        if not memory or not memory.pending or not self.ready():
            return
        if min(supply_priority(self.task.report, s.name) for s in memory.pending) > ceiling:
            return
        if not self.enter(site):
            return
        self.task.log(f"{SITES[site].label}回访已发现的采集点")
        for _ in range(24):
            if not self.ready() or not memory.pending:
                break
            plan = self.revisit_goal(memory)
            if plan is None:
                break
            choice, goal = plan
            # 途中即使离棉花更近，也要把体力留给本轮已发现的高优先级目标。
            self.priority = supply_priority(self.task.report, choice.name)
            if self.priority > ceiling:
                break
            stops = revisit_stops(self.graph, self.nav.pose, goal, choice.point, forbidden=self.forbidden)
            for stop in stops:
                if not self.ready() or choice not in memory.pending:
                    break
                result = self.navigate(stop)
                if result in ("lost", "blocked", "done", "limit"):
                    self.nav = None
                    return
            if choice in memory.pending:
                memory.skip(choice.point, loose=choice.name == "遗留掉落")

    def revisit_all(self, order):
        # 先跨区找天气素材和地面光环，再使用剩余体力。第二轮从刚才停下的区域优先选路。
        for ceiling in (1.5, 3):
            for site in self.revisit_order(order):
                if not self.ready() or self.task.clock() >= self.task.deadline-120.:
                    return
                self.revisit(site, ceiling=ceiling)
