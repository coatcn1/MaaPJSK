from __future__ import annotations

from functools import lru_cache, partial
import math

import cv2
import numpy as np

from .mysekai_atlas import NORMAL, Projection, TerrainAtlas, TerrainCamera
from .mysekai_drops import chest_glows
from .mysekai_harvest import projected, stable_targets
from .mysekai_navigation import FieldNavigator
from .mysekai_patrol import MAPS, batch_points, overhead_camera
from .mysekai_routes import TerrainGraph
from .mysekai_vision import Target, dash_state, hand_button


@lru_cache(maxsize=16)
def _chest_shape(width, height):
    # 侧面为拱形箱盖、弧形凸边和带凹槽的底座。用几何轮廓适应透视，不存游戏截图。
    top, left = height//6, width//5
    v, u = np.mgrid[-top:height+top, -left:width+left].astype(np.float32)
    v /= height
    u = u/width - .5 + (v-.5)*.10
    v -= u * .066
    rim = np.sqrt(np.maximum(0., 1 - (u/.466)**2)) * .24
    body = (abs(u) < .467) & (v > .24-rim) & (v < .975)
    shape = np.where(body, .73, 0.)
    shape[body & (v < .27-rim)] = .97
    shape[body & (v < .52-rim) & (v > .28-rim)] = .85
    shape[body & (v >= .52-rim) & (v < .58-rim)] = 1.08
    shape[body & (v > .58-rim) & (v < .51)] = .61
    shape[body & (abs(u) < .32) & (v > .67) & (v < .875)] = .60
    return cv2.GaussianBlur(shape.astype(np.float32), (3, 3), .55), left, top


def _arched_lid(gray, x, y, width, height, *, rim_row=22):
    # 在箱盖的弧线上寻找比上下两侧都亮的窄边，排除头像、房顶和已开启的方形空箱。
    tile = cv2.resize(gray[y:y+height, x:x+width], (64, 80))
    stripe = []
    for i in range(14, 52, 4):
        j = int(rim_row + 10 * ((i - 33) / 20) ** 2)
        profile = tile[j-10:j+12, i-2:i+3].mean(axis=1)
        stripe.append(float(profile[4:15].max() - max(profile[:4].mean(), profile[-4:].mean())))
    return float(np.median(stripe))


@lru_cache(maxsize=96)
def _box_view(yaw, unit):
    # 箱子在同一位置也会改变朝向。用一个带拱顶、双凸边、下部凹槽的几何体生成不同投影。
    c, s = math.cos(math.radians(abs(yaw))), math.sin(math.radians(abs(yaw)))
    height, radius, depth = .405, .305, .398
    size = 144
    parts = np.zeros((size*2, size*2), np.uint8)

    def paint(points, material):
        xy = [(size*(1+x*c-y*s), size*(1+(x*s+y*c)*.50-z*.866)) for x, y, z in points]
        cv2.fillConvexPoly(parts, np.int32(np.round(xy)), material)

    def lid(a, b, material):
        for t in np.linspace(-1., 1., 31)[:-1]:
            points = [(a, t), (b, t), (b, t+1/15), (a, t+1/15)]
            paint([(x, depth*y, height+radius*math.sqrt(max(0., 1-y*y))) for x, y in points], material)

    paint([(-.49, depth, 0), (.49, depth, 0), (.49, depth, height), (-.49, depth, height)], 1)
    paint([(-.35, depth, .07), (.35, depth, .07), (.35, depth, .25), (-.35, depth, .25)], 2)
    lid(-.50, -.35, 3)
    lid(-.35, .35, 4)
    lid(.35, .50, 3)
    paint([(.5, -depth, 0), (.5, depth, 0), (.5, depth, height), (.5, -depth, height)], 1)
    paint([(.5, y*depth*.7, z) for y, z in ((-1, .07), (1, .07), (1, .25), (-1, .25))], 2)
    for scale, material in ((1., 3), (.8, 2)):
        paint([(.5, scale*depth*math.sin(a), height+scale*radius*math.cos(a))
               for a in np.linspace(-math.pi/2, math.pi/2, 26)], material)
    x, y, w, h = cv2.boundingRect(parts)
    parts = parts[y-16:y+h+16, x-16:x+w+16]
    if yaw < 0:
        parts = cv2.flip(parts, 1)
    dims = (round(unit*parts.shape[1]/size), round(unit*parts.shape[0]/size))
    shape = np.asarray([0, .86, .72, 1., .70], np.float32)[parts]
    kernel = cv2.resize(shape, dims, interpolation=cv2.INTER_AREA)
    view = cv2.resize(parts, dims, interpolation=cv2.INTER_NEAREST)
    inside = cv2.erode((view > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(kernel, (3, 3), .56), view, inside


def _near_station(gray, threshold):
    # 先看近景外轮廓，再单独验证箱盖纹理。强度使用局部对比度，保留阴影和天气造成的亮度差。
    view = cv2.resize(gray[50:, 64:576], (256, 155), interpolation=cv2.INTER_AREA)
    for unit in (34, 36, 38, 42, 46, 51):
        for yaw in (0, 15, -15, 30, -30, 45, -45, 60, -60, 65, -65, 75, -75, 90):
            kernel, parts, inside = _box_view(yaw, unit)
            h, w = kernel.shape
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(view, kernel, cv2.TM_CCOEFF_NORMED))
            if score < .68:
                continue
            target = Target(128+x*4+w*2, 100+y*4+h*2, score)
            if target.distance > 418 or (abs(target.x-640) < 56 and target.y < 495):
                continue
            patch = view[y:y+h, x:x+w]
            background, base, rim, top = [float(np.median(patch[parts == k])) for k in (0, 1, 3, 4)]
            if base-background < 15 or rim-top < 3.5:
                continue
            inner = float(cv2.matchTemplate(patch, kernel, cv2.TM_CCOEFF_NORMED, mask=inside)[0, 0])
            if not math.isfinite(inner) or inner < .15:
                continue
            # 镜头尚未拉近时箱子可能靠右。远处只接纳盖板和凸边都清楚的候选，用于走近复查。
            if target.distance > 252 and (score < .74 or inner < .24 or rim-top < 7):
                continue
            # 被人物挡住一角时，完整箱盖和凹槽可以弥补部分外轮廓缺失。
            confidence = min(1., score + min(.09, .33*inner))
            if confidence >= threshold:
                yield Target(target.x, target.y, confidence)


def white_chests(frame, threshold=.77):
    gray = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), .6).astype(np.float32)
    targets = list(_near_station(gray, threshold))
    for w, h in ((46, 51), (53, 60), (58, 70), (64, 80), (66, 91), (75, 101), (86, 113)):
        kernel, left, top = _chest_shape(w, h)
        scores = cv2.matchTemplate(gray, kernel, cv2.TM_CCOEFF_NORMED)
        _, score, _, (ix, iy) = cv2.minMaxLoc(scores)
        if score < threshold:
            continue
        x, y = ix + left, iy + top
        cx, cy = x*2+w, 2*(y+h)
        if abs(cx-640) < 119 and 240 < cy < 539:
            continue
        arch = _arched_lid(gray, x, y, w, h)
        if arch < 6:
            continue
        targets.append(Target(cx, cy, float(score)))
    return sorted(targets, key=lambda t: -t.score)


def railway(frame, target, *, yaw=0.):
    # 用地面上的铁轨方向和本次落地的镜头朝向校验轨道，避免把屋檐、木桶当成车站白箱。
    x1, x2 = max(0, target.x-300), min(1280, target.x+273)
    y1, y2 = max(0, target.y-135), min(720, target.y+270)
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    normalized = cv2.createCLAHE(clipLimit=2., tileGridSize=(6, 6)).apply(gray)
    edges = cv2.Canny(cv2.GaussianBlur(normalized, (5, 5), 1.4), 22, 52)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 28, minLineLength=35, maxLineGap=16)
    if lines is None:
        return False
    lengths = []
    radians = math.radians(-50.-yaw)
    dx, dy = math.cos(radians), math.sin(radians)
    for a, b, c, d in lines[:, 0]:
        u, v = NORMAL.ground(x1+a, y1+b)
        q, r = NORMAL.ground(x1+c, y1+d)
        if abs((q-u)*dx+(r-v)*dy) > .956*math.hypot(q-u, r-v):
            lengths.append(math.hypot(c-a, d-b))
    return len(lengths) >= 2 and sum(lengths) > 118


def open_compartment(frame, target):
    # 掀开的盖子也有弧形凸边。空箱中央能看到一块近似平行四边形的平坦内壁，
    # 点位色差和形状同时成立时否决候选，避免靠近已经领过的箱子。
    x, y = target.x, target.y
    if x < 165 or y < 145:
        return False
    crop = frame[y-145:y+120, x-165:x+166]
    if crop.shape[:2] != (265, 331):
        return False
    crop = cv2.GaussianBlur(crop, (5, 5), .85)
    mask = np.zeros((267, 333), np.uint8)
    flags = cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 4
    area, _, _, (_, _, w, h) = cv2.floodFill(crop, mask, (165, 145), (0, 0, 0),
                                            loDiff=(5, 5, 5), upDiff=(5, 5, 5), flags=flags)
    if not (2100 <= area <= 11500 and 65 <= w <= 186 and .38*w <= h <= 1.25*w):
        return False
    contours = cv2.findContours(mask[1:-1, 1:-1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    return area > .86*cv2.contourArea(hull) and 4 <= len(cv2.approxPolyDP(hull, 4., True)) <= 6


def station_target(first, second, *, yaw=0.):
    # 站台已经可以靠地图抵达。箱盖不足以确认闭合时，不再追逐弱候选。
    candidates = white_chests(second)
    if not candidates:
        return None
    earlier = white_chests(first)
    for t in candidates:
        if open_compartment(second, t) or not railway(second, t, yaw=yaw):
            continue
        for p in earlier:
            if (math.hypot(p.x-t.x, p.y-t.y) < 30 and not open_compartment(first, p)
                    and railway(first, p, yaw=yaw)):
                return Target(t.x, t.y, min(t.score, p.score))
    return None


def blueprint_boxes(frame):
    # 纸飞机宝箱自带蓝紫发光描边，通常落在传送点的脚边。箱盖闪烁时可能亮于或暗于底座。
    blue, green, red = cv2.split(frame.astype(np.int16))
    glow = ((blue >= 211) & (green >= 42) & (red >= 42)
            & ((blue - np.minimum(green, red) >= 29) | (np.minimum(green, red) >= 190)))
    glow[:385] = False
    components = cv2.connectedComponentsWithStats(glow.astype(np.uint8))[2]
    targets = []
    for x, y, w, h, area in components[1:]:
        x, y, w, h = map(int, (x, y, w, h))
        if not (90 <= w <= 212 and 113 <= h <= 219 and .55 < w/h < 1.28 and .70 < area/(w*h) < .94):
            continue
        if not (301 < x+w//2 < 956 and 405 < y+h//2 < 651 and y+h < 720):
            continue
        tile = cv2.resize(frame[y:y+h, x:x+w], (60, 72), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        middle = gray[18:35, 19:41]
        bottom = gray[48:63, 19:41]
        rim = np.maximum(gray[9:28, 6:17], gray[9:28, 43:54])
        if np.median(tile[18:63, 16:44, 0]) < 227 or np.median(rim) < 155:
            continue
        if abs(float(np.median(middle)) - float(np.median(bottom))) < 12:
            continue
        if np.std(bottom) > 24:
            continue
        targets.append(Target(x+w//2, y+h//2+12, .90))
    return targets


def try_blueprint_box(task, harvest):
    # 首次进入采集区时才在传送点周围看一次。开过的箱子还会留在原地，不能只看发光。
    if task.site != "ruins" or harvest.end_search or len(task.path.history) != 1:
        return False
    for attempt in range(3):
        _, current = task.wait(task.on_site, "遗迹传送点", timeout=5)
        previous = task.previous_frame
        boxes = stable_targets(previous, current, blueprint_boxes)
        if len(boxes) != 1:
            return False
        box = boxes[0]
        task.event("blueprint_sighting", x=box.x, y=box.y)
        if box.distance < 193 and hand_button(previous) and hand_button(current):
            harvest.interact(hand_button, "开启纸飞机宝箱")
            harvest.pickup(box, chest=True)
            return True
        if attempt >= 2 or box.distance < 37 or box.distance > 430:
            return False
        task.move(*task.path.approach(box))
    return False


def station_camera(atlas, frame):
    # 滑动结束时实际俯仰角有小幅波动。用同一组实测地标比较附近几种地面投影，
    # 保留真实匹配误差较小的位置，不把拖动距离当成相机角度。
    candidates = []
    for ratio in (1., .96, 1.04, .925, 1.075):
        tilt = ratio-1.
        projection = Projection(NORMAL.foot+31*tilt, NORMAL.k+.001745*tilt, 1., NORMAL.sy*ratio)
        camera = TerrainCamera(projection)
        fix = atlas.locate(camera.extract(frame), landing=True)
        if fix and fix.support >= 25 and fix.error < 5.2:
            candidates.append((camera, fix))
            if fix.error <= 2.5 and fix.support >= 60:
                break
    return min(candidates, key=lambda p: p[1].error+64./p[1].support, default=None)


class RuinsRoute:
    # 站台和白箱的位置分别由俯拍路段和普通视角开箱帧测得。地标只供寻路与交叉核对。
    PLATFORM = (1492., 1101.)
    CHEST = (1715., 1270.)

    def __init__(self, run, harvest):
        self.run = run
        self.harvest = harvest
        self.atlas = None
        self.camera = None

    def prepare(self):
        task = self.run
        if task.site != "ruins" or self.harvest.empty:
            return False
        self.atlas = TerrainAtlas.load(MAPS/"ruins.npz", "ruins")
        # 重新传送可能保留上次的俯拍角度。先实测普通视角，必要时利用俯拍上限复位。
        for attempt in range(2):
            _, frame = task.wait(task.on_site, "遗迹落点", timeout=6)
            selected = station_camera(self.atlas, frame)
            if selected:
                self.camera, fix = selected
                task.event("station_camera", adjusted=bool(attempt), pose=fix.pose.data(), support=fix.support)
                return True
            if not attempt:
                overhead_camera(task)
                task.wait(task.on_site, "还原车站视角", timeout=6)
                task.check()
                task.device.checked_swipe(787, 648, 787, 127, 780)
                task.pause(.52)
        task.evidence("ruins-unmatched")
        task.event("location_lost", landing=True)
        return False

    def approach(self):
        task = self.run
        if self.atlas is None and not self.prepare():
            return None
        graph = TerrainGraph(self.atlas)
        task.event("atlas", **graph.picture())
        nav = FieldNavigator(task, self.atlas, camera=self.camera)
        if not nav.locate(landing=len(task.path.history) == 1):
            return None
        for _ in range(4):
            here = nav.pose.x, nav.pose.y
            if math.dist(here, self.PLATFORM) <= 162.:
                task.evidence("ruins-platform")
                task.event("platform", pose=nav.pose.data(), scale=round(nav.tracker.unit, 3))
                return nav
            route = graph.path(here, self.PLATFORM)
            if not route:
                return None
            result = nav.travel(batch_points([here, *route], limit=1520.), radius=88., seconds=7.)
            if result in ("lost", "blocked"):
                return None
        return None

    def _station_item(self, nav, previous, frame, *, adjust_only=False):
        projection = self.camera.projection if self.camera is not None else NORMAL
        detector = partial(chest_glows, adjust_only=adjust_only)
        for drop in stable_targets(previous, frame, detector):
            u, v = projection.ground(drop.x, drop.y)
            point = nav.pose.world(u*nav.tracker.unit, v*nav.tracker.unit)
            if math.dist(point, self.CHEST) <= 196.:
                return drop, point
        return None

    def _check_record(self, start):
        # 走到站台、换站位或靠近箱盖的途中就可能触发自动拾取。只接纳本次遗迹路线
        # 经过双帧复核的唱片提示，不把启动时收起的旧横幅或其他地点的收获带进来。
        report = self.run.report
        receipts = [event["text"] for event in report["events"][start:]
                    if event["kind"] == "reward" and event["site"] == "ruins"]
        report["ruins_receipts"] = receipts
        report["record_recovered"] = report.get("record_obtained") is True and any(
            s.startswith("レコードを獲得しました") for s in receipts)
        return report["record_recovered"]

    def recover_drop(self, nav, previous, frame):
        task = self.run
        start = len(task.report["events"])
        item = self._station_item(nav, previous, frame)
        if not item:
            if dash_state(frame) is None or dash_state(previous) is None:
                return False
            hint = self._station_item(nav, previous, frame, adjust_only=True)
            if not hint:
                return False
            # 站台放大视角下，箱旁掉落可能偏远或被跑步键遮住。向避开箱子的一侧走一小段，
            # 重新定位并再次双帧核对。远处或按钮下的线索永远不作为点击坐标。
            x, y = nav.pose.x, nav.pose.y
            dx, dy = hint[1][0]-x, hint[1][1]-y
            distance = math.hypot(dx, dy)
            if not 120. <= distance <= 390.:
                return False
            side = 58. if dx*(self.CHEST[1]-y) <= dy*(self.CHEST[0]-x) else -58.
            step = min(155., distance*.60)
            goal = x+(step*dx-side*dy)/distance, y+(step*dy+side*dx)/distance
            task.event("station_adjust", goal=list(map(round, goal)))
            task.log("遗迹掉落偏远或被遮挡，换位置后重新确认")
            result = nav.travel([goal], radius=42., seconds=2.5)
            if result not in ("lost", "blocked", "receipt"):
                _, fresh = task.wait(task.on_site, "车站掉落复核", timeout=7, receipts=True, dismiss_panels=True)
                if nav.tracker.update(fresh, 120., settle=True):
                    task.evidence("ruins-adjusted")
                    item = self._station_item(nav, task.previous_frame, fresh)
                    if not item and not any(e["kind"] == "reward" for e in task.report["events"][start:]):
                        # 刚换站位时外圈可能还在淡出。原地再等一次，确认仍有两次独立的亮弧观测。
                        _, current = task.wait(task.on_site, "车站光圈复核", timeout=3, receipts=True)
                        if nav.tracker.update(current, 40., settle=True):
                            item = self._station_item(nav, fresh, current)
        # 上次只开了箱时，站台附近可能还留着光圈。此处不点徒手按钮，也不把靠近算作新开箱。
        if item and not any(e["kind"] == "reward" for e in task.report["events"][start:]):
            drop, point = item
            task.event("station_drop", point=list(map(round, point)), x=drop.x, y=drop.y)
            task.evidence("ruins-unclaimed")
            task.log("发现遗迹白箱附近的遗留掉落，尝试走近拾取")
            self.harvest.pickup(None, chest=True)
        self._check_record(start)
        return True

    def find(self, *, pickup_only=False):
        task, path = self.run, self.run.path
        if task.site != "ruins" or self.harvest.empty:
            return False
        start = len(task.report["events"])
        nav = self.approach()
        if self._check_record(start) or nav is None:
            return False
        predicted = None
        still = None
        for attempt in range(4):
            _, frame = task.wait(task.on_site, "遗迹", timeout=6, receipts=True, dismiss_panels=True)
            if self._check_record(start):
                break
            previous = task.previous_frame
            if not nav.tracker.update(frame, 385. if attempt else 120., settle=True):
                break
            task.event("station_fix", pose=nav.pose.data(), scale=round(nav.tracker.unit, 3))
            task.evidence(f"ruins-view-{attempt}")
            distance = math.hypot(*nav.pose.local(*self.CHEST))
            if distance > 515.:
                break
            hand = hand_button(frame) and hand_button(previous)
            target = station_target(previous, frame, yaw=nav.pose.yaw)
            if hand:
                task.evidence("ruins-hand")
            if target:
                projection = self.camera.projection if self.camera is not None else NORMAL
                u, v = projection.ground(target.x, target.y)
                location = nav.pose.world(u*nav.tracker.unit, v*nav.tracker.unit)
                if math.dist(location, self.CHEST) > 175.:
                    break
                task.event("chest_sighting", x=target.x, y=target.y, score=round(target.score, 3),
                           point=list(map(round, location)), pose=nav.pose.data())
                task.evidence("ruins-chest")
            # 只有直接看到完整闭合箱盖，或上一步从已确认的箱子走到屋檐下，才接受徒手按钮。
            direct = target and target.score >= .77 and target.distance < 216
            arrived = predicted and predicted.score >= .77 and predicted.distance < 186
            if not pickup_only and (direct or arrived) and hand and distance < 225.:
                self.harvest.interact(hand_button, "开启遗迹白箱")
                task.report["ruins_chest_action"] = True
                task.evidence("ruins-opened")
                start = len(task.report["events"])
                self.harvest.pickup(target if direct else predicted, chest=True)
                received = [event["text"] for event in task.report["events"][start:] if event["kind"] == "reward"]
                task.report["ruins_receipts"] = received
                if not received:
                    task.log("已完成开箱动作，暂未读到唱片获得提示")
                return True
            # 闪烁有时恰好与截图间隔同步。只有原地等待、位姿和镜头比例未变，才允许用上次
            # 站定后的最后一帧与本次新画面核对光圈。开箱和徒手动作只看本次的连续新帧。
            earlier = previous
            if still:
                when, pose, unit, old = still
                if (task.clock()-when <= 2. and pose.distance(nav.pose) < 9.
                        and abs(pose.yaw-nav.pose.yaw) < 1. and abs(unit-nav.tracker.unit) < .025):
                    earlier = old
                still = None
            if (pickup_only or not target) and self.recover_drop(nav, earlier, frame):
                break
            if attempt >= 3 or path.lost or path.stuck:
                break
            if not target and attempt == 0 and distance > 225.:
                # 镜头在站台外，先到已实测能看到完整箱盖的位置，空箱不会触发交互。
                result = nav.travel([(1542., 1182.)], radius=53., seconds=2.)
                if self._check_record(start) or result in ("blocked", "lost"):
                    break
                continue
            if not target and distance <= 225. and not predicted:
                # 光圈闪烁时两道亮边会短暂合并。留在原处等待下一对新画面，沿用车站四轮上限。
                still = task.clock(), nav.pose, nav.tracker.unit, frame
                task.pause(.23)
                continue
            if pickup_only or not target or target.distance < 45.:
                break
            step = path.approach(target)
            _, motion = task.move(step[0], step[1], min(step[2], 790))
            if self._check_record(start):
                break
            predicted = projected(target, motion) if motion and 22 < motion.distance < 365 else None
        return False
