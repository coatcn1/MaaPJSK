from __future__ import annotations

import math

import cv2
import numpy as np

from .mysekai_navigation import FieldNavigator
from .mysekai_routes import GardenObstacles
from .mysekai_vision import Target
from .mysekai_pages import _white_parts


def talk_button(frame):
    # 交互目标经常在角色、钢琴和椅子之间切换。只接受有两个独立对话气泡的圆环。
    parts = _white_parts(frame, (964, 431, 1170, 620))
    for x, y, w, h, area in parts:
        if not (95 <= w <= 104 and 95 <= h <= 105 and 742 <= area <= 1260):
            continue
        if all(any(abs(a-x-dx) <= 3 and abs(b-y-dy) <= 3 and 32 <= c <= 40 and 24 <= d <= 32
                   and 530 <= mass <= 856 for a, b, c, d, mass in parts)
               for dx, dy in ((20, 28), (44, 45))):
            return int(964 + x + w//2), int(431 + y + h//2)
    return None


def active_visitor(frame):
    if not talk_button(frame):
        return None
    # 定位标是固定界面色，与日夜色调分离。多个目标或遮挡严重时等待下一帧。
    mask = cv2.inRange(frame, (185, 207, 63), (245, 255, 174))
    pins = [(int(x + w//2), int(y+h)) for x, y, w, h, size in cv2.connectedComponentsWithStats(mask)[2][1:]
            if 36 <= w <= 46 and 43 <= h <= 54 and 810 <= size <= 1300
            and 415 <= x <= 835 and 60 <= y <= 445]
    return pins[0] if len(pins) == 1 else None


def speech(frame):
    # 自发说话的气泡有圆角、白底和指向人物的小尖角。只把它当成寻路依据。
    mask = cv2.inRange(frame, (208, 208, 208), (255, 255, 255))
    result = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        x, y, w, h = map(int, (x, y, w, h))
        if not (104 <= w <= 340 and 42 <= h <= 126 and .52 < area/(w*h) < .98 and 30 < y < 560):
            continue
        tip = np.flatnonzero(mask[y+h-4, x:x+w])
        if not (4 <= len(tip) <= 14 and abs(tip.mean() - w/2) < 8):
            continue
        if np.count_nonzero(mask[y+h-9, x:x+w]) < .7*w:
            continue
        foot = round((y + h + 54) / .835)
        if foot < 695:
            result.append(Target(x + w//2, foot, .98))
    return result


def camera_moving(earlier, current):
    # 松杆后的第一帧有时仍在平移。去掉操作区和人物后比对整块地面，
    # 避免把一起移动的长椅、钢琴和围栏拆成多个走动的人。
    layers = []
    for frame in (earlier, current):
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (426, 240), interpolation=cv2.INTER_AREA)
        scene = gray.astype(np.float32)
        texture = scene-cv2.GaussianBlur(scene, (17, 17), 3.)
        texture[:30, :80] = texture[180:, 275:] = texture[:, :12] = texture[:, 395:] = 0.
        texture[78:155, 180:250] = 0.
        layers.append(texture)
    shift, score = cv2.phaseCorrelate(*layers)
    return score > .36 and math.hypot(*shift) > 1.4


def _flow_targets(earlier, current, changes):
    # 两人擦肩时轮廓可能粘连。用双向光流核对局部特征，分开追踪移动方向不同的人。
    a, b = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (earlier, current))
    points = cv2.goodFeaturesToTrack(b, 280, .013, 5, mask=changes.astype(np.uint8))
    if points is None or len(points) < 4:
        return []
    prev, valid, error = cv2.calcOpticalFlowPyrLK(b, a, points, None, winSize=(23, 23), maxLevel=3)
    again, valid_back, _ = cv2.calcOpticalFlowPyrLK(a, b, prev, None, winSize=(23, 23), maxLevel=3)
    delta = (points-prev)[:, 0]
    speed = np.linalg.norm(delta, axis=1)
    good = ((valid * valid_back).ravel().astype(bool) & (error.ravel() < 24)
            & (np.linalg.norm((again-points)[:, 0], axis=1) < 2.5) & (speed > 11) & (speed < 115))
    points, delta = points[good, 0], delta[good]
    result = []
    used = np.zeros(len(points), dtype=bool)
    for i, (point, displacement) in enumerate(zip(points, delta)):
        if used[i]:
            continue
        group = (np.linalg.norm(points - point, axis=1) < 85) & (np.linalg.norm(delta - displacement, axis=1) < 6)
        if group.sum() < 4:
            continue
        used |= group
        # 喷泉有小片亮纹持续移动。只看脚下阴影会把静止的池沿当成人脚，
        # 因此移动的特征点本身也要包含一定数量的有纹理区域。
        local = [b[max(0, y-6):y+7, max(0, x-6):x+7] for x, y in points[group].astype(int)]
        if sum(np.ptp(tile) > 35 for tile in local) < len(local)*.35:
            continue
        x, y = np.median(points[group], axis=0)
        dx, dy = np.median(delta[group], axis=0)
        cx, cy = round(float(x + .45*dx)), round(float(y + 39 + .063*y + .45*dy))
        if (30 < cx < 1250 and 130 < cy < 690 and math.hypot(cx-640, (cy-417)*1.4) > 64
                and np.percentile(b[cy-46:cy+18, cx-26:cx+26], 15) < 164):
            # 光流中心常落在头部，脚下阴影可见时优先用阴影定位。
            result.append(Target(cx, cy, .82))
    return result


def walkers(earlier, current):
    # 静止相机下的时序差分。家具位置可编辑，不能把某个房子、路沿或草坪颜色当作固定路标。
    prev = cv2.GaussianBlur(earlier, (5, 5), 1.8)
    now = cv2.GaussianBlur(current, (5, 5), 1.8)
    changes = cv2.absdiff(prev, now).max(axis=2) > 26
    if changes.mean() > .18:
        return []
    changes[:45] = False
    changes[276:445, 577:703] = False
    changes[563:690, 880:1025] = False
    shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(changes.astype(np.uint8), cv2.MORPH_CLOSE, shape)
    delta = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(np.int16) - cv2.cvtColor(now, cv2.COLOR_BGR2GRAY)
    result = _flow_targets(earlier, current, changes)
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        x, y, w, h = map(int, (x, y, w, h))
        foot = y+h-6
        height = 54 + .165 * foot
        if not (118 < foot < 688 and .60*height <= h <= 1.37*height
                and .32*h <= w <= 1.55*h and area > w*h*.31):
            continue
        # 人物会带走脚下的暗影。只追新出现的那一侧，过滤喷泉、树叶、消失的背影和重复摆动的摆件。
        shadow = delta[y+int(h*.76):y+h, x:x+w]
        dark = shadow > 22
        if dark.mean() < .107 or np.mean((shadow < -26)) > .63:
            continue
        cx = x + round(np.nonzero(dark)[1].mean())
        if not 29 < cx < 1251 or math.hypot(cx-640, (foot-417)*1.4) < 67:
            continue
        result.append(Target(cx, foot, min(.94, .46 + float(dark.mean()))))
    return result


def _garden_contrast(frame):
    # 用场景内部估算偏暗和低对比天气的梯度衰减，排除边缘固定按钮。两帧动作仍用同一阈值。
    sample = frame[100:560:8, 46:880:8].astype(np.float32)
    lo, hi = np.percentile(sample, (4, 96), axis=(0, 1))
    return float(np.clip(np.median(hi-lo)/148., .48, 1.))


def _head_candidates(frame, contrast):
    # 庭院可以摆放人偶。按透视半径收集指向同一头顶的边缘，随后还要核对脚边暗部和身体动作。
    scene = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    scene = cv2.GaussianBlur(scene, (5, 5), .9)
    dx = cv2.Sobel(scene, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(scene, cv2.CV_32F, 0, 1)
    squared = dx*dx+dy*dy
    v, u = np.nonzero(np.max(squared, axis=2) > (75*contrast)**2)
    if not 4 <= len(v) <= 82000:
        return []
    channel = np.argmax(squared[v, u], axis=1)
    length = np.sqrt(squared[v, u, channel])
    nx, ny = dx[v, u, channel]/length, dy[v, u, channel]/length
    votes = np.zeros(scene.shape[:2], np.float32)
    for sign in (-1, 1):
        reach = sign*(8.72+.055*v)/(1.-sign*.055*ny)
        x = np.rint(u+reach*nx).astype(int)
        y = np.rint(v+reach*ny).astype(int)
        keep = ((x > 25) & (x < 613) & (y > 49) & (y < 286)
                & (np.abs(x-320)+np.abs(y-165) > 52) & ((x < 426) | (y < 201)))
        np.add.at(votes, (y[keep], x[keep]), 1.)
    field = cv2.GaussianBlur(votes, (15, 15), 2.)
    peaks = (field >= 4.1) & (field == cv2.dilate(field, np.ones((19, 19), np.uint8)))
    if np.count_nonzero(peaks) > 30:
        return []

    angles = np.linspace(-np.pi, 0., 26)
    ux, vy = np.cos(angles), np.sin(angles)
    result = []
    for y, x in zip(*np.nonzero(peaks)):
        x, y = int(x), int(y)
        foot = round((y+18.9)/.8845)
        if not 245 <= foot*2 <= 590:
            continue
        radius = 8.72+.055*y
        half = radius*1.65
        if x-half < 0 or x+half >= 640:
            continue

        def sample(t, x=x, y=y, radius=radius):
            a = np.rint(y+t*radius*vy).astype(int)
            b = np.rint(x+t*radius*ux).astype(int)
            return scene[a, b].astype(np.float32)

        arc = np.maximum.reduce([np.linalg.norm(sample(t+.15)-sample(t-.15), axis=1)
                                 for t in (.85, .95, 1.05, 1.15)])
        top = sample(.7)
        if np.mean(arc > 44*contrast) < .85 or np.median(np.linalg.norm(top-np.median(top, axis=0), axis=1)) > 25:
            continue
        # 镜头两侧的头顶比脚更靠画面外侧。把阴影检查和落脚点移向消失点。
        foot_x = round(x+.047*(320-x))
        strip = scene[round(foot-radius*.33):round(foot+radius*.35),
                      round(foot_x-half):round(foot_x+half)].mean(axis=2)
        center = strip[:, round(radius*.88):round(radius*2.42)]
        outside = np.column_stack((strip[:, :int(radius*.65)], strip[:, int(radius*2.7):]))
        if np.median(outside)-np.percentile(center, 25) > 12*contrast:
            result.append(Target(2*foot_x, 2*foot, .8))
    return result


def idle_visitors(earlier, current):
    # 两张站定画面中位置接近，且能看到转身、呼吸等小动作。静止玩偶、家具和刚转动的整个镜头不接纳。
    contrast = _garden_contrast(current)
    found = _head_candidates(current, contrast)
    if not found:
        return []
    diff = cv2.absdiff(earlier, current)
    if np.mean(np.max(diff[::5, ::5], axis=2) > 30*contrast) > .15:
        return []
    candidates = []
    for t in found:
        h = 54+.165*t.y
        body = diff[round(t.y-h*.99):round(t.y-h*.18), round(t.x-h*.29):round(t.x+h*.29)]
        if np.mean(body.max(axis=2) > 24*contrast) >= .054:
            candidates.append(t)
    if not candidates:
        return []
    prev = _head_candidates(earlier, contrast)
    return [t for t in candidates if any(math.hypot(t.x-p.x, t.y-p.y) < 49. for p in prev)]


def visitors(frames):
    candidates = speech(frames[-1])
    stationary = [f for f in frames[:-1] if not camera_moving(f, frames[-1])]
    for earlier in stationary:
        candidates.extend(walkers(earlier, frames[-1]))
    if stationary:
        candidates.extend(idle_visitors(stationary[0], frames[-1]))
    result = []
    for target in sorted(candidates, key=lambda t: -t.score):
        if all(math.hypot(t.x-target.x, t.y-target.y) > 70 for t in result):
            result.append(target)
    return sorted(result, key=lambda t: t.distance / t.score)


def appearance(frame, pin):
    # 定位标下方相对高度随透视变化。在头顶和衣服处分别取中值，避开脸、背景和眼睛的变化。
    x, y = pin
    h = round((54 + .165*y) / .835)
    colors = []
    for top, bottom in ((.09, .29), (.62, .78)):
        crop = frame[y+round(h*top):y+round(h*bottom), x-round(.14*h):x+round(.14*h)]
        color = np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB), axis=(0, 1))
        colors.extend(color.tolist())
    return np.array(colors)


def same_look(a, b):
    # 只在本次庭院内去重。外观相近时宁可少追一次，不把它当作角色身份或奖励到账证据。
    diff = (a - b) * (.26, 1., 1., .16, .44, .44)
    return np.linalg.norm(diff) < 17


class VisitorPatrol:
    def __init__(self, run):
        self.run = run
        self.seen = []
        self.tries = 0
        self.nav = None
        self.targets = []
        self.cooldown = []
        self.turns = set()
        self.stalled = 0
        self.obstacles = GardenObstacles()
        self.talked = False
        self.last_contact = None
        self.other_visitors = []

    def check_memoria(self, frame):
        task = self.run
        previous = task.pages.material(task.previous_frame)
        # 左侧获得提示会滑入，庭院按钮可能先恢复。给提示留出短窗口，不复用单帧结果。
        for _ in range(5):
            item = task.pages.material(frame)
            if item and item == previous and item[0].endswith("メモリア") and item[1] == 1:
                return item[0]
            previous = item
            task.pause(.14)
            frame = task.sample()
            if frame is None or not task.pages.garden(frame):
                break
        return None

    def finish_talk(self):
        task = self.run
        deadline = task.clock() + 76
        speakers = []
        previous = None

        def state(frame):
            if task.pages.garden(frame):
                return ("garden", None) if speakers else None
            name = task.pages.dialogue(frame)
            if name:
                return "dialogue", name
            return None

        for _ in range(25):
            remaining = deadline - task.clock()
            if remaining <= 0:
                break
            (kind, name), frame = task.wait(state, "人物对白或庭院", timeout=min(12, remaining))
            if kind == "garden":
                task.evidence("visitor-" + str(len(self.seen)), frame[166:258, :470])
                reward = self.check_memoria(frame)
                label = "与" + "、".join(speakers) + "对话"
                if reward:
                    label += " · " + reward + " ×1"
                task.event("talk_finished", action=label, speakers=speakers, memoria=reward)
                task.log("已完成" + label)
                self.talked = True
                return speakers
            body = cv2.inRange(frame[536:647, 163:1100], (0, 0, 0), (156, 128, 128))
            if previous is not None and cv2.countNonZero(cv2.absdiff(previous, body)) < 55:
                raise RuntimeError("家园对白未推进，已停止重复点击")
            if name not in speakers:
                speakers.append(name)
            previous = body
            task.check()
            task.device.tap(1080, 616)
            task.event("dialogue", speaker=name)
            task.pause(.68)
        raise TimeoutError("家园单次对话超过等待上限")

    def just_met(self, pin, pose):
        # 对话结束时人物会转身，衣服和头饰也会被挡住。原地的同一定位标不能靠换色再次触发。
        if self.last_contact is None or pose is None:
            return False
        stand, previous_pin = self.last_contact
        if stand.distance(pose) >= 172.:
            self.last_contact = None
            return False
        return math.dist(pin, previous_pin) < 108.

    def candidate(self, first, second):
        pa, pb = active_visitor(first), active_visitor(second)
        if not pa or not pb or math.dist(pa, pb) > 63:
            return None
        if self.just_met(pb, self.nav.pose if self.nav else None):
            return None
        look = appearance(second, pb)
        if any(same_look(look, old) for old in self.seen):
            return None
        return pb, look

    def start_talk(self, frames):
        task = self.run
        if not self.candidate(*frames[-2:]):
            return False
        # 人物可在复核阶段走出范围。对话键或头顶定位标消失后，不能点击刚才的空地。
        task.foreground()
        fresh = task.sample()
        if fresh is None or not task.pages.garden(fresh):
            return False
        candidate = self.candidate(frames[-1], fresh)
        if not candidate:
            return False
        pin, look = candidate
        point = talk_button(fresh)
        task.foreground()
        task.check()
        task.device.tap(*point)
        self.seen.append(look)
        if self.nav and self.nav.pose:
            self.last_contact = self.nav.pose, pin
            # 若落地时已有可交谈对象，寻人循环会提前返回。在对白打开期间复用点击前的画面，
            # 记下旁边的来访者，既不推迟按钮复核，也不把对白界面拿来识别人。
            for position, target in self.nearby([frames[0], fresh], pin):
                if target.score >= .8:
                    self.remember(position)
            self.forget_near(self.nav.pose.project(pin[0], (pin[1]+54)/.835))
        task.event("tap", action="角色对话", point=point, pin=pin)
        return True

    def forget_near(self, point):
        self.other_visitors = [(p, when) for p, when in self.other_visitors if math.dist(point, p) > 155.]

    def remember(self, point):
        # 同时看到多位来访者时，先与最近的一位交谈。只短暂保留其余人的落脚处供转身后寻找。
        self.forget_near(point)
        self.other_visitors.append((point, self.run.clock()))
        self.other_visitors = self.other_visitors[-5:]

    def recall(self):
        pose, now = self.nav.pose, self.run.clock()
        self.other_visitors = [(p, when) for p, when in self.other_visitors if now - when <= 24.]
        options = [(math.hypot(*pose.local(*p)), p) for p, _ in self.other_visitors if self.available(p)]
        point = min((item for item in options if 160. < item[0] < 850.), default=None)
        if point:
            self.forget_near(point[1])
            return point[1]
        return None

    def turn(self, direction):
        task = self.run
        task.wait(task.pages.garden, "庭院转向", timeout=6)
        task.check()
        # 原地转动后用共同地面重估朝向，不能用拖动的像素数推断人物视角。
        x = 477 if direction > 0 else 1029
        task.device.checked_swipe(x, 201, x+direction*552, 201, 480)
        task.pause(.45)
        return self.nav.locate(landing=False)

    def watch(self, frame, pose):
        pin = active_visitor(frame)
        if pin and not self.just_met(pin, pose) and not any(same_look(appearance(frame, pin), old) for old in self.seen):
            return True
        close = False
        for target in speech(frame):
            point = pose.project(target.x, target.y)
            if self.available(point) and math.hypot(*pose.local(*point)) < 915.:
                self.remember(point)
                close |= target.distance < 395.
        return close

    def available(self, point):
        return all(self.tries > until or math.dist(p, point) > 142. for p, until in self.cooldown)

    def nearby(self, frames, pin):
        pose = self.nav.pose
        for t in visitors(frames):
            if t.distance < 56 or (pin and math.hypot(t.x-pin[0], t.y-(pin[1]+54)/.835) < 139):
                continue
            point = pose.project(t.x, t.y)
            if self.available(point) and math.hypot(*pose.local(*point)) < 915.:
                yield point, t

    def next_leg(self):
        here = self.nav.pose
        position = here.x, here.y
        while self.targets:
            target = self.targets[0]
            if self.stalled < 3 and math.dist(position, target) >= 148.:
                goal = self.obstacles.next_point(position, target)
                if goal is not None:
                    scale = min(1., 790./math.dist(position, goal))
                    return here.x+(goal[0]-here.x)*scale, here.y+(goal[1]-here.y)*scale
            self.targets.pop(0)
            self.stalled = 0
        return None

    def seek(self, max_steps=22):
        task = self.run
        if task.site != "garden":
            raise RuntimeError("只允许在自己的庭院寻找来访角色")
        if self.nav is None:
            self.nav = FieldNavigator(task, None)
            if not self.nav.locate():
                return False
            # 这些是相对于本次落脚处的观察方向，地物和人物的位置均来自当前庭院。
            self.targets = [(0., 410.), (695., 455.), (940., 165.), (1220., -365.),
                            (1000., -866.), (1060., 325.), (850., 875.), (120., 905.),
                            (-555., 855.), (-858., 394.), (-558., 80.), (-830., -498.)]
        elif self.talked:
            self.talked = False
            if not self.nav.locate(landing=False):
                return False
        nav = self.nav
        while self.tries < max_steps and task.clock() < task.deadline-90:
            self.tries += 1
            _, frame = task.wait(task.pages.garden, "自宅庭院", timeout=6)
            frames = [task.previous_frame, frame]
            if self.start_talk(frames):
                return True
            for _ in range(2):
                task.pause(.16)
                frame = task.sample()
                if frame is None or not task.pages.garden(frame):
                    break
                frames.append(frame)
                if self.start_talk(frames):
                    return True
            if len(frames) < 4:
                continue
            nearby = list(self.nearby(frames, active_visitor(frame)))
            exploring = False
            if nearby:
                goal, target = nearby[0]
                for point, other in nearby[1:]:
                    if other.score >= .8:
                        self.remember(point)
                self.forget_near(goal)
                self.cooldown.append((goal, self.tries+2))
                task.event("visitor", x=target.x, y=target.y, score=round(target.score, 3),
                           point=list(map(round, goal)), pose=nav.pose.data())
                result = nav.travel([goal], seconds=3.65, radius=86., observe_target=self.watch)
            elif (goal := self.recall()) is not None:
                # 先前的线索只允许用于走近一次。对话按钮必须在当前画面重新验证。
                self.cooldown.append((goal, self.tries+2))
                task.event("visitor", recalled=True, point=list(map(round, goal)), pose=nav.pose.data())
                result = nav.travel([goal], seconds=3.65, radius=86., observe_target=self.watch)
            else:
                # 开阔处转头补看两侧，避免在门口面对建筑原地寻找。
                remaining = len(self.targets)
                if remaining in (11, 4) and remaining not in self.turns:
                    self.turns.add(remaining)
                    if not self.turn(1 if remaining == 11 else -1):
                        return False
                    continue
                goal = self.next_leg()
                if goal is None:
                    break
                exploring = True
                result = nav.travel([goal], seconds=3.5, radius=105., observe_target=self.watch)
            if result == "lost":
                return False
            if result == "blocked":
                self.obstacles.remember((nav.pose.x, nav.pose.y), goal)
                task.event("garden_blocked", goal=goal, pose=nav.pose.data())
                # 成功侧移不等于已到达观察点。换下一个观察点时才能重置受阻次数。
                if exploring:
                    self.stalled += 1
            if self.start_talk((task.previous_frame, task.last_frame)):
                return True
        return False
