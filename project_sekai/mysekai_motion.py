from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


# 在人物脚下计算位移，减少远处物体的透视缩放对当前位置的影响。
FOOT = np.array([640., 417.], dtype=np.float32)
PERSPECTIVE = .00130
PATCH_RADIUS = 16


class MapMemoryError(RuntimeError):
    """仅代表地标提取内存不足。设备或松杆错误不能归入这个恢复分支。"""


class GroundSift:
    """正常使用整帧地标，内存分配失败后只为当前跟踪器切换到分块提取。"""

    def __init__(self, limit, **options):
        self.limit = limit
        self.detector = cv2.SIFT_create(nfeatures=limit, **options)
        self.tiled = False

    def extract(self, gray, mask, *, moving=False):
        if not self.tiled:
            try:
                keys, vectors = self.detector.detectAndCompute(gray, mask)
                return np.asarray([k.pt for k in keys], np.float32).reshape(-1, 2), vectors
            except (cv2.error, MemoryError) as error:
                if isinstance(error, cv2.error) and error.code != cv2.Error.StsNoMem:
                    raise
                self.tiled = True
                # 行走中的第一反应必须是松杆。重算旧帧既会延长移动，还会把过时的位置当作当前坐标。
                if moving:
                    raise MapMemoryError("整帧地标提取内存不足") from error
        try:
            return self._tiles(gray, mask)
        except (cv2.error, MemoryError) as error:
            if isinstance(error, cv2.error) and error.code != cv2.Error.StsNoMem:
                raise
            raise MapMemoryError("分块提取地标仍然内存不足") from error

    def _tiles(self, gray, mask):
        # 保持原像素比例与描述子。边界向外扩展以保留邻域，重叠区域的点只能归属一个内块。
        height, width = gray.shape
        points, parts, scores = [], [], []
        for y in range(0, height, 208):
            for x in range(0, width, 256):
                if not np.any(mask[y:y+208, x:x+256]):
                    continue
                left, top = max(0, x-24), max(0, y-24)
                roi = np.s_[top:y+208+24, left:x+256+24]
                keys, vectors = self.detector.detectAndCompute(gray[roi], mask[roi])
                if vectors is None:
                    continue
                keep = []
                for index, key in enumerate(keys):
                    u, v = key.pt[0]+left, key.pt[1]+top
                    if x <= u < x+256 and y <= v < y+208:
                        points.append((u, v))
                        scores.append(key.response)
                        keep.append(index)
                if keep:
                    parts.append(vectors[keep])
        if not parts:
            return np.empty((0, 2), np.float32), None
        order = np.argsort(-np.asarray(scores), kind="stable")[:self.limit]
        return np.asarray(points, np.float32)[order], np.concatenate(parts)[order]


@dataclass(frozen=True)
class Motion:
    dx: float
    dy: float
    inliers: int
    transform: tuple = ()
    ground: bool = False

    @property
    def distance(self):
        return math.hypot(self.dx, self.dy)

    def project(self, x, y):
        if self.ground:
            fx, fy = (float(p) for p in FOOT)
            scale = max(.3, 1. + PERSPECTIVE*(y-fy))
            u, v = (x-fx)/scale - self.dx, (y-fy)/scale - self.dy
            ratio = max(.3, 1. - PERSPECTIVE*v)
            return fx + u/ratio, fy + v/ratio
        if not self.transform:
            return x - self.dx, y - self.dy
        a, b, c, d, e, f = self.transform
        return a*x + b*y + c, d*x + e*y + f


class GroundTracker:
    """从两次站定的画面估算人物走过的距离，方向与背景的运动相反。"""

    def __init__(self):
        self.sift = GroundSift(1100, contrastThreshold=.018)
        self.mask = np.zeros((720, 1280), np.uint8)
        self.mask[95:655, 66:1145] = 255
        self.mask[238:469, 518:761] = 0
        self.mask[450:, 855:] = 0
        self.mask[410:, :360] = 0
        self.maps = self._overhead_maps()
        mapped = cv2.remap(self.mask, *self.maps, cv2.INTER_LINEAR)
        self.excluded = cv2.erode(mapped, np.ones((2*PATCH_RADIUS+1,)*2, np.uint8)) < 253
        self.anchors = [(x, y) for y in range(98, 497, 39) for x in range(54, 742, 46)
                        if not self.excluded[y, x]]

    @staticmethod
    def _overhead_maps():
        # 依据横向实测位移随屏幕高度的变化，近似还原地面俯视坐标。
        # 人物、树冠等离地部分会有偏差，后面只采用多处分散的共同位移。
        y, x = np.mgrid[:544, :800].astype(np.float32)
        y, x = (y-364.)*2., (x-400.)*2.
        scale = 1. - PERSPECTIVE*y
        return FOOT[0]+x/scale, FOOT[1]+y/scale

    def _overhead(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        top = cv2.remap(gray, *self.maps, cv2.INTER_LINEAR).astype(np.float32)
        return cv2.GaussianBlur(top, (5, 5), .8) - cv2.GaussianBlur(top, (0, 0), 5.)

    def ground_shift(self, before, after):
        # 暗草丛、沙地等常没有足够锐利的关键点。用局部纹理独立配准，丢弃重复图案的歧义峰。
        first, second = self._overhead(before), self._overhead(after)
        origins, shifts = [], []
        r = PATCH_RADIUS
        for x, y in self.anchors:
            template = first[y-r:y+r+1, x-r:x+r+1]
            if np.std(template) < .55:
                continue
            x0, x1 = max(x-202, r), min(800-r, x+203)
            y0, y1 = max(y-138, r), min(544-r, y+139)
            scores = cv2.matchTemplate(second[y0-r:y1+r, x0-r:x1+r], template, cv2.TM_CCOEFF_NORMED)
            scores[self.excluded[y0:y1, x0:x1]] = 0
            _, best, _, (i, j) = cv2.minMaxLoc(scores)
            if best < .65:
                continue
            scores[max(0, j-8):j+9, max(0, i-8):i+9] = 0
            if best - np.max(scores) < .06:
                continue
            origins.append((x, y))
            shifts.append(((x-x0-i)*2, (y-y0-j)*2))
        if len(shifts) < 7:
            return None
        steps = np.asarray(shifts, dtype=np.float32)
        agree = np.linalg.norm(steps[:, None] - steps[None, :], axis=2) <= 10.
        vote = agree[np.argmax(agree.sum(axis=1))]
        if vote.sum() < max(7, .36*len(steps)):
            return None
        width, height = np.ptp(np.asarray(origins)[vote], axis=0)
        if width < 90 or height < 70:
            return None
        dx, dy = np.median(steps[vote], axis=0)
        return Motion(float(dx), float(dy), int(vote.sum()), ground=True)

    @staticmethod
    def landmark_shift(origin, candidates, swipe):
        # 水面纹理随波浪漂移。只在同一实体相对摇杆反向移动且没有第二个合理解时采用它。
        def ground(target):
            depth = 1.+PERSPECTIVE*(target.y-417)
            return (target.x-640)/depth, (target.y-417)/depth

        sx, sy, duration = swipe
        x, y = ground(origin)
        plausible = []
        for candidate in candidates:
            u, v = ground(candidate)
            dx, dy = x-u, y-v
            distance = math.hypot(dx, 1.42*dy)
            if not 22 < distance < duration*.40+12:
                continue
            if (sx*dx+sy*dy*1.42) < .82*distance*math.hypot(sx, sy):
                continue
            plausible.append(Motion(dx, dy, 1, ground=True))
        return plausible[0] if len(plausible) == 1 else None

    def features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.sift.extract(gray, self.mask)

    @staticmethod
    def estimate(a, b):
        pa, da = a
        pb, db = b
        if len(pa) < 10 or len(pb) < 10:
            return None
        matches = cv2.BFMatcher().knnMatch(da, db, k=2)
        pairs = [(m.queryIdx, m.trainIdx) for m, n in matches if m.distance < n.distance * .72]
        if len(pairs) < 10:
            return None
        first, second = np.array(pairs).T
        src, dst = pa[first], pb[second]
        # 近景、地面、树冠与雨雪会同时移动。只接纳足够分散、符合相同相机平移的匹配。
        matrix, mask = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=9.,
                                             maxIters=1000, confidence=.99, refineIters=10)
        if matrix is None:
            return None
        good = src[mask.ravel().astype(bool)]
        if len(good) < max(9, len(src) * .28):
            return None
        if np.ptp(good[:, 0]) < 135 or np.ptp(good[:, 1]) < 58:
            return None
        if not (.55 < np.linalg.det(matrix[:, :2]) < 1.9 and np.max(np.abs(matrix[:, :2] - np.eye(2))) < .46):
            return None
        dx, dy = FOOT - matrix[:, :2] @ FOOT - matrix[:, 2]
        return Motion(float(dx), float(dy), len(good), tuple(matrix.ravel().tolist()))


class PatrolPath:
    """只在本次传送内估算轨迹。地图边界、障碍物或丢失跟踪时，限制沿同一方向的重复尝试。"""

    def __init__(self):
        self.x = self.y = 0.
        self.stuck = self.lost = 0
        self.speed = .235
        self.history = [(0., 0.)]
        self.avoid = []
        self.blocked = []

    def observe(self, motion, dx, dy, duration):
        if motion is None:
            self.lost += 1
            return
        self.lost = 0
        self.x += motion.dx
        self.y += motion.dy
        self.history.append((self.x, self.y))
        self.avoid = [(p, q, until) for p, q, until in self.avoid if until > len(self.history)]
        along = (motion.dx * dx + motion.dy * 1.42 * dy) / math.hypot(dx, dy)
        self.stuck = self.stuck + 1 if along < max(12., duration * .048) else 0
        if self.stuck:
            self.blocked.append(math.atan2(dy, dx))
        else:
            self.blocked.clear()
        if not self.stuck and duration >= 420:
            self.speed = .7 * self.speed + .3 * min(.38, max(.13, along / duration))

    def world(self, target):
        return self.x + target.x - 640, self.y + target.y - 417

    def skip(self, target):
        x, y = self.world(target)
        self.avoid.append((x, y, len(self.history) + 10))

    def allowed(self, target):
        x, y = self.world(target)
        return all(math.hypot(x - a, (y - b) * 1.42) > 125 for a, b, _ in self.avoid)

    def steer(self, dx, dy, *, maximum=1300):
        length = max(1., math.hypot(dx, dy))
        if length < 5:
            raise ValueError("移动方向不明确")
        return (round(135 * dx / length), round(135 * dy / length),
                max(210, min(maximum, round(length / self.speed + 20))))

    def approach(self, target):
        # 远处地面有透视压缩。先走一小段再看，目标可能已被角色遮挡或有家具阻路。
        dx, dy = target.x - 640, (target.y - 417) * 1.42
        pace = .83 if target.distance > 180 else .72
        return self.steer(dx * pace, dy * pace)

    def follow_resource(self, target):
        # 正面接近时头顶恰好挡住木桶和地面光柱，留出半个人身位，从侧面靠近观察。
        dx, dy = target.x-640, (target.y-434)*1.42
        if abs(dx) < 98 and dy < -62:
            dx -= math.copysign(81, dx)
        if math.hypot(dx, dy) < 7:
            dx, dy = 40., 0.
        return self.steer(dx*.82, dy*.90, maximum=980 if self.lost else 1200)

    def explore(self, preferred):
        # 候选方向上估算下一步与已走区域的距离。受阻时尝试绕行，优先选择尚未覆盖的一侧。
        base = math.atan2(preferred[1], preferred[0])
        turns = (0, 1, -1, 2, -2, 3, -3, 4)
        steps = []
        for turn in turns:
            angle = base + turn * math.pi / 4
            dx, dy = 320 * math.cos(angle), 320 * math.sin(angle)
            gap = min(math.hypot(self.x + dx - x, (self.y - y) * 1.42 + dy)
                      for x, y in self.history[-30:])
            # 一旦撞墙，按实际受阻的方向排除整片扇区。不能只换相对方向后又撞回同一处。
            separation = min((1 - math.cos(angle - failed) for failed in self.blocked), default=0.)
            steps.append((gap - 42 * abs(turn) + separation * 220, dx, dy))
        _, dx, dy = max(steps, key=lambda p: p[0])
        return self.steer(dx, dy)
