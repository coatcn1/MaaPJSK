from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from .mysekai_motion import GroundSift, PERSPECTIVE


# 地面坐标以传送点为原点，单位为角色脚边地面投影的一像素。朝向是当前画面相对底图的转角。
VERTICAL_SCALE = 1.745
FOOT_X = 640
FOOT_Y = 417
PIXEL_SCALE = .265
SHAPE = (416, 510)
CENTER = np.array((SHAPE[1]*.5, SHAPE[0]*.71), dtype=np.float32)
ATLAS_VERSION = 2


def wrap(deg):
    return (deg + 180.) % 360. - 180.


def rotation(deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array(((c, -s), (s, c)), dtype=np.float32)


@dataclass(frozen=True)
class Projection:
    foot: float
    k: float
    sx: float
    sy: float

    def ground(self, x, y):
        scale = max(.3, 1.+self.k*(y-self.foot))
        return self.sx*(x-FOOT_X)/scale, self.sy*(y-self.foot)/scale

    def screen(self, u, v):
        y = v/self.sy
        ratio = np.maximum(.3, 1.-self.k*y)
        return FOOT_X + (u/self.sx)/ratio, self.foot + y/ratio


# 同一落地点向下拖动到俯拍上限，用两种视角中共同可见的地面点测量。
NORMAL = Projection(FOOT_Y, PERSPECTIVE, 1., VERTICAL_SCALE)
OVERHEAD = Projection(376., .00032, 1.025, 1.082)


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

    def vector(self, dx, dy):
        radians = math.radians(self.yaw)
        c, s = math.cos(radians), math.sin(radians)
        return c*dx - s*dy, s*dx + c*dy

    def world(self, u, v):
        x, y = self.vector(u, v)
        return self.x+x, self.y+y

    def local(self, x, y):
        dx, dy = x-self.x, y-self.y
        radians = math.radians(self.yaw)
        c, s = math.cos(radians), math.sin(radians)
        return c*dx+s*dy, -s*dx+c*dy

    def project(self, x, y, projection=NORMAL):
        return self.world(*projection.ground(x, y))

    def screen(self, x, y, projection=NORMAL):
        return projection.screen(*self.local(x, y))

    def compose(self, other):
        return Pose(*self.world(other.x, other.y), wrap(self.yaw+other.yaw))

    def distance(self, other):
        return math.hypot(self.x-other.x, self.y-other.y)

    def data(self):
        return [round(self.x, 1), round(self.y, 1), round(self.yaw, 2)]


@dataclass(frozen=True)
class Features:
    points: np.ndarray
    vectors: np.ndarray

    def __len__(self):
        return len(self.points)


@dataclass(frozen=True)
class Fix:
    pose: Pose
    support: int
    span: float
    error: float
    scale: float
    reference: int = -1

    @property
    def quality(self):
        return self.support * min(1., self.span / 650.) / (1.+self.error*.09)


class TerrainCamera:
    """把透视地面摊平，去掉界面和人物后用局部对比度提取纹理，保留地标的方向信息。"""

    def __init__(self, projection=NORMAL):
        self.projection = projection
        y, x = np.indices(SHAPE, dtype=np.float32)
        x, y = projection.screen((x-CENTER[0])/PIXEL_SCALE, (y-CENTER[1])/PIXEL_SCALE)
        self.maps = cv2.convertMaps(x, y, cv2.CV_16SC2)
        self.mask = ((y > 89) & (y < 676) & (x > 38) & (x < 1169)
                     & ~((x > 523) & (x < 757) & (y > 236) & (y < 471))
                     & ~((x > 853) & (y > 448)) & ~((x < 435) & (y > 348))).astype(np.uint8)*255
        if projection == OVERHEAD:
            self.mask = ((y > 49) & (y < 697) & (x > 23) & (x < 1188)
                         & ~((x < 285) & (y < 98)) & ~((x > 547) & (x < 733) & (y > 256) & (y < 441))
                         & ~((x > 860) & (y > 444)) & ~((x < 442) & (y > 337))).astype(np.uint8)*255
        self.sift = GroundSift(1900, contrastThreshold=.013, edgeThreshold=12)
        self.contrast = cv2.createCLAHE(clipLimit=5., tileGridSize=(18, 14))

    def top(self, frame):
        return cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)

    def extract(self, frame, *, moving=False):
        gray = self.top(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        points, vectors = self.sift.extract(self.contrast.apply(gray), self.mask, moving=moving)
        if vectors is None:
            return Features(np.empty((0, 2), np.float32), np.empty((0, 128), np.float32))
        points = (points - CENTER)/PIXEL_SCALE
        # RootSIFT 抑制单个高亮轮廓对描述子的支配。量化仅用于本地地图存储。
        vectors = np.sqrt(vectors / (np.sum(vectors, axis=1, keepdims=True) + 1e-6))
        return Features(points, vectors)

    def ground_flow(self, previous, frame, max_shift, direction):
        """短距离俯拍跟踪。仅给行走中的转向使用，停步和传送仍需完整配准。"""
        if self.projection != OVERHEAD or previous is None or direction is None:
            return None
        # 缩小有效区域，防止人物、摇杆、互动图标的边缘进入光流窗口。
        roi = np.s_[170:396, 86:419]
        mask = cv2.erode(self.mask, np.ones((11, 11), np.uint8))[roi]
        active = mask > 0
        old = self.top(cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY))[roi]
        # 纯沙地的重复图案有时能把位移匹配到反方向。缺少细节时直接交还给地标匹配。
        if np.count_nonzero((np.abs(cv2.Laplacian(old, cv2.CV_32F)) > 12) & active) < 660:
            return None
        points = cv2.goodFeaturesToTrack(old, 190, .006, 8, mask=mask, blockSize=5)
        if points is None or len(points) < 40:
            return None
        new = self.top(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))[roi]

        def detail(image):
            return (image.astype(np.float32) - cv2.GaussianBlur(image, (11, 11), 2.)) * active

        # 相位相关只给出搜索中心，局部纹理必须能正向跟踪并反向返回原来的点。
        shift, response = cv2.phaseCorrelate(detail(old), detail(new))
        if not (response >= .13 and math.hypot(*shift) <= max_shift*PIXEL_SCALE+3):
            return None
        u, v = -shift[0]/PIXEL_SCALE, -shift[1]/PIXEL_SCALE
        along = u*direction[0]+v*direction[1]
        lateral = u*direction[1]-v*direction[0]
        if along < -24. or abs(lateral) > max(52., .46*along):
            return None
        guess = points + np.asarray(shift, np.float32)
        x, y = np.rint(guess[:, 0]).astype(np.int32).T
        h, w = new.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        inside &= active[y.clip(0, h-1), x.clip(0, w-1)]
        points, guess = points[inside], guess[inside]
        if len(points) < 39:
            return None
        args = dict(winSize=(15, 15), maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                    criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 10, .025))
        moved, forward, err = cv2.calcOpticalFlowPyrLK(old, new, points, guess, **args)
        back, reverse, err_back = cv2.calcOpticalFlowPyrLK(new, old, moved, points.copy(), **args)
        delta = (points[:, 0] - moved[:, 0])/PIXEL_SCALE
        valid = ((forward * reverse).ravel().astype(bool) & (err.ravel() < 11.) & (err_back.ravel() < 11.)
                 & (np.linalg.norm(back[:, 0]-points[:, 0], axis=1) < .8)
                 & (np.linalg.norm(delta-(u, v), axis=1) < 9.))
        if valid.sum() < 39:
            return None
        center = np.median(delta[valid], axis=0)
        valid &= np.linalg.norm(delta-center, axis=1) < 4.6
        support = int(valid.sum())
        if support < max(39, .52*len(points)):
            return None
        # 单个飘动的树冠或水波不能独占位移证据。
        cells = np.unique(np.floor(points[valid, 0]/23.), axis=0)
        spread = np.ptp(points[valid, 0], axis=0)/PIXEL_SCALE
        if len(cells) < 12 or min(spread) < 190. or max(spread) < 410.:
            return None
        result = np.median(delta[valid], axis=0)
        error = float(np.median(np.linalg.norm(delta[valid]-result, axis=1)))
        if error > 1.25 or math.hypot(*result) > max_shift:
            return None
        pose = Pose(float(result[0]), float(result[1]), 0.)
        return Fix(pose, support, float(np.sqrt(spread.prod())), error, 1.)


def correspond(reference, view, ratio=.79):
    if min(len(reference), len(view)) < 8:
        return reference.points[:0], view.points[:0]
    pairs = cv2.BFMatcher().knnMatch(view.vectors, reference.vectors, k=2)
    indices = [(m.trainIdx, m.queryIdx) for m, n in pairs if m.distance < ratio*n.distance and m.distance < .57]
    if len(indices) < 8:
        return reference.points[:0], view.points[:0]
    i, j = np.asarray(indices).T
    return reference.points[i], view.points[j]


def register(reference, view, *, heading=None, max_shift=None, minimum=14, max_scale_error=.055,
             direction=None):
    # 相邻帧和跨次定位使用同一几何检验。重复草地会产生相距很远的相似图案，
    # 有先验时先移除本步不可能到达的匹配，再估计旋转和平移。
    a, b = correspond(reference, view)
    if len(a) < minimum:
        return None
    if heading is not None and max_shift is not None:
        delta = a - b @ rotation(heading).T
        nearby = np.linalg.norm(delta, axis=1) < max_shift+54.
        if direction is not None:
            # 浅滩有间距约 250 的重复水纹，错误的一簇有时比真地标还多。
            # 只剔除明显逆行或横跳的匹配，转弯惯性和停滞仍由实际图像判断。
            vx, vy = direction
            along = delta[:, 0]*vx + delta[:, 1]*vy
            lateral = delta[:, 0]*vy - delta[:, 1]*vx
            nearby &= (along > -65.) & (np.abs(lateral) <= np.maximum(96., .94*along))
        a, b = a[nearby], b[nearby]
        if len(a) < minimum:
            return None
    matrix, mask = cv2.estimateAffinePartial2D(b, a, method=cv2.RANSAC, ransacReprojThreshold=12.,
                                               maxIters=900, confidence=.999, refineIters=10)
    if matrix is None:
        return None
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    if abs(scale-1.) > max_scale_error or (heading is not None and abs(wrap(angle-heading)) > 2.8):
        return None
    good = mask[:, 0] != 0
    if np.count_nonzero(good) < max(minimum, .14*len(a)):
        return None
    # 同一叶尖或雨滴周围多个重复关键点不能形成足够的地图支持。
    ground = b[good]
    spread = np.ptp(ground, axis=0)
    cells = np.unique(np.floor(ground/105.), axis=0)
    if len(cells) < 6 or min(spread) < 148 or max(spread) < 285:
        return None
    shift = matrix[:, 2]
    if max_shift is not None and np.linalg.norm(shift) > max_shift:
        return None
    error = np.median(np.linalg.norm(ground @ matrix[:, :2].T + shift - a[good], axis=1))
    if error > 7.:
        return None
    pose = Pose(float(shift[0]), float(shift[1]), float(angle))
    return Fix(pose, len(ground), float(np.sqrt(spread[0]*spread[1])), float(error), scale)


def track_translation(reference, view, max_shift, direction=None, *, layered=False):
    """林下裸露的地面窄，仅相邻帧且镜头朝向固定时允许用一致的平移恢复跟踪。"""
    a, b = correspond(reference, view, ratio=.89)
    d = a-b
    feasible = np.linalg.norm(d, axis=1) <= max_shift
    if direction is not None:
        # 沙滩纹理会按固定间距重复。只作相邻帧筛选，保留原地不动的匹配，不能用摇杆方向推算里程。
        vx, vy = direction
        along = d[:, 0]*vx+d[:, 1]*vy
        lateral = d[:, 1]*vx-d[:, 0]*vy
        feasible &= (along > -32.) & (np.abs(lateral) < np.maximum(59., .57*along))
    d, b = d[feasible], b[feasible]
    if len(d) < 13:
        return None
    # 相近特征只算同一处地标。拒绝两簇互相冲突的运动，例如高大树冠挡住整个地面。
    clusters = []
    for phase in (0., 9.):
        bins, counts = np.unique(np.floor((d+phase)/18.), axis=0, return_counts=True)
        for i in counts.argsort()[-3:]:
            if counts[i] < 5:
                continue
            center = (bins[i]+.5)*18.-phase
            nearby = d[np.linalg.norm(d-center, axis=1) < 14.]
            if len(nearby) < 9:
                continue
            center = np.median(nearby, axis=0)
            good = np.linalg.norm(d-center, axis=1) < 5.
            points = b[good]
            if len(points) < 9:
                continue
            cells = len(np.unique(np.floor(points/78.), axis=0))
            clusters.append((cells, len(points), center, good))
    if not clusters:
        return None
    cells, count, center, good = max(clusters, key=lambda entry: entry[:2])
    if cells < 6 or count < max(13, .22*len(d)):
        return None
    conflicts = [(n, pos) for other, n, pos, _ in clusters
                 if other >= cells*.63 and np.linalg.norm(pos-center) > 18.]
    if conflicts:
        # 俯拍树梢离镜头更近，会沿相同方向比地面移动得快。仅在松杆后的双向复核中，
        # 允许明确占优的低速地面层；非同向、点数接近或第三个运动方向仍视为歧义。
        length = np.linalg.norm(center)
        if not (layered and cells >= 16 and count >= 55 and length >= 60.):
            return None
        for n, pos in conflicts:
            ratio = np.dot(pos, center)/(length*length)
            if n*2 > count or not 1.20 <= ratio <= 1.65 or np.linalg.norm(pos-ratio*center) > 6.:
                return None
    spread = np.ptp(b[good], axis=0)
    if min(spread) < 90 or max(spread) < 184:
        return None
    x, y = np.median(d[good], axis=0)
    error = float(np.median(np.linalg.norm(d[good]-(x, y), axis=1)))
    if error > 2.8:
        return None
    return Fix(Pose(float(x), float(y), 0.), count, float(np.sqrt(spread.prod())), error, 1.)


def _edge_features(frame):
    # 屏幕边缘经常有一小块未被树冠遮住的地面。此处加密采样，只在松开摇杆后使用。
    scale = .55
    size = (704, 396)
    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(clipLimit=3., tileGridSize=(23, 14)).apply(gray)
    # 屏蔽人物和固定按钮。右下角的采集按钮只在靠近时出现，按实际白色图标与轮廓扩张遮罩。
    marks = cv2.resize(cv2.inRange(frame, (234, 234, 234), (255, 255, 255)), size, interpolation=cv2.INTER_AREA)
    mask = cv2.compare(cv2.dilate(marks, np.ones((19, 19), np.uint8)), 0, cv2.CMP_EQ)
    for x, y, u, v in ((0, 0, 187, 101), (1190, 0, 1280, 400), (525, 250, 743, 435),
                       (92, 365, 378, 654), (887, 555, 1018, 694)):
        mask[int(y*scale):int(v*scale), int(x*scale):int(u*scale)] = 0
    points, vectors = GroundSift(3600, contrastThreshold=.011).extract(gray, mask)
    if vectors is None:
        return Features(np.empty((0, 2), np.float32), np.empty((0, 128), np.float32))
    x, y = points.T/scale
    ratio = 1.+OVERHEAD.k*(y-OVERHEAD.foot)
    points = np.column_stack((OVERHEAD.sx*(x-FOOT_X)/ratio, OVERHEAD.sy*(y-OVERHEAD.foot)/ratio))
    return Features(points, np.sqrt(vectors / (vectors.sum(axis=1, keepdims=True)+1.e-6)))


def edge_translation(previous, current, max_shift, direction):
    """只有相机俯仰、朝向不变且同一段移动结束后，才可以用两帧边缘地面复核位移。"""
    if previous is None or current is None or direction is None or previous is current:
        return None
    before, after = _edge_features(previous), _edge_features(current)
    forward = track_translation(before, after, max_shift, direction, layered=True)
    if not forward or forward.support < 24 or forward.span < 184. or forward.error > 2.15:
        return None
    if math.hypot(forward.pose.x, forward.pose.y) < 18.:
        return None
    backward = track_translation(after, before, max_shift, (-direction[0], -direction[1]), layered=True)
    if (not backward or backward.support < 20
            or math.hypot(forward.pose.x+backward.pose.x, forward.pose.y+backward.pose.y) > 4.):
        return None
    return forward


class TerrainAtlas:
    """落地、跨次重定位和沿途校正共用同一组地标。只保存几何描述，不保存游戏画面。"""

    def __init__(self, site):
        self.site = site
        self.poses = []
        self.features = []
        self.edges = set()

    def add(self, pose, features, parent=None):
        index = len(self.poses)
        if parent is not None:
            if parent < 0 or parent >= index or self.poses[parent].distance(pose) > 620:
                raise ValueError("未验证相邻位置，不连接两段地图")
            self.edges.add((parent, index))
        self.poses.append(pose)
        self.features.append(features)
        return index

    def locate(self, view, *, prior=None, landing=False, limit=5, station_zoom=False, extra_headings=False):
        if not self.poses or len(view) < 16:
            return None
        hint = Pose(0., 0., 0.) if landing else prior
        indices = range(len(self.poses))
        if hint is not None:
            nearest = sorted(indices, key=lambda i: hint.distance(self.poses[i]))
            indices = [i for i in nearest[:limit] if hint.distance(self.poses[i]) <= (485 if landing else 755)]
            if landing and extra_headings and indices:
                # 海滩距原点最近的几张底图朝向相同。保留原来的近邻和强匹配快路径，
                # 只在落点范围内补至多两个不同视角，不能拿远处的相似沙地做落点。
                for i in nearest[limit:]:
                    if len(indices) >= limit+2 or hint.distance(self.poses[i]) > 100.:
                        break
                    if all(abs(wrap(self.poses[i].yaw-self.poses[j].yaw)) > 10. for j in indices):
                        indices.append(i)
        candidates = []
        for order, i in enumerate(indices):
            key = self.poses[i]
            predicted = None if prior is None or landing else wrap(prior.yaw-key.yaw)
            # 遗迹站台的屋檐会迫使普通视角拉近。只有这一小片区域允许这种单向缩放，
            # 且必须由分散的地标验证。俯拍地图、其余场景和传送落点保持原来的尺度校验。
            roof = (station_zoom and self.site == "ruins" and not landing
                    and math.hypot(key.x-1610., key.y-1210.) < 720.)
            fix = register(self.features[i], view, heading=predicted, max_shift=1075 if hint else None,
                           max_scale_error=.37 if roof else .055)
            if not fix:
                continue
            pose = key.compose(fix.pose)
            if abs(fix.scale-1.) > .055 and (fix.scale > 1. or fix.support < 19 or fix.span < 440.
                                            or fix.error > 4.5 or math.hypot(pose.x-1610., pose.y-1210.) > 510.):
                continue
            if hint and hint.distance(pose) > (100 if landing else 310):
                continue
            # 同一行程未转镜头，配准只校正位置。逐帧叠加小角度误差会让长直线逐渐弯曲。
            if predicted is not None:
                pose = Pose(pose.x, pose.y, prior.yaw)
            candidate = Fix(pose, fix.support, fix.span, fix.error, fix.scale, i)
            # 补查的参考图仍须与此前找到的位置共同通过歧义检查。
            if hint is not None and order < limit and fix.support >= 70 and fix.span > 580 and fix.error < 4.5:
                return candidate
            candidates.append(candidate)
        if not candidates:
            return None
        best = max(candidates, key=lambda c: c.quality)
        peers = [c for c in candidates if best.pose.distance(c.pose) < 72 and abs(wrap(best.pose.yaw-c.pose.yaw)) < 3.]
        if any(c not in peers and c.quality >= .57*best.quality for c in candidates):
            return None
        if len(peers) == 1 and (best.support < (20 if hint else 43) or best.span < 334):
            return None
        return best

    def save(self, path, *, compact=False):
        if not self.features:
            raise ValueError("地图没有有效地标")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pts = np.concatenate([view.points for view in self.features])
        descriptors = np.concatenate([view.vectors for view in self.features])
        if compact:
            # 每两维压成一个字节，只随任务携带地标和已测道路，底图截图留在本地采样目录。
            packed = np.clip(np.rint(descriptors*52.), 0, 15).astype(np.uint8)
            vectors = (packed[:, ::2] << 4) | packed[:, 1::2]
        else:
            vectors = np.clip(np.rint(descriptors*510.), 0, 255).astype(np.uint8)
        lengths = np.asarray([len(frame) for frame in self.features], dtype=np.int32)
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, version=ATLAS_VERSION if compact else 1, site=self.site, lengths=lengths,
                                poses=np.asarray([p.data() for p in self.poses], dtype=np.float32),
                                points=pts.astype(np.float16),
                                vectors=vectors,
                                links=np.asarray(sorted(self.edges), dtype=np.int32).reshape(-1, 2))
        temporary.replace(path)

    @classmethod
    def load(cls, path, site):
        atlas = cls(site)
        with np.load(Path(path), allow_pickle=False) as z:
            version = int(z["version"])
            if version not in (1, ATLAS_VERSION) or str(z["site"]) != site:
                raise ValueError("定位地图区域或版本不符")
            coords, lengths, links = z["poses"], z["lengths"], z["links"]
            points, vectors = z["points"].astype(np.float32), z["vectors"]
            n = len(coords)
            if (not 1 <= n <= 1200 or coords.shape != (n, 3) or not np.isfinite(coords).all()
                    or not np.all(np.abs(coords) < 100000) or lengths.shape != (n,)
                    or not np.issubdtype(lengths.dtype, np.integer) or not np.all((0 <= lengths) & (lengths <= 2500))
                    or points.shape != (int(lengths.sum()), 2) or not np.isfinite(points).all()
                    or vectors.dtype != np.uint8 or vectors.shape != (len(points), 64 if version == 2 else 128)
                    or links.ndim != 2 or links.shape[1] != 2 or not np.issubdtype(links.dtype, np.integer)
                    or not np.all((links >= 0) & (links < n))):
                raise ValueError("无效的家园定位地图")
            if version == 2:
                vectors = np.stack((vectors >> 4, vectors & 15), axis=-1).reshape(-1, 128)
            start = 0
            for row, count in zip(coords, lengths):
                end = start + int(count)
                values = vectors[start:end].astype(np.float32)/(52. if version == 2 else 510.)
                atlas.add(Pose(*map(float, row)), Features(points[start:end], values))
                start = end
            for a, b in links:
                if atlas.poses[a].distance(atlas.poses[b]) > 620:
                    raise ValueError("家园路线有未经验证的跨越")
                atlas.edges.add((int(a), int(b)))
        return atlas
