from __future__ import annotations

import math

import cv2
import numpy as np

from .chart_catalog import _write_atomic
from .diagnostics import enabled
from .mysekai_atlas import CENTER, NORMAL, OVERHEAD, PIXEL_SCALE, rotation
from .mysekai_pages import SITES


# 按屏幕高度避开摇杆、人物和右侧交互按钮。回放视野和离线路线评估共用同一组边界。
VIEW_STRIPS = (
    (75, 129, 305, 1150),
    (129, 335, 78, 1150),
    (335, 353, 480, 1150),
    (353, 425, 480, 917),
    (425, 645, 480, 845),
)
PLAYER_AREA = (523, 210, 764, 468)


def view_mask(poses, nodes):
    """估算路网点在俯拍下是否落入未被固定界面遮挡的区域。树木和建筑仍可能挡住物品。"""
    samples = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    points = np.asarray(nodes, dtype=np.float64).reshape(-1, 2)
    angle = np.deg2rad(samples[:, 2:3])
    c, s = np.cos(angle), np.sin(angle)
    delta = points[None, :, :] - samples[:, None, :2]
    u = delta[:, :, 0]*c + delta[:, :, 1]*s
    v = delta[:, :, 1]*c - delta[:, :, 0]*s
    x, y = OVERHEAD.screen(u, v)
    mask = np.zeros(x.shape, bool)
    for top, bottom, left, right in VIEW_STRIPS:
        mask |= (y >= top) & (y <= bottom) & (x >= left) & (x <= right)
    x0, y0, x1, y1 = PLAYER_AREA
    return mask & ~((x > x0) & (x < x1) & (y > y0) & (y < y1))


def route_visibility(segments, nodes):
    # 只在同一次按住摇杆的连续定位中累计，不将传送、中断或两次转向前后的画面拼成一对。
    seen = np.zeros(len(nodes), bool)
    for segment in segments:
        rows = segment["path"]
        if len(rows) < 2:
            continue
        mask = view_mask([p["pose"] for p in rows], nodes)
        stamps = np.array([p.get("t", segment["t"]) for p in rows])
        dt = np.diff(stamps)
        pairs = (dt > 0.) & (dt <= .6)
        seen |= (mask[:-1] & mask[1:] & pairs[:, None]).any(axis=0)
    return seen


class Footprint:
    """把本次真正看过的地面拼入回放。只用于诊断，不能反过来作为地图或寻路依据。"""

    WIDTH = 800
    EXTENT = 8000

    def __init__(self):
        self.layers = {}
        self.last = {}
        self.masks = {}
        self.failed = False

    def observe(self, site, frame, pose, camera, unit):
        if not enabled() or self.failed or site not in SITES:
            return
        # 保留有限分辨率的拼图，不存整段原始视频，也不让诊断失败打断摇杆释放。
        try:
            previous = self.last.get(site)
            if previous and pose.distance(previous) < 148. and abs(pose.yaw-previous.yaw) < 24.:
                return
            self.add(site, frame, pose, camera, unit)
            self.last[site] = pose
        except (cv2.error, MemoryError, ValueError, OverflowError):
            self.failed = True

    def add(self, site, frame, pose, camera, unit):
        if site not in self.layers:
            self.layers[site] = np.zeros((self.WIDTH, self.WIDTH, 4), np.uint8)
        layer = self.layers[site]
        scale = self.WIDTH/self.EXTENT
        x, y = np.array((pose.x, pose.y))*scale+self.WIDTH/2
        if not (0 < x < self.WIDTH and 0 < y < self.WIDTH):
            return
        if camera.projection not in self.masks:
            v, u = np.indices(camera.mask.shape, np.float32)
            d = np.hypot(u-CENTER[0], v-CENTER[1])/PIXEL_SCALE
            edge = cv2.distanceTransform(camera.mask, cv2.DIST_L2, 3)
            reliability = np.minimum(1., edge/13.) * np.exp(-.5*(d/525.)**2)
            if camera.projection == NORMAL:
                reliability *= .77
            self.masks[camera.projection] = np.uint8(255*reliability)
        view = cv2.cvtColor(camera.top(frame), cv2.COLOR_BGR2BGRA)
        view[:, :, 3] = self.masks[camera.projection]
        limit = math.ceil(1490*unit*scale)
        left, top = max(0, int(x)-limit), max(0, int(y)-limit)
        dest = layer[top:int(y)+limit, left:int(x)+limit]
        basis = rotation(pose.yaw)*(scale*unit/PIXEL_SCALE)
        matrix = np.column_stack([basis, [x-left, y-top]-basis@CENTER])
        tile = cv2.warpAffine(view, matrix, (dest.shape[1], dest.shape[0]), flags=cv2.INTER_LINEAR)
        better = (tile[:, :, 3] > 28) & (tile[:, :, 3] > dest[:, :, 3])
        dest[better] = tile[better]

    def save(self, directory):
        if not enabled() or self.failed:
            return {}
        result = {}
        for site, layer in self.layers.items():
            if not layer[:, :, 3].any():
                continue
            # 透明处代表未观察的区域。抹掉重叠权重，保留未覆盖的缺口。
            scene = layer.copy()
            scene[:, :, 3] = np.clip((scene[:, :, 3].astype(np.int16)-28)*8, 0, 255)
            try:
                ok, encoded = cv2.imencode(".webp", scene, [cv2.IMWRITE_WEBP_QUALITY, 83])
            except cv2.error:
                continue
            if not ok:
                continue
            _write_atomic(directory / (site+"-terrain.webp"), encoded.tobytes())
            result[site] = self.EXTENT
        return result
