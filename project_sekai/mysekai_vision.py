from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np

from .mysekai_pages import _white_parts


@dataclass(frozen=True)
class Target:
    x: int
    y: int
    score: float

    @property
    def distance(self):
        return math.hypot(self.x - 640, (self.y - 417) * 1.42)


@lru_cache(maxsize=1)
def _dash_masks():
    y, x = np.mgrid[:120, :129]
    distance = np.hypot(x-66., y-62.5)
    return ((36.8 < distance) & (distance < 38.7), distance < 33.,
            (53.6 < distance) & (distance < 57.2))


def dash_state(frame):
    """白色单圈表示步行，青色双圈表示跑步。判据不足时不能把未知状态当作步行。"""
    if frame is None or frame.shape[:2] != (720, 1280):
        return None
    part = frame[566:686, 886:1015]
    rim, body, outer = _dash_masks()
    for running, low, high in ((False, (225, 225, 225), (255, 255, 255)),
                               (True, (202, 215, 130), (255, 255, 189))):
        mask = cv2.inRange(part, low, high) != 0
        # 海边的浅色浪花、工具图标和白色弹窗有时也带弧线，同时检查小人头部和身体轮廓。
        if (mask[rim].mean() > .91 and mask[43:55, 74:85].mean() > .94
                and .166 < mask[body].mean() < .32
                and (not running or mask[outer].mean() > .59)):
            return running
    return None


@lru_cache(maxsize=24)
def _beam_template(x, y):
    # 光束从堆顶向上变细，地面有一小片光晕。远处缩小，画面两侧向外倾斜。
    scale = .71 + y / 960.
    w, h = round(24 * scale), round(41 * scale)
    v, u = np.mgrid[-h:h // 4, -w:w+1].astype(np.float32) * (2. / scale)
    u += v * ((x - 640.) / 2100.)
    beam = np.exp(-.5 * (u / np.maximum(1.7, 4.8 + v / 22.)) ** 2 - (v / 49.) ** 2)
    glow = np.exp(-.5 * (u / 17.) ** 2 - (v / 19.) ** 2)
    shape = np.minimum(1., beam + .67 * glow) * np.clip((5. - v) / 6., 0., 1.)
    return shape.astype(np.float32), w, h


def _long_beam(gray, x, y):
    # 流星群会出现悬浮的亮点和三角光片，连续两帧都可能静止。沿实际透视方向验证发光柱的长度。
    scale = .71 + y/960.
    hits = 0
    for h in range(20, 93, 8):
        row = round(y-scale*h)
        center = round(x+scale*h*(x-640)/2100)
        if row < 4 or center < 28 or center > 1251:
            continue
        profile = gray[row-3:row+4, center-26:center+27].mean(axis=0)
        side = max(profile[4:13].mean(), profile[40:49].mean())
        if profile[20:33].max() - side > 10:
            hits += 1
    return hits >= 6


def beams(frame, threshold=.7):
    # 局部去均值并按对比度归一化，避开对天空、地面色相和天气亮度的依赖。
    gray = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), .65).astype(np.float32)
    found = []
    for cy in (160, 390, 620):
        for cx in (128, 384, 640, 896, 1152):
            kernel, w, h = _beam_template(cx, cy)
            x0, y0 = max(0, cx // 2 - 69 - w), max(0, cy // 2 - 62 - h)
            roi = gray[y0:cy // 2 + 62 + h // 4, x0:cx // 2 + 69 + w]
            scores = cv2.matchTemplate(roi, kernel, cv2.TM_CCOEFF_NORMED)
            peaks = (scores >= threshold) & (scores == cv2.dilate(scores, np.ones((9, 9), np.uint8)))
            for iy, ix in zip(*np.nonzero(peaks)):
                x, y = x0 + int(ix) + w, y0 + int(iy) + h
                if (x > 449 and y > 232) or (x > 590 and y < 168) or (x < 145 and y < 51):
                    continue
                if 260 < x < 380 and 135 < y < 225:
                    continue
                # 暗纹与竖直细枝不应单独触发靠近。中心、两侧和光束底部都需有亮度差。
                top = float(np.mean(gray[y-6:y-1, x-1:x+2]))
                sides = max(float(gray[y-10:y, x-w:x-w//2].mean()),
                            float(gray[y-10:y, x+w//2:x+w].mean()))
                if top - sides < 21 or top - float(gray[y+4:y+8, x-3:x+4].mean()) < 13:
                    continue
                found.append(Target(x * 2, y * 2 + round(11 + y * .045), float(scores[iy, ix])))
    full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    result = []
    for target in sorted(found, key=lambda t: -t.score):
        if (all(math.hypot(t.x - target.x, t.y - target.y) > 38 for t in result)
                and _long_beam(full, target.x, round((target.y-11)/1.0225))):
            result.append(target)
    return sorted(result, key=lambda t: t.distance)


def hand_button(frame):
    # 核对圆环、手掌和两颗星的相对位置，禁止把斧头、镐子、奔跑等其他圆形按钮当作采集。
    parts = _white_parts(frame, (970, 450, 1180, 622))
    for x, y, w, h, area in parts:
        if not (96 <= w <= 104 and 96 <= h <= 104 and 760 <= area <= 1270):
            continue
        def piece(dx, dy, width, height, low, high, x=x, y=y):
            return any(abs(a-x-dx) <= 3 and abs(b-y-dy) <= 3 and abs(c-width) <= 3
                       and abs(d-height) <= 3 and low <= mass <= high
                       for a, b, c, d, mass in parts)
        if (piece(23, 27, 55, 36, 760, 1060) and piece(17, 60, 10, 10, 26, 62)
                and piece(30, 64, 15, 15, 75, 120)):
            return int(970 + x + w//2), int(450 + y + h//2)
    return None


def energy(frame, center=(734, 327)):
    # 天气只影响场景。闪电图标和三条同心取样线共同确认体力环，未出现时不推测剩余值。
    x, y = center
    bolt = _white_parts(frame, (x-14, y-17, x+14, y+18))
    if not any(11 <= w <= 17 and 17 <= h <= 23 and 100 <= area <= 160 for _, _, w, h, area in bolt):
        return None
    angles = np.deg2rad(np.arange(2, 360, 3))
    radius = np.array([26, 31, 36])[:, None]
    pixels = frame[np.rint(y - radius * np.cos(angles)).astype(int),
                   np.rint(x + radius * np.sin(angles)).astype(int)].astype(np.int16)
    bright = np.max(np.abs(pixels - (255, 237, 102)), axis=2) < 28
    valid = np.minimum(angles % (np.pi/5), np.pi/5 - angles % (np.pi/5)) > .055
    return float(np.mean(bright[:, valid]))
