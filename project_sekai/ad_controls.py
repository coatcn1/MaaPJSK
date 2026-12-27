from __future__ import annotations

from dataclasses import dataclass
import math
import unicodedata

import cv2
import numpy as np


@dataclass(frozen=True)
class AdControl:
    kind: str
    x: int
    y: int

    def agrees(self, other):
        return (other is not None and self.kind == other.kind
                and math.hypot(self.x-other.x, self.y-other.y) <= 5)


def _corners(frame):
    for x in (0, 1056):
        yield x, cv2.cvtColor(frame[:123, x:x+224], cv2.COLOR_BGR2GRAY)


def _cross_shape(mask):
    # 需要四个端点、中心连通和两条对角线，拒绝加号、三角形、字母及残留的倒计时。
    size = 31
    pixels = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0
    v, u = np.mgrid[:size, :size]
    diagonal = np.minimum(abs(u-v), abs(u+v-size+1))
    if np.mean(diagonal[pixels] <= 6) < .955 or np.mean(pixels[14:17, 14:17]) < .55:
        return False
    for x, y in ((0, 0), (0, 24), (24, 0), (24, 24)):
        if np.mean(pixels[y:y+7, x:x+7]) < .26:
            return False
    return all(np.mean(np.any(line & (abs(u-v) <= 3), axis=0)) >= .90
               for line in (pixels, pixels[::-1]))


def _isolated(gray, x, y, size):
    # 旧样本的关闭十字只有 13 像素，圆环和底色只差十余级亮度。
    # 通过周围空隙排除文案中的 x 和紧邻的按钮文字。
    radius = round(.95*size)
    if radius >= min(x, y, gray.shape[1]-x, gray.shape[0]-y):
        return False
    tile = gray[y-radius:y+radius+1, x-radius:x+radius+1].astype(np.int16)
    v, u = np.mgrid[-radius:radius+1, -radius:radius+1]
    edge = tile[np.hypot(u, v) >= size*.79]
    center = tile[radius-1:radius+2, radius-1:radius+2]
    return (np.ptp(np.percentile(edge, [6, 94])) < 44
            and abs(np.median(center) - np.median(edge)) > 76)


def crosses(frame):
    candidates = []
    for offset, gray in _corners(frame):
        for threshold in (104, 164, 215):
            for inverse in (False, True):
                mask = (gray < threshold) if inverse else (gray > threshold)
                _, labels, parts, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
                for index, part in enumerate(parts[1:], 1):
                    x, y, w, h, area = map(int, part)
                    if not (10 <= w <= 40 and abs(w-h) <= 2 and .12 < area/(w*h) < .59):
                        continue
                    cx, cy = x+w//2, y+h//2
                    if not (17 <= cy <= 102 and min(offset+cx, 1280-offset-cx) <= 157):
                        continue
                    if not _isolated(gray, cx, cy, w):
                        continue
                    component = (labels[y:y+h, x:x+w] == index).astype(np.uint8)
                    if _cross_shape(component):
                        candidate = AdControl("close", offset+cx, cy)
                        if not any(candidate.agrees(c) for c in candidates):
                            candidates.append(candidate)
    return candidates


def _disk_matches(gray, cx, cy, height, foreground, color):
    # 同一播放器在视频和落地页复用图标，圆片直径分别约 35 和 45 像素。
    for scale in (1.48, 1.88):
        radius = round(scale*height)
        span = math.ceil(radius*1.21)
        if span > min(cx, cy, gray.shape[1]-cx-1, gray.shape[0]-cy-1):
            continue
        v, u = np.mgrid[-span:span+1, -span:span+1]
        distance = np.hypot(u, v)/radius
        crop = gray[cy-span:cy+span+1, cx-span:cx+span+1].astype(np.float32)
        inside = (distance >= .65) & (distance < .83)
        beyond = (distance >= 1.11) & (distance < 1.21)
        rim = crop[inside]
        outside = crop[beyond]
        background = np.median(rim)
        if np.ptp(np.percentile(rim, [10, 90])) > 26 or foreground-background < 44:
            continue
        if np.median(outside)-background >= 13:
            return True
        # 竖屏广告黑边里，圆片底色比背景亮约 7 级。要求四周都能看到一整圈细描边。
        if (foreground >= 216 and 4 <= background <= 18 and np.percentile(outside, 95) <= 2
                and np.ptp(np.percentile(rim, [5, 95])) <= 3):
            ring_pixels = (distance >= .89) & (distance <= 1.12) & (crop >= background+10)
            angles = np.arctan2(v[ring_pixels], u[ring_pixels])
            sectors = np.histogram(angles, bins=16, range=(-np.pi, np.pi))[0]
            if sectors.min() >= 2 and np.count_nonzero(ring_pixels) >= 4*radius:
                return True
        # 深蓝背景上圆片与周围的灰度只差 6 级，保留三通道的色差，并要求圆片内外都均匀。
        rgb = color[cy-span:cy+span+1, cx-span:cx+span+1]
        ring, surround = rgb[inside], rgb[beyond]
        if (foreground-background >= 120 and np.median(outside)-background >= 3
                and max(np.ptp(np.percentile(row, [10, 90], axis=0), axis=0).max()
                        for row in (ring, surround)) < 14
                and np.linalg.norm(np.median(surround, axis=0)-np.median(ring, axis=0)) >= 21):
            return True
    return False


def skip_icons(frame):
    # 沉浸式播放器的跳过图标是暗色圆片内互相分离的白色三角和竖线。
    # 单独的播放键、静音键、倒计时和正文中的箭头均不能触发。
    result = []
    for offset, gray in _corners(frame):
        for threshold in (221, 198, 174):
            _, labels, parts, _ = cv2.connectedComponentsWithStats((gray > threshold).astype(np.uint8))
            bars = [(int(x), int(y), int(w), int(h)) for x, y, w, h, area in parts[1:]
                    if 9 <= h <= 26 and 1 <= w <= h*.29 and area >= .78*w*h]
            if not bars:
                continue
            for i, part in enumerate(parts[1:], 1):
                x, y, w, h, area = map(int, part)
                if not (8 <= h <= 25 and .58*h <= w <= 1.1*h and .39*w*h < area < .74*w*h):
                    continue
                triangle = labels[y:y+h, x:x+w] == i
                lengths = triangle.sum(axis=0)
                if (lengths[0] < .67*h or lengths[-1] > .5*h
                        or abs(np.nonzero(triangle[:, -1])[0].mean() - (h-1)/2) > .19*h
                        or (np.diff(lengths) > 1).any()):
                    continue
                for a, b, width, height in bars:
                    if (not 1 <= a-x-w <= .55*h or not .74*height <= h <= 1.1*height
                            or abs((b+height/2)-(y+h/2)) > 1.6):
                        continue
                    cx, cy = (x+a+width)//2, b+height//2
                    if not 18 <= cy <= 91 or min(offset+cx, 1280-offset-cx) > 114:
                        continue
                    if not _disk_matches(gray, cx, cy, height, np.median(gray[y:y+h, x:x+w][triangle]),
                                         frame[:123, offset:offset+224]):
                        continue
                    candidate = AdControl("skip", cx+offset, cy)
                    if not any(candidate.agrees(old) for old in result):
                        result.append(candidate)
    return result


_LABELS = {
    "閉じる": "close", "关闭": "close", "關閉": "close", "close": "close",
    "スキップ": "skip", "広告をスキップ": "skip", "skip": "skip", "skipad": "skip",
    "skipads": "skip", "跳过": "skip", "跳过广告": "skip", "略過": "skip",
}


def _label_boxes(gray, offset):
    # 只读上方独立的一行短文字。号码、倒计时、安装文案和正文均不作为可操作目标。
    boxes = []
    for binary in (gray > 182, gray < 81):
        mask = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 11), np.uint8))
        for row in cv2.connectedComponentsWithStats(mask)[2][1:]:
            x, y, w, h, mass = map(int, row)
            if not (23 <= w <= 185 and 11 <= h <= 34 and 1.2*h < w <= 10*h and mass > w*h*.28):
                continue
            if x <= 2 or y < 6 or y+h > 114 or x+w >= 221:
                continue
            cx = x+w//2+offset
            if min(cx, 1280-cx) > 159:
                continue
            if any(abs(x-a)+abs(y-b) < 7 for a, b, _, _ in boxes):
                continue
            boxes.append((x, y, w, h))
    return boxes[:5]


def skip_labels(frame, ocr):
    result = []
    if ocr is None:
        return result
    for offset, gray in _corners(frame):
        for x, y, w, h in _label_boxes(gray, offset):
            box = (offset+x-3, y-4, offset+x+w+3, y+h+4)
            reading = ocr.read(frame, box)
            text = "".join(unicodedata.normalize("NFKC", reading.text).lower().split())
            if reading.confidence < .93 or text not in _LABELS:
                continue
            candidate = AdControl(_LABELS[text], offset+x+w//2, y+h//2)
            if not any(candidate.agrees(other) for other in result):
                result.append(candidate)
    return result


def _translucent_disc(gray):
    # 圆片会盖在动态计分板上。沿同一条半径同时检查边界与透明度，避免把文字当作圆片。
    angles = np.arange(72)*np.pi/36
    x, y = np.cos(angles), np.sin(angles)

    def sample(radius):
        return gray[33+np.rint(y*radius).astype(int), 33+np.rint(x*radius).astype(int)].astype(float)

    inside, outside = sample(20), sample(24)
    edge = ((np.abs(inside-.4*outside) < 9) & (outside > 92)
            & (np.abs(sample(19)-inside) < 8) & (np.abs(sample(25)-outside) < 15))
    return np.count_nonzero(edge) >= 52 and np.count_nonzero(edge.reshape(8, 9).sum(axis=1) >= 4) >= 7


def _mintegral_next(frame, ocr):
    # 只支持已核实的 Mintegral 角标和独立深色圆片。普通视频里的右箭头不表示可以跳过。
    if ocr is None:
        return None
    gray = cv2.cvtColor(frame[12:79, 1203:1270], cv2.COLOR_BGR2GRAY)
    v, u = np.mgrid[-33:34, -33:34]
    radius = np.hypot(u, v)
    rim = gray[(radius >= 15) & (radius <= 20)]
    outside = gray[(radius >= 25) & (radius <= 31)]
    if np.percentile(rim, 95) >= 128:
        return None
    # 角标是白色折线，排除计时数字、三角播放键和返回箭头。
    mark = np.zeros_like(gray)
    cv2.polylines(mark, [np.int32([[29, 24], [38, 33], [29, 42]])], False, 255, 3)
    white = (gray > 181) & (radius < 15)
    if np.count_nonzero(white & (mark > 0)) < .66*np.count_nonzero(white | (mark > 0)):
        return None
    uniform = np.ptp(np.percentile(rim, [5, 95])) <= 12 and np.percentile(outside, 10)-np.median(rim) >= 38
    if not uniform and not _translucent_disc(gray):
        return None
    logo = ocr.read(frame, (3, 682, 140, 716))
    if logo.text.strip().lower() == "mintegral" and logo.confidence >= .95:
        return AdControl("skip", 1236, 45)
    return None


def visible_control(frame, ocr=None, activity=None):
    if frame is None or frame.shape != (720, 1280, 3):
        return None
    buttons = crosses(frame) + skip_icons(frame)
    if activity == "MBRewardVideoActivity":
        arrow = _mintegral_next(frame, ocr)
        if arrow:
            buttons.append(arrow)
    if not buttons:
        buttons = skip_labels(frame, ocr)
    return buttons[0] if len(buttons) == 1 else None


def tiktok_reveal(frame, ocr):
    # 仅处理已采样的横版 TikTok 播放器。校验左侧手机黑边、右侧品牌、按钮和右上空白边缘。
    # 下载文案只用于排除其他版式。操作点远离视频、下载按钮和下方反馈区域。
    if ocr is None or frame.shape != (720, 1280, 3):
        return None
    corner = frame[15:75, 1180:1264]
    if np.min(corner) < 148 or np.ptp(corner) > 36 or np.std(corner) > 7:
        return None
    if (np.mean(frame[24:697, 101:116] < 35) < .95
            or np.mean(frame[24:697, 502:517] < 35) < .95):
        return None
    b, g, r = cv2.split(frame[417:475, 737:1082])
    if np.mean((r > 194) & (g < 79) & (b > 42) & (b < 120)) < .63:
        return None
    for box, expected in (((837, 246, 1090, 321), "TikTok"), ((732, 405, 1089, 482), "今すぐダウンロード")):
        result = ocr.read(frame, box)
        if result.confidence < .95 or result.text.strip() != expected:
            return None
    return AdControl("reveal", 1234, 40)
