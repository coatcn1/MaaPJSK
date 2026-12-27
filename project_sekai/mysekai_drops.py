from __future__ import annotations

from functools import lru_cache
import math

import cv2
import numpy as np

from .mysekai_vision import Target


@lru_cache(maxsize=9)
def _glow(radius, item):
    size = round(radius * 1.46)
    y, x = np.mgrid[-size:size+1, -size:size+1].astype(np.float32) / radius
    if item:
        # 小材料悬在水平光环上方，图案本身会旋转。
        orb = np.sqrt(x*x + (y + .12)**2)
        glow = np.exp(-2.1 * orb**2)
        ring = np.hypot(x*.68, (y-.39)*1.8)
        pattern = np.clip((1.-orb)*5., 0., 1.) * .67 + .28*glow + .36*np.exp(-35.*(ring-.73)**2)
    else:
        # 设计图和唱片等物品外侧有更大的椭圆光晕。
        distance = np.hypot(x, y*1.54)
        pattern = .78*np.exp(-distance**2*.84) + .37*np.exp(-155.*(distance-.96)**2)
        pattern += .24 * np.exp(-88.*(distance-.71)**2)
    return pattern.astype(np.float32), size


def drops(frame, *, broad=False):
    # 只在采集结束后寻找附近的掉落。这里只能用于走路，绝不根据光圈点击物品或确认消费。
    left, top = 260, 118
    roi = cv2.resize(frame[top:690, left:1020], (380, 286), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), .65).astype(np.float32)
    found = []
    for radius in ((19, 23, 27, 31, 36) if broad else (9, 12, 15, 18)):
        shape, size = _glow(radius, not broad)
        score = cv2.matchTemplate(gray, shape, cv2.TM_CCOEFF_NORMED)
        minimum = .81 if broad else .82
        maxima = (score >= minimum) & (cv2.dilate(score, np.ones((15, 15), np.uint8)) == score)
        for y, x in zip(*np.nonzero(maxima)):
            u, v = int(x)+size, int(y)+size
            cx, cy = u*2+left, v*2+top
            if 561 < cx < 718 and 238 < cy < 437 or cx > 854 and cy > 524:
                continue
            around = gray[v-size:v+size, u-size:u+size]
            if gray[v-3:v+3, u-3:u+3].mean() - np.median(around) < 34:
                continue
            target = Target(cx, cy+(5 if broad else 14), float(score[y, x]))
            if target.distance < 356:
                found.append(target)
    result = []
    for candidate in sorted(found, key=lambda t: -t.score):
        if all(math.hypot(t.x-candidate.x, t.y-candidate.y) > 54 for t in result):
            result.append(candidate)
    return result


@lru_cache(maxsize=3)
def _arcs(aspect):
    a = np.linspace(0, 2*np.pi, 48, endpoint=False)
    r = np.arange(35)[:, None]
    return (np.rint(r*np.sin(a)*aspect).astype(np.int32),
            np.rint(r*np.cos(a)).astype(np.int32))


def _bubbles(scene):
    # 较大掉落的图案会转动，周围有两道同心光环。用内外两道边缘共同定位，容许部分圆周被遮住。
    for red, green in ((134, 229), (194, 207)):
        core = cv2.inRange(scene, (235, 145, red), (255, green, 255))
        mask = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for x, y, w, h, count in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if not (54 <= count <= 1130 and 11 <= w <= 40 and 8 <= h <= 37 and .67 <= w/h <= 2.4):
                continue
            u, v = int(x+w//2), int(y+h//2)
            if (not 36 <= u <= 569 or not 29 <= v <= 318 or (u < 221 and v > 168)
                    or (u > 430 and v > 217) or abs(u-320) < 36 and 156 < v < 198):
                continue
            a, d = _arcs(.83 if v < 75 else .92 if v < 130 else .97)
            scores = []
            for sy in (0, 3, 6):
                center = v+sy
                samples = scene[np.clip(a+center, 0, 359), d+u].astype(np.float32)
                intensity = samples @ np.array((.44, .3, .26), np.float32)
                if np.median(intensity[5:11]) < 204 or np.mean(samples[4:12, :, 0] > 225) < .5:
                    continue
                strength = np.mean((intensity[:-4]-intensity[4:] > 22) & (intensity[:-4] > 184), axis=1)
                i, j = 12+np.argmax(strength[12:21]), 21+np.argmax(strength[21:32])
                inner, outer = strength[i], strength[j]
                # 遗迹旧售货机上的小块反光也会切到两道亮边。亮芯很小时要求更完整的双环。
                minimum = .94 if count < 100 else .76
                if min(inner, outer) >= .27 and inner+outer >= minimum and 5 <= j-i <= 15:
                    scores.append((float(inner+outer), center))
            if scores:
                score, center = max(scores)
                yield Target(u*2, center*2+7, min(.99, .77+score*.14))


def _gold_orbs(scene, *, companions=()):
    # 金圈会与人物或路边的小花粘在一起，分别测量亮芯和色环，避免依赖整块连通域的外接框。
    blue, green, red = cv2.split(scene)
    core = ((blue > 218) & (green > 162) & (red > 121)).astype(np.float32)
    golden = ((red >= 148) & (green >= 135) & (cv2.subtract(red, blue) > 19)).astype(np.float32)
    mass = cv2.blur(core, (13, 13))
    shell = (cv2.boxFilter(golden, -1, (29, 29), normalize=False)
             - cv2.boxFilter(golden, -1, (17, 17), normalize=False)) / (29*29-17*17)
    weight = mass * shell
    minimum = .265 if companions else .29
    peaks = (mass > .72) & (shell > minimum) & (weight == cv2.dilate(weight, np.ones((15, 15), np.uint8)))
    if not np.any(peaks):
        return
    v, u = np.mgrid[-23:24, -23:24]
    r = np.hypot(u, v)
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(peaks.astype(np.uint8))[2][1:]:
        cx, cy = int(x+w//2), int(y+h//2)
        if (not 30 <= cx < 579 or not 30 <= cy < 332 or cx < 116 and cy < 60
                or cx > 432 and cy > 215 or abs(cx-320) < 28 and 146 < cy < 200):
            continue
        tile = scene[cy-23:cy+24, cx-23:cx+24]
        middle = tile[r < 7].astype(np.float32)
        if np.median(middle[:, 0]) < 228:
            continue
        # 帽檐会紧挨刚掉落的材料。浅色帽子也有亮部，但缺少金圈内的蓝色亮芯。
        if abs(cx-320) < 38 and 121 < cy < 162 and np.mean(middle[:, 0]-middle[:, 2] > 30) < .72:
            continue
        area = golden[cy-23:cy+24, cx-23:cx+24]
        band = (r > 10) & (r < 15)
        fraction = np.mean(area[band])
        contrast = np.median(middle[:, 0])-np.median(tile[:, :, 0][band])
        green_delta = np.median(middle[:, 1])-np.median(tile[:, :, 1][r > 20])
        if shell[cy, cx] > .29 and fraction >= .43 and contrast >= 62 and green_delta >= 14:
            yield Target(cx*2, cy*2+7, .93)
        # 绣球花有时会挡住设计图旁边的第二件掉落。仅在采集后有双层光环作参照时，
        # 允许较短的金色弧，同时要求更亮的蓝芯和更强的局部反差。巡路时不放宽。
        elif (companions and mass[cy, cx] > .80 and fraction >= .235 and contrast >= 95
              and green_delta >= 20 and np.median(middle[:, 0]) >= 240
              and any(80. < math.hypot(cx*2-t.x, cy*2+7-t.y) < 207. for t in companions)):
            yield Target(cx*2, cy*2+7, .86)



def _distinct(targets):
    unique = []
    for target in sorted(targets, key=lambda t: -t.score):
        if all(math.hypot(target.x-p.x, target.y-p.y) > 55 for p in unique):
            unique.append(target)
    return unique


def loose_drops(frame):
    # 前次离开时没捡走的材料会留在原地。先找小片的亮芯，再确认旁边一圈金色或粉色光晕。
    # 巡路时每帧都要运行，只有通过颜色和尺寸筛选的局部区域才检查圆周。
    scene = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(scene)
    core = ((b > 218) & (g > 163) & (r > 119)).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    v, u = np.mgrid[-28:29, -28:29]
    radius = np.hypot(u, v)
    result = []
    for x, y, w, h, mass in cv2.connectedComponentsWithStats(core)[2][1:]:
        if not 105 <= mass <= 2460 or not 12 <= min(w, h) <= max(w, h) <= 72 or not .66 < w/h < 1.52:
            continue
        cx, cy = int(x+w//2), int(y+h//2)
        if (not 35 < cx < 574 or not 35 < cy < 325 or (cx < 221 and cy > 168)
                or (cx > 430 and cy > 217) or abs(cx-320) < 42 and 122 < cy < 222):
            continue
        tile = scene[cy-28:cy+29, cx-28:cx+29].astype(np.int16)
        blue, green, red = cv2.split(tile)
        if np.mean((blue[radius < 7] > 210) & (green[radius < 7] > 151)) < .77:
            continue
        gold = (red > 154) & (green > 121) & (red-blue > 12)
        pink = (red > 176) & (blue > 221) & (red-green > 23)
        if not any(np.mean(color[ring]) >= .53
                   for color, ring in ((gold, (radius > 9) & (radius < 14)),
                                       (pink, (radius > 10) & (radius < 17)))):
            continue
        contrast = np.median(green[radius < 8])-np.median(green[radius > 24])
        if contrast > 36:
            result.append(Target(cx*2, cy*2+7, .9))
    result.extend(_gold_orbs(scene))
    result.extend(_bubbles(scene))
    return _distinct(result)


def overhead_drops(frame):
    # 俯拍下拾取物有实心亮部和明亮的圆周，地面采集点只有一圈光、中心仍能看到地形。
    scene = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), .65).astype(np.float32)
    result = []
    for radius in (13, 16, 19, 21, 23, 26):
        n = radius+9
        y, x = np.mgrid[-n:n+1, -n:n+1]
        r = np.hypot(x, y*1.035)/radius
        model = (np.exp(-r**4*.52) + .3*np.exp(-((r-.95)/.083)**2)).astype(np.float32)
        score = cv2.matchTemplate(gray, model, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.nonzero((score >= .77) & (cv2.dilate(score, np.ones((15, 15), np.uint8)) == score))
        for j, i in zip(ys, xs):
            cx, cy = 2*(int(i)+n), 2*(int(j)+n)
            if (cx > 880 and cy > 440) or (abs(cx-640) < 75 and 280 < cy < 410):
                continue
            if math.hypot(cx-640, cy-376) > 410:
                continue
            tile = gray[j:j+2*n+1, i:i+2*n+1]
            inner = np.median(tile[r < .6])
            if inner < 125 or inner-np.median(tile[r > 1.25]) < 42:
                continue
            result.append(Target(cx, cy+7, float(score[j, i])))
    bubbles = list(_bubbles(scene))
    result.extend(_gold_orbs(scene, companions=bubbles))
    result.extend(bubbles)
    return _distinct(result)
