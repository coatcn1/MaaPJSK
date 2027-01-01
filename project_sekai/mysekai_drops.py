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


def chest_glows(frame, *, adjust_only=False):
    # 车站屋檐、打开的箱盖常挡住光圈下半部，整个椭圆的模板分会很低。
    # 只用高亮物品周围的紫色光晕提出候选，仍要在上方多列读到两条独立亮弧。
    left, top = 248, 106
    # 同一只箱子每次载入时，掉落可能换到铁轨另一侧。边缘目标只允许用于短移后的复查。
    roi = frame[top:719, left:1260]
    blue, green, red = cv2.split(roi)
    magenta = cv2.min(blue, red)
    mask = ((magenta > 207) & (blue > 219) & (cv2.subtract(magenta, green) >= 32)).astype(np.uint8)
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        x, y, w, h = map(int, (x, y, w, h))
        if not (48 <= w <= 169 and 39 <= h <= 128 and .91 < w/h < 1.95
                and .22*w*h <= area <= .94*w*h and y >= 15):
            continue
        cx, cy = x + w//2, y + round(h*.61)
        target = Target(cx+left, cy+top+5, .84)
        masked = math.hypot(target.x-951, target.y-629) < 66
        if ((masked or target.distance >= 356) != adjust_only or target.distance >= 490
                or (560 < target.x < 720 and 235 < target.y < 445)):
            continue
        half, depth = round(.24*w), round(.14*h)
        core = roi[cy-depth:cy+depth+1, cx-half:cx+half+1]
        bright = cv2.inRange(core, (231, 159, 192), (255, 255, 255)) > 0
        if masked:
            # 跑步键自己的白边和图案不能充当亮芯。仅保留按钮外侧的实测亮部，
            # 且只能用来换观察位置，不能当作直接拾取目标。
            v, u = np.ogrid[-depth:depth+1, -half:half+1]
            visible = (v+cy+top-629)**2 + (u+cx+left-951)**2 > 43**2
            if visible.mean() < .20 or bright[visible].mean() < .20:
                continue
        elif np.mean(bright) < .5:
            continue
        # 外圈和内圈跨越同一批列，但高低和弯曲程度不同。逐列核对白色亮边的间隔，
        # 避免把单条箱边、头饰、花簇或工具箱反光当成可拾取物。
        step = max(3, round(h*.05))
        # 闪烁时外圈会与主体分成两个连通域。向上覆盖分开的外圈，仍需在同列看到两条亮边。
        a, b = max(step, y-round(.28*h)), y+int(.42*h)
        strip = green[a-step:b+step, cx-half:cx+half].astype(np.int16)
        mid = strip[step:-step]
        rise = mid - np.maximum(strip[:-2*step], strip[2*step:])
        maxima = mid == cv2.dilate(mid, np.ones((5, 1), np.uint8))
        blue_edge, red_edge = (ch[a:b, cx-half:cx+half] for ch in (blue, red))
        peaks = maxima & (rise >= 7) & (mid >= 112) & (blue_edge >= 221)
        # 扩散中的外圈比内圈暗，间距同时变大。低亮度外圈必须仍有紫色，不能用灰白反光补齐。
        outer = peaks | (maxima & (rise >= 4) & (mid >= 105) & (blue_edge >= 190)
                         & (red_edge >= 177) & (np.minimum(blue_edge, red_edge)-mid >= 32))
        pairs = np.zeros(mid.shape[1], bool)
        for gap in range(max(6, int(.08*h)), int(.43*h)+1):
            pairs |= np.any(outer[:-gap] & peaks[gap:], axis=0)
        if np.mean(pairs) >= .5:
            yield target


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
    if broad:
        found.extend(chest_glows(frame))
    result = []
    for candidate in sorted(found, key=lambda t: -t.score):
        if all(math.hypot(t.x-candidate.x, t.y-candidate.y) > 54 for t in result):
            result.append(candidate)
    return result


@lru_cache(maxsize=5)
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


def _gold_core(middle, coverage):
    # 木桥缝隙、崖边和沙滩光斑也会呈现金边白芯。按芯内各通道的相对差值找蓝色图案，
    # 彩虹天气下亮芯的绿色可强于蓝色，这时改看青色图案和完整的金色光晕。
    blue, green, red = middle.T
    # 夕照沙地能给方向箭头围出一圈金边，箭头内部整片偏粉，缺少物品的蓝芯。
    if np.mean(red-green > 24) > .75:
        return False
    if np.mean((blue-red > 30) & (blue-green > 9)) >= .35:
        return True
    return coverage >= .75 and np.mean(blue-red > 19) >= .45


def _item_ring(scene, x, y, *, solid):
    # 材料在光圈里旋转，中心可能被自己的图案盖住。逐方向检查金环及向外变暗的边缘，
    # 防止把板缝、花瓣或单侧反光当成包围物品的圆环。
    rows, cols = _arcs(.94 if y < 150 else .985)
    blue, green, red = scene[y+rows[:21], x+cols[:21]].astype(np.int16).transpose(2, 0, 1)
    band = slice(10, 16)
    light = np.minimum(red, green)
    gold = (red[band] > 170) & (green[band] > 156) & (light[band]-blue[band] > 55)
    if np.mean(gold.sum(axis=0) >= 3) < (.8 if solid else .5):
        return False
    peak = light[band].max(axis=0)
    edge = peak-light[16:].min(axis=0)
    if solid:
        # 木材和石子没有蓝芯，要求更完整、更亮的金环。
        bright = (red[band] > 205) & (green[band] > 180) & (red[band]-blue[band] > 72)
        return (np.mean(bright) >= .30 and np.median(peak) >= 205
                and np.mean(edge > 15) >= .73 and np.median(edge) >= 21)
    cyan = (blue > 210) & (green > 170) & (red > 120) & (blue-red > 8)
    contrast = blue[4:10].max(axis=0)-blue[11:16].min(axis=0)
    return (np.mean(cyan[3:10]) >= .22 and np.mean(cyan[4:9].any(axis=0)) >= .74
            and np.mean(contrast > 85) >= .80 and np.mean(edge > 15) >= .66 and np.median(peak) >= 197)


def _clear_item_position(x, y):
    return (35 < x < 574 and 35 < y < 325 and not (x < 221 and y > 168)
            and not (x > 430 and y > 217) and not (abs(x-320) < 42 and 122 < y < 222))


def _solid_items(scene, blue, green, red):
    # 先按物品本身的紧凑轮廓筛选，地面上成片的木板、岩石和树干不做逐圈计算。
    wood = ((cv2.subtract(red, green) > 40) & (cv2.subtract(green, blue) > 25)
            & (green > 78) & (green < 173) & (red > 140) & (blue < 130))
    stone = ((cv2.inRange(scene, (31, 44, 50), (150, 158, 158)) > 0)
             & (cv2.absdiff(red, green) < 28) & (cv2.absdiff(green, blue) < 44))
    mask = cv2.morphologyEx((wood | stone).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if not (86 <= area <= 500 and min(w, h) >= 7 and 14 <= max(w, h) <= 30 and area > .34*w*h):
            continue
        cx, cy = int(x+w//2), int(y+h//2)
        if _clear_item_position(cx, cy) and _item_ring(scene, cx, cy, solid=True):
            yield Target(cx*2, cy*2+7, .89)


def _dim_orbs(scene, *, loose):
    # 雨夜的蓝芯和金边会同时变暗。按相对色差找内外两层，再沿圆周复核，
    # 避免把成片蓝花、空心采集堆和短暂出现的金色粒子当成已经掉落的物品。
    b, g, r = cv2.split(scene)
    core = ((cv2.inRange(scene, (149, 80, 62), (226, 173, 178)) > 0)
            & (cv2.subtract(b, g) > 32) & (cv2.subtract(b, r) > 32))
    mass = cv2.blur(core.astype(np.float32), (15, 15))
    if mass.max() < .39:
        return
    weight = cv2.GaussianBlur(mass, (9, 9), 2.)
    peaks = (mass > .39) & (weight == cv2.dilate(weight, np.ones((19, 19), np.uint8)))
    for x0, y0, w, h, _ in cv2.connectedComponentsWithStats(peaks.astype(np.uint8))[2][1:]:
        x, y = int(x0+w//2), int(y0+h//2)
        # 松杆后的局部拾取可以看帽檐旁边，巡路中的遗留物仍须避开人物。
        if not _clear_item_position(x, y) and (loose or not (278 <= x <= 362 and 122 <= y <= 222)):
            continue
        dy, dx = _arcs(.94 if y < 150 else .985)
        blue, green, red = scene[y+dy, x+dx].astype(np.int16).transpose(2, 0, 1)
        # 金圈随动画向外扩散，内侧蓝芯的边界基本不动。
        gold = (red-blue > 10) & (red-green > 7) & (red > 108)
        contrast = blue[3:10].max(axis=0) - blue[11:18].min(axis=0)
        edge = red[10:26].max(axis=0) - red[26:33].min(axis=0)
        small = (gold[10:26].sum(axis=0) >= 2) & (contrast > 54) & (edge > 17)
        # 大光圈的蓝芯与外弧之间有一道暗带。取整段平均亮度，排除树冠透过帽顶的斑点。
        outer = blue[22:32].max(axis=0)
        band = blue[3:10].mean(axis=0) - blue[11:19].mean(axis=0)
        large = ((outer > 158) & (outer-blue[32:].min(axis=0) > 29) & (red[2:10].max(axis=0) > 135)
                 & (band > 19) & (green[32:].min(axis=0) < 132))
        if small.mean() > .45 or large.mean() > .60:
            yield Target(x*2, y*2+7, .90)


def _gold_orbs(scene, *, companions=()):
    # 金圈会与人物或路边的小花粘在一起，分别测量亮芯和色环，避免依赖整块连通域的外接框。
    blue, green, red = cv2.split(scene)
    yield from _solid_items(scene, blue, green, red)
    core = ((blue > 218) & (green > 162) & (red > 121)).astype(np.float32)
    golden = ((red >= 148) & (green >= 135) & (cv2.subtract(red, blue) > 19)).astype(np.float32)
    mass = cv2.blur(core, (13, 13))
    shell = (cv2.boxFilter(golden, -1, (29, 29), normalize=False)
             - cv2.boxFilter(golden, -1, (17, 17), normalize=False)) / (29*29-17*17)
    weight = mass * shell
    minimum = .265 if companions else .29
    bright = (mass > .72) & (shell > minimum)
    covered = (mass > .425) & (shell > .39)
    peaks = (bright | covered) & (weight == cv2.dilate(weight, np.ones((15, 15), np.uint8)))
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
        middle = tile[r < 7].astype(np.int16)
        # 帽檐会紧挨刚掉落的材料。浅色帽子也有亮部，但缺少金圈内的蓝色亮芯。
        if abs(cx-320) < 38 and 121 < cy < 162 and np.mean(middle[:, 0]-middle[:, 2] > 30) < .72:
            continue
        center = np.median(middle[:, 0])
        area = golden[cy-23:cy+24, cx-23:cx+24]
        band = (r > 10) & (r < 15)
        fraction = np.mean(area[band])
        contrast = center-np.median(tile[:, :, 0][band])
        green_delta = np.median(middle[:, 1])-np.median(tile[:, :, 1][r > 20])
        # 亮沙滩会抬高光圈外的绿色亮度。只在金环近乎完整、蓝芯饱满且与金环反差明显时补认。
        clear_ring = fraction >= .90 and contrast >= 78 and mass[cy, cx] >= .80 and green_delta >= 6
        if (bright[cy, cx] and center >= 228 and shell[cy, cx] > .29
                and fraction >= .43 and contrast >= 62 and (green_delta >= 14 or clear_ring)
                and _gold_core(middle, fraction)):
            yield Target(cx*2, cy*2+7, .93)
        elif covered[cy, cx] and _clear_item_position(cx, cy) and _item_ring(scene, cx, cy, solid=False):
            yield Target(cx*2, cy*2+7, .88)
        # 绣球花有时会挡住设计图旁边的第二件掉落。仅在采集后有双层光环作参照时，
        # 允许较短的金色弧，同时要求更亮的蓝芯和更强的局部反差。巡路时不放宽。
        elif (companions and mass[cy, cx] > .80 and fraction >= .235 and contrast >= 95
              and green_delta >= 20 and center >= 240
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
        if not _clear_item_position(cx, cy):
            continue
        tile = scene[cy-28:cy+29, cx-28:cx+29].astype(np.int16)
        blue, green, red = cv2.split(tile)
        if np.mean((blue[radius < 7] > 210) & (green[radius < 7] > 151)) < .77:
            continue
        gold = (red > 154) & (green > 121) & (red-blue > 12)
        pink = (red > 176) & (blue > 221) & (red-green > 23)
        gold_coverage = np.mean(gold[(radius > 9) & (radius < 14)])
        pink_coverage = np.mean(pink[(radius > 10) & (radius < 17)])
        if pink_coverage < .53 and (gold_coverage < .53 or not _gold_core(tile[radius < 7], gold_coverage)):
            continue
        contrast = np.median(green[radius < 8])-np.median(green[radius > 24])
        if contrast > 36:
            result.append(Target(cx*2, cy*2+7, .9))
    result.extend(_gold_orbs(scene))
    result.extend(_dim_orbs(scene, loose=True))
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
    result.extend(_dim_orbs(scene, loose=False))
    result.extend(bubbles)
    return _distinct(result)
