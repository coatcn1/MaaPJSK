from __future__ import annotations

from functools import lru_cache
import math

import cv2
import numpy as np

from .mysekai_vision import Target


RAIN = ("雨", "雨の夜")
WEATHER_MATERIALS = {
    "夏日": "あおぞらシーグラス", "満月": "月光石", "流星群": "流れ星のかけら",
    "雪": "雪の結晶", "雪降る夜": "雪の結晶", "雷": "雷光石", "虹": "彩虹のビードロ",
    "雲": "ふわもこわたぐも", "セカイ": "セカイビッツ", "宇宙": "スペースコンポーネント",
    "シャボン": "シャボンバブル", "水中": "みずたま真珠",
}


def field_order(weather):
    if weather in RAIN:
        return ("meadow", "flowers", "beach", "ruins")
    # 花田没有混在天气素材堆中的零件堆。晴天先找音色，夕照先找遗迹的零件堆。
    if weather in WEATHER_MATERIALS:
        return ("flowers", "meadow", "beach", "ruins")
    if weather in ("晴れ", "夕焼け"):
        return ("ruins", "beach", "meadow", "flowers")
    return ("beach", "meadow", "flowers", "ruins")


def barrels(frame):
    # 海水中的木桶比旁边的水偏暖。比较局部色差，避免用某种天气下的海水颜色定位。
    low = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
    blue, green, red = cv2.split(low)
    warmth = red - .35*green - .65*blue
    delta = warmth - cv2.blur(warmth, (77, 77))
    mask = cv2.morphologyEx((delta > 23).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    targets = []
    for x, y, w, h, mass in cv2.connectedComponentsWithStats(mask)[2][1:]:
        x, y, w, h = map(int, (x, y, w, h))
        cx, cy = x+w//2, y+h//2
        scale = 1. + .0013 * (cy*2-417)
        if not (17*scale < w < 49*scale and 9*scale < h < 34*scale and .54 < mass/(w*h) < .93):
            continue
        if not (15 < cx < 604 and 36 < cy < 309 and .74 < w/h < 2.29 and x > 12 and x+w < 627):
            continue
        if (abs(cx-320) < 45 and 115 < cy < 214) or cx > 461 and cy > 226:
            continue
        area = warmth[y:y+h, x:x+w]
        inner = area[mask[y:y+h, x:x+w] > 0]
        margin = np.maximum(np.median(warmth[y:y+h, x-11:x-3]), np.median(warmth[y:y+h, x+w+3:x+w+11]))
        # 桶沿会闪光，木桶与桶箍之间有明暗差异。远处的红色工具箱明显更大。
        around = green[y-9:y+h+9, x-9:x+w+9]
        glints = np.max(around - cv2.blur(around, (7, 7)))
        detail = np.ptp(np.percentile(inner, [10, 90]))
        if np.median(inner)-margin > 36 and glints > 72 and detail > 9:
            targets.append(Target(cx*2, cy*2+round(h*.34), .91))
    return targets


def _paired_hoops(first, hoop, center, other, last):
    upper = np.minimum(first, center) - hoop
    lower = np.minimum(last, center) - other
    return bool(np.any(((upper > 11).sum(axis=1) >= 6) & ((lower > 11).sum(axis=1) >= 6)
                       & ((center - np.maximum(hoop, other)).mean(axis=1) > 15)))


def barrel_stripes(red, x, y, diameter):
    # 漂流桶转向不固定。沿不同轴向同时检验两道暗色桶箍，以及每道箍内外的亮木板。
    angles = np.arange(0, np.pi, np.pi/18, dtype=np.float32)[:, None, None]
    across = np.linspace(-.26, .26, 9, dtype=np.float32)[None, None, :]
    # 正侧面以中心为准。斜浮时轮廓外接框变宽，桶盖还会把双箍中点挤向另一端。
    # 仍然同时要求两道箍各自的两侧都更亮，不能只凭水面上的棕色块认桶。
    offsets = np.array([0., -.08, .08, -.14, .14], np.float32)[:, None]
    scale = np.array([1., .78, .78, .78, .78], np.float32)[:, None]
    rows = np.asarray([-.35, -.21, 0., .21, .35], np.float32)
    along = (scale*rows+offsets).reshape(1, -1, 1)
    dx = diameter*(across*np.cos(angles) - along*np.sin(angles))
    dy = diameter*(across*np.sin(angles) + along*np.cos(angles))
    rows = cv2.remap(red, (x+dx).reshape(-1, 9), (y+dy).reshape(-1, 9), cv2.INTER_LINEAR)
    if _paired_hoops(*rows.reshape(-1, 5, 9).transpose(1, 0, 2)):
        return True

    # 桶盖朝镜头时，露在一侧的桶身只有半个桶长。两道箍挤在同一半边，
    # 亮木板有时只剩两个像素宽，允许沿轴线偏移一像素再比较明暗。
    across = np.linspace(-.18, .18, 9, dtype=np.float32)[None, None, :]
    along = np.array([.43, .36, .24, .11, .03], np.float32)[None, :, None]
    along = np.concatenate((along, -along), axis=1)
    dx = diameter*(across*np.cos(angles) - along*np.sin(angles))
    dy = diameter*(across*np.sin(angles) + along*np.cos(angles))
    samples = np.stack([
        cv2.remap(red, (x+dx-d*np.sin(angles)).reshape(-1, 9),
                  (y+dy+d*np.cos(angles)).reshape(-1, 9), cv2.INTER_LINEAR)
        for d in (-1., 0., 1.)
    ]).reshape(3, -1, 5, 9)
    first, _, center, _, last = samples.max(axis=0).transpose(1, 0, 2)
    _, hoop, _, other, _ = samples.min(axis=0).transpose(1, 0, 2)
    return _paired_hoops(first, hoop, center, other, last)


def overhead_barrels(frame):
    scene = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
    b, g, r = cv2.split(scene)
    warmth = r - .35*g - .65*b
    contrast = warmth - cv2.blur(warmth, (77, 77))
    mask = cv2.morphologyEx((contrast > 23.).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    result = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        cx, cy = int(x+w//2), int(y+h//2)
        if not outside_controls(cx*2, cy*2) or cx > 474 and cy > 159:
            continue
        scale = 1.+.00032*(cy*2-376)
        if not (23*scale < min(w, h) and max(w, h) < 47*scale and .72 <= w/h <= 1.38):
            continue
        if not (.55 <= area/(w*h) <= .96 and 606 <= area/(scale**2) <= 1448):
            continue
        if barrel_stripes(r, cx, cy, float(max(w, h))):
            result.append(Target(cx*2, cy*2+6, .93))
    return result


def tone_rings(frame, *, overhead=False):
    # 空心的浅蓝色波纹可能出现在遗迹。只用于走进圈内等待，不用颜色直接触发任何点击。
    b, g, r = cv2.split(frame.astype(np.int16))
    mask = ((b > 167) & (b-r > 35) & (g > 140) & (g-r > 16)).astype(np.uint8)
    parts = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    targets = []
    for contour in cv2.findContours(parts, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if len(contour) < 20:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        proportions = (.77 < h/w < 1.08 and w >= 158) if overhead else (.30 < h/w < .83)
        if not (93 < w < 440 and proportions and 58 < y < 565 and y+h < 690):
            continue
        if x < 56 or x+w > 1182 or (x+w > 893 and y+h > 487):
            continue
        ellipse = cv2.fitEllipse(contour)
        (cx, cy), (minor, major), deg = ellipse
        if not (.8*w <= major <= 1.16*w and .76*h <= minor <= 1.24*h and (overhead or abs(deg-90) < 24)):
            continue
        t = np.linspace(0., np.pi*2., 60, endpoint=False)
        theta = np.deg2rad(deg)
        u = np.cos(t)*minor/2
        v = np.sin(t)*major/2
        xx = cx + u*np.cos(theta) - v*np.sin(theta)
        yy = cy + u*np.sin(theta) + v*np.cos(theta)
        arcs = cv2.dilate(mask[y:y+h, x:x+w], np.ones((9, 9), np.uint8))
        support = arcs[np.clip(np.rint(yy-y).astype(int), 0, h-1), np.clip(np.rint(xx-x).astype(int), 0, w-1)]
        core = frame[y+h//3:y+2*h//3, x+w//3:x+2*w//3]
        if np.mean(support) >= .73 and np.mean(np.min(core, axis=2) > 210) < .06:
            targets.append(Target(round(cx), round(cy), float(np.mean(support))))
    return sorted(targets, key=lambda t: t.distance)


def overhead_rings(frame):
    return tone_rings(frame, overhead=True)


@lru_cache(maxsize=5)
def _spot_kernel(radius):
    n = radius+6
    v, u = np.mgrid[-n:n+1, -n:n+1]
    r = np.hypot(u, v*1.085)/radius
    kernel = (.6*np.exp(-((r-.8)/.24)**2) + .50*np.exp(-((r-.98)/.055)**2)
              + .25*np.exp(-((r-.6)/.10)**2)).astype(np.float32)
    return kernel, cv2.resize(kernel, (2*(n//4)+1,)*2, interpolation=cv2.INTER_AREA)


def _spot_peaks(gray, radius, small):
    # 整幅画面先在四分之一尺寸上找候选。精查保留原判据，额外留出九像素核对局部极大值。
    n = radius+6
    kernel, guide = _spot_kernel(radius)
    m = guide.shape[0]//2
    scores = cv2.matchTemplate(small, guide, cv2.TM_CCOEFF_NORMED)
    rough = (scores >= .36) & (scores == cv2.dilate(scores, np.ones((5, 5), np.uint8)))
    for j, i in zip(*np.nonzero(rough)):
        cx, cy = 4*(int(i)+m)+2, 4*(int(j)+m)+2
        if (cx > 576 or cx > 438 and cy > 223 or cx < 210 and cy > 176 or cx < 129 and cy < 46
                or abs(cx-320) < 31 and 132 < cy < 200):
            continue
        x0, y0 = max(0, cx-n-16), max(0, cy-n-16)
        tile = gray[y0:cy+n+17, x0:cx+n+17]
        score = cv2.matchTemplate(tile, kernel, cv2.TM_CCOEFF_NORMED)
        if cv2.minMaxLoc(score)[1] <= .47:
            continue
        high = (score > .47) & (score == cv2.dilate(score, np.ones((19, 19), np.uint8)))
        for yy, xx in zip(*np.nonzero(high)):
            x, y = x0+int(xx)+n, y0+int(yy)+n
            if abs(cx-x) <= 7 and abs(cy-y) <= 7:
                yield x, y, float(score[yy, xx])


def _blueprint_box(frame, x, y, radius):
    # 夕照会压低整个箱子的蓝色亮度。闭合的箱盖有大片连续的紫色，
    # 打开后则检查蓝紫色的矩形内腔和翻起的箱盖，中间隔着高亮横边。
    extent = round(1.55 * radius)
    if y < extent or x < radius or y+radius > frame.shape[0] or x+radius > frame.shape[1]:
        return False
    tile = frame[y-extent:y+radius, x-radius:x+radius].astype(np.int16)
    blue, green, red = cv2.split(tile)
    purple = ((blue > 153) & (blue-green >= 49) & (blue-red >= 27)).astype(np.uint8)
    if np.mean(purple[extent-28:extent+28, radius-28:radius+28]) > .90:
        return True
    width = round(.45 * radius)
    strip = slice(radius-width, radius+width)
    if np.mean(purple[:extent-round(1.1*radius), strip]) < .55:
        return False
    middle = np.median(green[extent-14:extent+14, radius-14:radius+14])
    edge = green[extent-round(.75*radius):extent-round(.26*radius), strip]
    if np.mean(np.max(edge, axis=0)-middle > 52) < .85:
        return False
    for contour in cv2.findContours(purple[extent-radius:], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.pointPolygonTest(contour, (radius, radius), False) < 0:
            continue
        low, high = sorted(cv2.minAreaRect(contour)[1])
        return (.8*radius <= low <= 1.7*radius and 1.22*low < high <= 2.25*low
                and cv2.contourArea(contour) > .76*low*high)
    return False


def overhead_spots(frame, *, sunset=False):
    # 俯拍时光柱缩成一个亮环，环内的物品可明可暗。沿圆周比较内缘、外缘与地面，
    # 使浅色沙滩和深色草地使用同一判据。排除人物和右下角的圆形控件。
    scene = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    # 夕照下废料和地面都偏红，蓝色通道能保留浅蓝光环和砖块的对比。
    gray = scene[:, :, 0] if sunset else cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), .65).astype(np.float32)
    small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
    peaks = []
    for radius in (25, 28, 30, 32, 35):
        for x, y, strength in _spot_peaks(gray, radius, small):
            if (x > 568 or x > 430 and y > 215 or x < 218 and y > 168 or x < 137 and y < 54
                    or abs(x-320) < 39 and 124 < y < 208):
                continue
            if not 22+(y-180)*.042 <= radius <= 35+(y-180)*.042:
                continue
            angles = np.linspace(0., 2.*np.pi, 48, endpoint=False)
            xr = np.cos(angles)*radius
            yr = np.sin(angles)*radius/1.085

            def ring(f, x=x, y=y, xr=xr, yr=yr):
                return gray[np.rint(y+yr*f).astype(int), np.rint(x+xr*f).astype(int)]

            rim = np.maximum.reduce([ring(f) for f in (.78, .86, .92, .99, 1.02)])
            outside = (ring(1.1)+ring(1.14))*.5
            if np.mean(rim-outside > 21) < .69 or np.percentile(rim, 80) < 132:
                continue
            # 打开过的宝箱边沿和方形路牌也会比周围亮。真正的光环在多数方向还要比内侧亮。
            inner = np.maximum.reduce([ring(f) for f in (.45, .52, .61)])
            if np.mean(rim-inner > 16) < .66 and np.mean(rim-ring(.35) > 16) < .96:
                continue
            # 打开的紫箱有亮边，内部整片呈蓝紫色。先排除这种没有地面纹理的箱腔。
            center = frame[2*y-14:2*y+14, 2*x-14:2*x+14]
            blue, green, _ = cv2.split(center)
            if np.mean((blue > 221) & (cv2.subtract(blue, green) > 98)) > .75:
                continue
            peaks.append((Target(2*x, 2*y, strength), 2*radius))
    found = []
    for t, radius in sorted(peaks, key=lambda item: -item[0].score):
        if all((t.x-p.x)**2+(t.y-p.y)**2 > 71**2 for p, _ in found):
            found.append((t, radius))
    # 同一物体在不同半径上会形成多个峰，只用拟合最好的一个核对形状。
    return [t for t, radius in found if not _blueprint_box(frame, t.x, t.y, radius)]


def outside_controls(x, y):
    return (64 <= x < 1166 and 62 < y < 660 and not (x < 290 and y < 115)
            and not (x < 460 and y > 341 or x > 858 and y > 443 or 538 < x < 756 and 220 < y < 455))


def cottons(frame):
    # 用棉团的峰值、间距和一周的分布，排除小碎花、脚印状铺路石和单个闪光粒子。
    scene = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    high = cv2.max(cv2.max(scene[:, :, 0], scene[:, :, 1]), scene[:, :, 2]).astype(np.float32)
    gray = cv2.GaussianBlur(high, (5, 5), 1.1)
    contrast = gray - cv2.blur(gray, (19, 19))
    peaks = (contrast > 25) & (cv2.dilate(gray, np.ones((9, 9), np.uint8)) == gray)
    core = cv2.boxFilter((contrast > 17.).astype(np.float32), -1, (9, 9), normalize=False)
    points = np.column_stack(np.nonzero(peaks & (core >= 36.)))[:, ::-1]
    if len(points) < 5 or len(points) > 450:
        return []
    result = []
    v, u = np.mgrid[-29:30, -29:30]
    radii = np.hypot(u, v)
    for x, y in points:
        if not outside_controls(x*2, y*2) or x > 471 and y > 182:
            continue
        sample = points[np.linalg.norm(points - (x, y), axis=1) < 39.]
        if len(sample) < 5:
            continue
        center = np.mean(sample, axis=0)
        group = sample[np.linalg.norm(sample - center, axis=1) < 25.]
        if len(group) < 5:
            continue
        x, y = map(int, np.rint(group.mean(axis=0)))
        extent = np.ptp(group, axis=0)
        if (min(extent) < 15 or max(extent) < 22 or not outside_controls(x*2, y*2)
                or x > 471 and y > 182):
            continue
        if np.median(core[group[:, 1], group[:, 0]]) < 42.:
            continue
        if any(math.hypot(x*2-t.x, y*2-t.y) < 53 for t in result):
            continue
        size = 1.+.00032*(y*2-376)
        radius = radii/size
        patch = scene[y-29:y+30, x-29:x+30]
        if patch.shape[:2] != radius.shape:
            continue
        # 雨天草地的绿色分量接近棉团亮度。按这株植物与周围的对比选择通道，
        # 保留团簇、形状和颜色一致性校验，不按某个天气全局降低亮度门槛。
        peak = np.percentile(patch[radius < 22], 90, axis=0)
        background = np.median(patch[radius > 24], axis=0)
        tile = patch[:, :, np.argmax(peak-background)].astype(np.float32)
        low, top = np.percentile(tile[radius < 22], [20, 90])
        if top-low < 63 or np.median(tile[radius < 21]) > .76*top:
            continue
        threshold = top*.68+low*.32
        blob = (tile >= threshold) & (radius < 23.)
        if not 438 < np.sum(blob)/size**2 < 790 or np.median(tile[radius > 24]) > threshold-19:
            continue
        circle = np.histogram(np.arctan2(v[blob], u[blob]), bins=np.linspace(-np.pi, np.pi, 9))[0]
        if (circle > 17).sum() < 6:
            continue
        colors = patch[blob].astype(np.float32)
        # 传送点的脚印标记恰好也围成一圈，但大片色块完全相同，缺少真实棉团的明暗变化。
        difference = colors - np.median(colors, axis=0)
        if (np.mean(np.linalg.norm(difference, axis=1) < 45.) < .91
                or np.mean(np.max(np.abs(difference), axis=1) < 4.) > .48):
            continue
        result.append(Target(x*2, y*2+12, min(.98, .47+len(group)*.05)))
    targets = []
    for t in sorted(result, key=lambda t: -t.score):
        if all(math.hypot(t.x-r.x, t.y-r.y) > 96 for r in targets):
            targets.append(t)
    return targets


def _on_receipt(scene, x, y):
    # 两行收获提示的间距和花团相近。只在左侧已出现浅色提示条及粉色数量时遮掉该行。
    if x >= 237 or not 75 < y < 222:
        return False
    for row in (108, 134, 161, 187):
        if abs(y-row) > 31:
            continue
        band = scene[row-8:row+8, 10:210]
        b, g, r = cv2.split(band)
        if (np.count_nonzero((r > 213) & (g < 175) & (b > 85)) >= 12
                and np.mean((band.min(axis=2) > 152) & (np.ptp(band, axis=2) < 59)) > .31):
            return True
    return False


def _dim_plants(scene):
    # 雨夜整株会在粉、蓝之间变色，亮部甚至比白天的草地暗。用实心花冠、
    # 周围暗边和分散的亮团区分中空的白棉、绣球花、足迹和石头。
    mask = cv2.inRange(scene, (114, 91, 80), (205, 153, 159))
    if cv2.countNonZero(mask) < 800:
        return
    density = cv2.GaussianBlur(cv2.blur(mask.astype(np.float32)/255., (39, 39)), (11, 11), 2.)
    peaks = (density > .66) & (density == cv2.dilate(density, np.ones((39, 39), np.uint8)))
    if not peaks.any():
        return
    v, u = np.mgrid[-35:36, -35:36]
    radii = np.hypot(u, v)
    for x0, y0, w, h, _ in cv2.connectedComponentsWithStats(peaks.astype(np.uint8))[2][1:]:
        x, y = int(x0+w//2), int(y0+h//2)
        if (not outside_controls(x*2, y*2) or not (35 <= y < 325 and 35 <= x < 574)
                or x > 463 and y > 200 or _on_receipt(scene, x, y)):
            continue
        radius = radii/(1.+.00032*(y*2-376))
        tile = mask[y-35:y+36, x-35:x+36] > 0
        if tile[radius < 6].mean() < .52 or tile[radius < 23].mean() < .65 or tile[radius > 31].mean() > .26:
            continue
        patch = scene[y-35:y+36, x-35:x+36]
        crown = (radius < 26) & tile
        delta = np.median(patch[crown], axis=0) - np.median(patch[radius > 31], axis=0)
        if delta[0] <= 26 or delta[1] <= 8:
            continue
        blue = patch[:, :, 0].astype(np.float32)
        heads = (blue-cv2.blur(blue, (13, 13)) > 11.) & crown
        areas = cv2.connectedComponentsWithStats(heads.astype(np.uint8))[2][1:, -1]
        if np.count_nonzero(areas > 10) >= 6:
            yield Target(x*2, y*2+12, .92)


def luminous_plants(frame):
    # 发光植株的亮片在蓝、粉、橙之间循环。用浅色光晕和花团分布识别，排除单次雨滴和亮地面。
    scene = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(scene)
    low = cv2.min(cv2.min(b, g), r)
    high = cv2.max(cv2.max(b, g), r)
    bright = (low > 144) & (high-low < 73)
    smooth = cv2.blur(bright.astype(np.float32), (36, 36))
    smooth = cv2.GaussianBlur(smooth, (13, 13), 3.)
    peaks = (smooth > .44) & (cv2.dilate(smooth, np.ones((37, 37), np.uint8)) == smooth)
    targets = list(_dim_plants(scene))
    v, u = np.mgrid[-35:36, -35:36]
    radius = np.hypot(u, v)
    for x0, y0, w, h, _ in cv2.connectedComponentsWithStats(peaks.astype(np.uint8))[2][1:]:
        if w > 5 or h > 5:
            continue
        x, y = int(x0+w//2), int(y0+h//2)
        # 跑步键左上方仍有一片露出的地面。保留与右侧操作区和跑步键的距离。
        gap = 429 <= x <= 463 and 221 <= y <= 267
        if ((not gap and not outside_controls(2*x, 2*y)) or x > 463 and y > 181
                or _on_receipt(scene, x, y)):
            continue
        scale = 1.+.00032*(2*y-376)
        tile = scene[y-35:y+36, x-35:x+36].astype(np.float32)
        if tile.shape[:2] != radius.shape:
            continue
        inner = radius < 22*scale
        outside = (radius > 29*scale) & (radius < 34*scale)
        colors = tile[inner]
        neutral = colors.min(axis=1)
        b, g, _ = colors.T
        if (np.median(neutral) < 149 or np.percentile(neutral, 85) < 170
                or np.median(b-g) > 16 or np.percentile(b-g, 85) > 41
                or np.median(neutral)-np.median(tile[outside].min(axis=1)) < 22):
            continue
        blue = cv2.GaussianBlur(tile[:, :, 0], (5, 5), 1.)
        contrast = blue - cv2.blur(blue, (17, 17))
        heads = inner & (contrast > 20.) & (cv2.dilate(blue, np.ones((7, 7), np.uint8)) == blue)
        strong = cv2.boxFilter((contrast > 12.).astype(np.float32), -1, (7, 7), normalize=False)
        ys, xs = np.nonzero(heads & (strong > 23))
        if len(xs) < 5 or len(xs) > 17 or min(np.ptp(xs), np.ptp(ys)) < 17*scale:
            continue
        # 苔石和铺路石的同一片平顶也会产生多个局部极大值。花瓣各自隆起，
        # 从亮心往外看，多数方向都应变暗，不能只靠整块石头的边缘提供对比。
        angles = np.arange(16)*math.pi/8.
        dy = np.rint(np.sin(angles)*5*scale).astype(np.int32)
        dx = np.rint(np.cos(angles)*5*scale).astype(np.int32)
        lower = blue[ys[:, None], xs[:, None]]-blue[ys[:, None]+dy, xs[:, None]+dx] > 10.
        if np.count_nonzero(lower.sum(axis=1) >= 10) < 4:
            continue
        targets.append(Target(x*2, y*2+12, .92))
    return targets


def toolboxes(frame, *, stationary_obstacles=False):
    # 箱体与手柄分别检查，保留旋转后的长方形和深色提手。深夜的箱体红色会偏紫。
    scene = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(scene.astype(np.int16))
    mask = ((r-g > 39) & (r >= b*.81) & (r > 92)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    targets = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c)
        if not 810 < area < 3400:
            continue
        (cx, cy), sizes, _ = cv2.minAreaRect(c)
        w, h = sorted(sizes, reverse=True)
        x, y = round(cx), round(cy)
        # 停稳且摇杆已抬起后，左下角及脚边可能正好有一个挡路的箱子。
        # 这两块区域只允许用于绕路，不用于选取可交互目标。
        visible = outside_controls(x*2, y*2)
        if stationary_obstacles and 86 <= x*2 <= 845 and 344 <= y*2 <= 621:
            visible = True
        if not visible or not 31 < w < 68 or not 21 < h < 51:
            continue
        if area/(w*h) < .76 or not 1.07 < w/h < 1.95:
            continue
        patch = r[y-16:y+17, x-16:x+17]
        dark = (patch < np.median(patch)*.61).astype(np.uint8)
        if any(5 <= ww <= 21 and 3 <= hh <= 19 and 27 <= mass <= 168 and 7 <= u+ww/2 <= 26
               and 4 <= v+hh/2 <= 25 and u > 0 and v > 0 and u+ww < 33 and v+hh < 33
               for u, v, ww, hh, mass in cv2.connectedComponentsWithStats(dark)[2][1:]):
            targets.append(Target(x*2, y*2+12, .87))
    return targets
