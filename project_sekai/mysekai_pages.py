from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np

from .live_end import LIFE_HUD_AREA, blank_transition
from .song_identity import normalize_title


@dataclass(frozen=True)
class Site:
    label: str
    title: str
    box: tuple[int, int, int, int]
    target: tuple[int, int]


# 只允许自己的庭院和四个采集区域。访客入口、活动庭园与未解锁区域不在路线内。
SITES = {
    "garden": Site("自宅", "マイホーム", (560, 635, 721, 671), (641, 510)),
    "ruins": Site("遗迹", "忘れ去られた場所", (68, 620, 249, 647), (157, 500)),
    "meadow": Site("原野", "さいしょの原っぱ", (1030, 615, 1216, 654), (1120, 500)),
    "flowers": Site("花田", "彩りの花畑", (777, 346, 886, 374), (828, 247)),
    "beach": Site("海滩", "願いの砂浜", (395, 346, 505, 374), (450, 247)),
}


def _white_parts(frame, box):
    x1, y1, x2, y2 = box
    mask = cv2.inRange(frame[y1:y2, x1:x2], (225, 225, 225), (255, 255, 255))
    return cv2.connectedComponentsWithStats(mask)[2][1:]


def field_hud(frame):
    # 同时核对地球仪、相机、取景框。菜单三横和单个白色图案在主界面、广告中均可能出现。
    if frame.shape[:2] != (720, 1280):
        return False
    globe = _white_parts(frame, (18, 18, 78, 78))
    if not any(10 <= x <= 14 and 10 <= y <= 14 and 33 <= w <= 39 and 33 <= h <= 39
               and 355 <= area <= 635 for x, y, w, h, area in globe):
        return False
    camera = _white_parts(frame, (1208, 197, 1257, 242))
    if not any(25 <= w <= 31 and 19 <= h <= 25 and 310 <= area <= 470 for _, _, w, h, area in camera):
        return False
    corners = _white_parts(frame, (1209, 284, 1254, 328))
    return all(any(abs(x - a) <= 2 and abs(y - b) <= 2 and 7 <= w <= 12 and 7 <= h <= 12
                   and 40 <= area <= 80 for x, y, w, h, area in corners)
               for a in (10, 27) for b in (7, 24))


class MySekaiPages:
    def __init__(self, navigator, ocr):
        self.navigator, self.ocr = navigator, ocr

    def reads(self, frame, box, expected, threshold=.85):
        reading = self.ocr.read(frame, box)
        return reading.confidence >= threshold and normalize_title(reading.text) == normalize_title(expected)

    def home(self, frame):
        nav = self.navigator
        return (nav.match(frame, "home")[0] >= nav.threshold
                and self.reads(frame, (965, 628, 1080, 659), "マイセカイ")
                and self.reads(frame, (961, 654, 1078, 679), "MYSEKAI"))

    def garden(self, frame):
        if not field_hud(frame):
            return False
        # 深色树梢透过半透明按钮时，背景的亮斑可能让末尾的「ト」被读成「ド」。
        # 先找庭院专属的房屋图标，再隔离白色字形识别，不接受近似词或菜单三横。
        parts = _white_parts(frame, (97, 18, 267, 72))
        if not any(33 <= x <= 37 and 13 <= y <= 17 and 23 <= w <= 27 and 22 <= h <= 26
                   and 320 <= size <= 415 for x, y, w, h, size in parts):
            return False
        glyphs = cv2.inRange(frame[33:62, 159:255], (224, 224, 224), (255, 255, 255))
        if self.reads(cv2.cvtColor(glyphs, cv2.COLOR_GRAY2BGR), (0, 0, 96, 29), "レイアウト", .92):
            return True
        return self.reads(frame, (159, 33, 255, 62), "レイアウト")

    def menu(self, frame):
        return (self.reads(frame, (731, 65, 868, 94), "マイセカイランク")
                and self.reads(frame, (990, 326, 1077, 362), "持ち物")
                and self.reads(frame, (730, 326, 833, 362), "アルバム"))

    def close_menu(self, frame):
        if self.menu(frame) and any(17 <= w <= 23 and 17 <= h <= 23 and 132 <= area <= 207
                                    for _, _, w, h, area in _white_parts(frame, (1236, 8, 1270, 44))):
            return 1253, 26
        return None

    def exit_home(self, frame):
        if not self.menu(frame) or not self.reads(frame, (1131, 587, 1203, 613), "ホーム"):
            return None
        # 小屋图案和ホーム必须同在底部卡片内，避开上方的商店和设置。
        mask = cv2.inRange(frame[619:664, 1180:1236], (0, 0, 0), (127, 119, 104))
        parts = cv2.connectedComponentsWithStats(mask)[2][1:]
        if (any(33 <= w <= 39 and 16 <= h <= 24 and 91 <= a <= 188 for _, _, w, h, a in parts)
                and any(24 <= w <= 32 and 21 <= h <= 29 and 427 <= a <= 576 for _, _, w, h, a in parts)):
            return 1177, 621
        return None

    def reward_banner(self, frame):
        # 走过掉落点后，稀有物品与重复物品转换各有一条横幅，普通材料则可能没有横幅。
        # 限定横跨屏幕的遮罩、原有地球仪、已获得的陈述句。选择、购买和恢复弹窗一律不点。
        if not any(33 <= w <= 39 and 33 <= h <= 39 and 355 <= a <= 635
                   for _, _, w, h, a in _white_parts(frame, (18, 18, 78, 78))):
            return None
        for top, bottom, box in ((247, 473, (450, 414, 820, 454)),
                                 (235, 485, (180, 430, 1100, 467)), (264, 457, (150, 400, 1130, 440))):
            if not all(np.mean(cv2.absdiff(frame[y+1], frame[y-3]).max(axis=1) > 10) > .32
                       for y in (top, bottom)):
                continue
            reading = self.ocr.read(frame, box)
            text = reading.text.replace(" ", "")
            if reading.confidence < .88:
                continue
            if top == 247 and text.rstrip("。") == "レコードを獲得しました":
                # 唱片没有书名号或曲名，封面右下还有青色唱片标。
                icon = cv2.inRange(frame[348:410, 650:715], (140, 150, 32), (255, 255, 140))
                parts = cv2.connectedComponentsWithStats(icon)[2][1:]
                if any(28 <= w <= 34 and 28 <= h <= 34 and 285 <= a <= 960
                       for _, _, w, h, a in parts):
                    return text
            if top == 235 and re.fullmatch(r"「[^「」]{1,40}」を獲得しました。?", text):
                return text
            if top == 264 and re.fullmatch(
                    r"(設計図|レコード)を獲得しましたが、すでに所持していたため「余った\1」として獲得しました。?", text):
                return text
        return None

    def dialogue(self, frame):
        # 菜单三点、相机和整条圆角对话框同时出现。末尾音符出现后才翻页，避免反复点击打字动画。
        if not any(49 <= w <= 56 and 49 <= h <= 56 and 1860 <= a <= 2220
                   for _, _, w, h, a in _white_parts(frame, (1190, 5, 1279, 98))):
            return None
        if not any(25 <= w <= 31 and 19 <= h <= 25 and 310 <= a <= 470
                   for _, _, w, h, a in _white_parts(frame, (1208, 197, 1257, 242))):
            return None
        for y in (471, 675):
            if np.mean(cv2.inRange(frame[y:y+1, 230:1050], (190, 183, 183), (239, 224, 224)) > 0) < .95:
                return None
        note = cv2.inRange(frame[604:658, 1089:1150], (162, 180, 28), (255, 255, 162))
        if not any(24 <= w <= 33 and 23 <= h <= 34 and 246 <= a <= 454
                   for _, _, w, h, a in cv2.connectedComponentsWithStats(note)[2][1:]):
            return None
        name = self.ocr.read(frame, (168, 495, 473, 537))
        return name.text.strip() if name.confidence >= .83 and name.text.strip() else None

    def material(self, frame):
        if not field_hud(frame):
            return None
        return self._material_row(frame, 191)

    def materials(self, frame):
        # 漂流桶的碎片可能在随机材料的下一行，两条提示独立滑入、消失。
        if not field_hud(frame):
            return ()
        return tuple(item for top in (191, 244, 297, 350) if (item := self._material_row(frame, top)))

    def _material_row(self, frame, top):
        # 只报告实际读到的“名称 × 数量”。滑动中的提示可能只露出数量和图标。
        b, g, r = frame[top+3:top+41, 22:421].transpose(2, 0, 1)
        pink = ((r > 227) & (g < 164) & (b > 93)).astype(np.uint8)
        digits = [(int(x), int(x+w)) for x, _, w, h, a in cv2.connectedComponentsWithStats(pink)[2][1:]
                  if 3 <= w <= 24 and 9 <= h <= 26 and 19 <= a <= 225]
        if len(digits) < 2 or max(digits)[1] < 110:
            return None
        left, right = min(digits)[0]+22, max(digits)[1]+33
        partial = []
        for end in (right, right-5, right+6):
            reading = self.ocr.read(frame, (18, top, end, top+40))
            text = reading.text.replace(" ", "")
            if reading.confidence < .88:
                if reading.confidence >= .80:
                    partial.append(text)
                continue
            match = re.fullmatch(r"([^×]{1,31})[×xX]([1-9][0-9]?)", text)
            if match:
                name = match[1].rstrip("、。")
                if not name:
                    continue
                # 短名字和数量之间的大片空白会让行识别漏掉末字。单独复读名称，
                # 只在原文是清晰前缀时补全，不根据天气或采集点推测掉落。
                if len(name) <= 4 and right >= 192:
                    label = self.ocr.read(frame, (22, top+3, right-46, top+41))
                    full = label.text.replace(" ", "").rstrip("、。")
                    if (label.confidence >= .96 and full.startswith(name)
                            and len(name) < len(full) <= len(name)+2 and "×" not in full):
                        name = full
                return name, int(match[2])
        # 数量与短名称间的空隙会拉低整行置信度。要求至少两次整行一致，并分开核实名称和数量。
        if len(partial) >= 2 and len(set(partial)) == 1 and 25 <= right-left <= 54 and left > 135:
            label = self.ocr.read(frame, (22, top+3, left-6, top+41))
            quantity = self.ocr.read(frame, (left-7, top+3, right-2, top+40))
            name, amount = label.text.replace(" ", ""), quantity.text.replace(" ", "")
            if (label.confidence >= .95 and quantity.confidence >= .90 and name+amount == partial[0]
                    and re.fullmatch(r"[^×]{1,31}", name) and re.fullmatch(r"×[1-9][0-9]?", amount)):
                return name, int(amount[1:])
        return None

    def site_map(self, frame):
        return (self.reads(frame, (158, 34, 239, 61), "天気予報")
                and self.reads(frame, SITES["garden"].box, SITES["garden"].title))

    def destination(self, frame, name):
        site = SITES[name]
        if self.site_map(frame) and self.site_label(frame, site):
            return site.target
        return None

    def site_label(self, frame, site):
        if self.reads(frame, site.box, site.title):
            return True
        # 飘过文字边沿的粒子有时会干扰小假名识别。改变留白重新读取，仍要求完整地名一致。
        x1, y1, x2, y2 = site.box
        return self.reads(frame, (x1 - 6, y1, x2 + 4, y2 - 4), site.title)

    def current_site(self, frame):
        if not self.site_map(frame):
            return None
        # 粉色定位标属于地图界面，独立于实际天气。先找标签轮廓，再读 HERE 和地点名。
        b, g, r = cv2.split(frame)
        mask = ((r > 235) & (g < 150) & (b > 106) & (b < 192)).astype(np.uint8)
        found = []
        for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if not (72 <= w <= 96 and 25 <= h <= 42 and 950 < area < 2300):
                continue
            if not self.reads(frame, (x-4, y-4, x+w+4, y+h), "HERE", .76):
                continue
            for name, site in SITES.items():
                tx, ty = site.target
                if (abs(x + w//2 - tx) < (193 if name == "garden" else 138)
                        and 30 < ty - y < 170 and self.site_label(frame, site)):
                    found.append(name)
        return found[0] if len(found) == 1 else None

    def weather(self, frame):
        reading = self.ocr.read(frame, (553, 6, 724, 35))
        if reading.confidence >= .85 and reading.text.strip():
            return reading.text.strip()
        # 单字「雨」旁边留白多，雨滴飘过时宽框读数会不稳定。缩小框后同时核对下方英文。
        if self.reads(frame, (615, 5, 692, 35), "雨", .94) and self.reads(frame, (610, 33, 668, 55), "RAIN", .94):
            return "雨"
        return None

    def map_back(self, frame, site):
        if self.current_site(frame) != site:
            return None
        if any(50 <= w <= 56 and 50 <= h <= 56 and 1650 <= area <= 1950
               for _, _, w, h, area in _white_parts(frame, (0, 0, 80, 80))):
            return 42, 42
        return None

    def check_safe(self, frame):
        if frame.shape[:2] != (720, 1280) or blank_transition(frame):
            return False
        nav = self.navigator
        if (nav.match(frame, "playing")[0] >= nav.threshold
                or nav.match(frame, "life_hud", LIFE_HUD_AREA)[0] >= nav.threshold):
            raise RuntimeError("检测到演奏界面，停止家园操作")
        return True
