from __future__ import annotations

import re
import unicodedata

import cv2
import numpy as np


def normalized(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def seconds(text):
    parts = text.split(":")
    if not 2 <= len(parts) <= 3 or not all(re.fullmatch(r"[0-5][0-9]", part) for part in parts):
        return None
    total = 0
    for part in parts:
        total = total * 60 + int(part)
    return total


class VirtualPages:
    def __init__(self, login):
        self.ocr = login.ocr
        self.matches = login.matches

    def read(self, frame, box):
        result = self.ocr.read(frame, box)
        return normalized(result.text) if result.confidence >= .82 else ""

    def live_menu(self, frame):
        # 下一场的红色倒计时会挡住分区标题，改读同一按钮内无遮挡的日英双语标签。
        return (self.matches(frame, "live_menu")
                and self.read(frame, (637, 577, 863, 622)) == "バーチャルライブ"
                and self.read(frame, (687, 610, 809, 642)) == "VIRTUALLIVE")

    def listing(self, frame):
        return (self.read(frame, (668, 123, 810, 161)) == "SELECTLIVE"
                and self.read(frame, (1120, 149, 1208, 175)) == "ID入室")

    def calendars(self, frame):
        if not self.listing(frame):
            return ()
        # 日历在同一行大号加号的下方。仅配对完整的两个圆环，防止点到添加日历或残缺的下一行。
        white = cv2.inRange(frame, (217,) * 3, (255,) * 3)
        rings = [cv2.boundingRect(c) for c in cv2.findContours(
            white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]]
        plus = [(x + w // 2, y + h // 2) for x, y, w, h in rings
                if x > 1120 and y > 190 and 51 <= w <= 55 and 51 <= h <= 55]
        return tuple(sorted(((x + w // 2, y + h // 2) for x, y, w, h in rings
                             if 40 <= w <= 44 and 40 <= h <= 44 and any(
                                 abs(x + w // 2 - a) <= 6 and 60 <= y + h // 2 - b <= 68
                                 for a, b in plus)), key=lambda p: p[1]))

    def schedule(self, frame):
        return (self.read(frame, (379, 23, 557, 66)) == "スケジュール"
                and self.read(frame, (720, 27, 898, 66)) == "ライブ詳細"
                and self.read(frame, (592, 633, 683, 677)) == "OK")

    def scheduled(self, frame, japan):
        if not self.schedule(frame):
            return None
        gray = cv2.inRange(frame, (141,) * 3, (195,) * 3)
        rects = [cv2.boundingRect(c) for c in cv2.findContours(
            gray, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]]
        dates = sorted(y for x, y, w, h in rects if 287 <= x <= 300 and 90 <= y <= 557
                       and 100 <= w <= 150 and 32 <= h <= 40)
        for index, top in enumerate(dates):
            date = self.read(frame, (306, top + 1, 418, top + 35))
            match = re.fullmatch(r"(\d{1,2})/(\d{1,2})\([月火水木金土日]\)", date)
            if not match or tuple(map(int, match.groups())) != (japan.month, japan.day):
                continue
            bottom = dates[index + 1] if index + 1 < len(dates) else 608
            for y in range(top + 55, bottom - 15, 48):
                for x in (398, 639, 880):
                    # 已结束时段覆有“終了”灰条，即使还能看见部分钟点也不能用来匹配。
                    if np.median(frame[y - 8:y + 8, x - 75:x + 75]) < 200:
                        continue
                    slot = self.read(frame, (x - 12, y - 18, x + 78, y + 12))
                    time = re.fullmatch(r"(\d{1,2}):(\d{2})[~〜]?", slot)
                    if time and tuple(map(int, time.groups())) == (japan.hour, japan.minute):
                        return True
        return False

    def download(self, frame):
        return (self.read(frame, (683, 521, 835, 558)) == "ダウンロード"
                and self.read(frame, (457, 522, 590, 559)) == "キャンセル"
                and re.fullmatch(r"追加データ[\d.]+[KMG]Bをダウンロードします。?",
                                 self.read(frame, (413, 254, 874, 293))) is not None
                and self.read(frame, (523, 282, 757, 319)) == "よろしいですか?")

    def enter_prompt(self, frame):
        return (self.read(frame, (502, 304, 775, 342)) == "ライブ会場に入場します。"
                and self.read(frame, (536, 330, 743, 367)) == "よろしいですか?"
                and self.read(frame, (726, 402, 793, 444)) == "入場"
                and self.read(frame, (457, 403, 590, 442)) == "キャンセル")

    def lobby(self, frame):
        return (.54 < self.white(frame, 17, 16, 69, 68) < .8
                and all(.39 < self.white(frame, x - 44, 594, x + 44, 685) < .65 for x in (521, 640, 759))
                and self.read(frame, (1150, 142, 1222, 178)) == "入場")

    def lobby_time(self, frame):
        if self.lobby(frame) and self.read(frame, (991, 129, 1100, 163)) in ("開場まで", "開演まで"):
            return seconds(self.read(frame, (1001, 153, 1128, 197)))
        return None

    def stage_time(self, frame):
        if self.read(frame, (118, 24, 216, 63)) == "開演まで":
            return seconds(self.read(frame, (250, 23, 328, 62)))
        return None

    @staticmethod
    def white(frame, x, y, right, bottom):
        return float(np.mean(frame[y:bottom, x:right].min(axis=2) > 222))

    def stage_hud(self, frame):
        return (.45 < self.white(frame, 38, 32, 81, 77) < .58
                and .20 < self.white(frame, 1211, 34, 1247, 66) < .31
                and .17 < self.white(frame, 1180, 318, 1247, 404) < .33)

    def performers(self, frame):
        # 观众在倒计时内就会挡在镜头前。先排除计时、黑场及弹窗，再在舞台深度范围内
        # 找小尺寸头部及其下方持续的衣饰轮廓，避免把近处的巨大方头、荧光棒和灯光当作登场。
        if not self.stage_hud(frame) or self.white(frame, 122, 28, 328, 56) > .07:
            return ()
        if np.median(frame[140:295, 480:790].max(axis=2)) < 45:
            return ()
        b, g, r = cv2.split(frame[288:411, 350:930].astype(np.int16))
        mask = ((r > 111) & (g > 72) & (r >= g - 14) & (r > b - 28) & (r - g < 100)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        components = cv2.connectedComponentsWithStats(mask)[2][1:]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points = []
        for x, y, w, h, area in components.tolist():
            if not (8 <= w <= 38 and 9 <= h <= 36 and .5 <= w / h <= 1.8 and area >= 75):
                continue
            cx, top = 350 + x + w // 2, 288 + y
            neck = top + h
            if not 305 <= top <= 370 or gray[top:neck, cx - 8:cx + 8].std() < 25:
                continue
            body = gray[neck:neck + 66, cx - 16:cx + 16]
            if body.std() >= 22 and np.mean(cv2.Canny(body, 45, 95) != 0) >= .13:
                points.append((cx, top))
        return tuple(points)

    def exit_prompt(self, frame):
        # 仅接受游戏明示可以从主页领取参加奖励的正常中途退场。
        if self.read(frame, (431, 255, 847, 288)) != "途中退場し、待合エリアに戻りますか?":
            return False
        notice = self.read(frame, (395, 411, 888, 443)).replace("ホ一ム", "ホーム")
        return (notice == "参加報酬はホームから受け取ることができます。"
                and "終了までに戻らなかった場合" in self.read(frame, (467, 383, 820, 412))
                and self.read(frame, (457, 522, 590, 559)) == "キャンセル"
                and self.read(frame, (719, 522, 803, 560)) == "退場")

    def leave_lobby_prompt(self, frame):
        return (self.read(frame, (502, 304, 775, 342)) == "待合エリアを退出します。"
                and self.read(frame, (536, 330, 743, 367)) == "よろしいですか?"
                and self.read(frame, (726, 402, 793, 444)) == "退出"
                and self.read(frame, (457, 403, 590, 442)) == "キャンセル")

    def home(self, frame):
        return (self.matches(frame, "home") and self.read(frame, (1165, 621, 1254, 675)) == "ライブ"
                and not any(self.matches(frame, name) for name in ("live_menu", "song_select", "prepare",
                                                                   "playing", "life_hud")))

    def reward(self, frame):
        if not self.home(frame):
            return False
        receipt = self.read(frame, (165, 382, 1110, 425))
        return ("途中まで参加していた" in receipt and "の報酬を獲得しました" in receipt
                and "応援P" in self.read(frame, (428, 435, 665, 474)))

    def location(self, frame):
        if self.home(frame):
            return "receipt" if self.reward(frame) else "home"
        if self.live_menu(frame):
            return "menu"
        if self.listing(frame):
            return "list"
        if self.lobby_time(frame) is not None:
            return "lobby"
        if self.stage_hud(frame) and self.stage_time(frame) is not None:
            return "stage"
        return None
