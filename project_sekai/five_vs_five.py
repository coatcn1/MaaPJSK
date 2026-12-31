"""日服 5V5 活动公房的页面证据。"""

from __future__ import annotations

import re

import cv2
import numpy as np

from .ocr import LineOcr


def _coverage(frame, box, low, high):
    x, y, right, bottom = box
    hsv = cv2.cvtColor(frame[y:bottom, x:right], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, low, high)
    return cv2.countNonZero(mask) / mask.size


def _opposing_colors(frame, left, right):
    # 阵营名称、图案和玩家卡片随活动变化，只比较两队色带及各页固定文字。
    orange = (1, 65, 171), (24, 255, 255)
    blue = (83, 65, 171), (112, 255, 255)
    return any(_coverage(frame, left, *first) > .50 and _coverage(frame, right, *second) > .50
               for first, second in ((orange, blue), (blue, orange)))


class FiveVsFivePages:
    def __init__(self, ocr: LineOcr):
        self.ocr = ocr

    def text(self, frame, box, minimum=.90):
        reading = self.ocr.read(frame, box)
        return re.sub(r"\s+", "", reading.text) if reading.confidence >= minimum else ""

    def room_visible(self, frame):
        # 搜索遮罩下仍能读到房型，必须同时确认两张原亮度的公房卡片。
        if (frame.shape[:2] != (720, 1280)
                or _coverage(frame, (658, 177, 1195, 274), (13, 76, 178), (30, 220, 255)) < .70
                or _coverage(frame, (657, 364, 1185, 471), (5, 72, 170), (19, 218, 255)) < .70):
            return False
        return (self.text(frame, (674, 95, 840, 136)) == "SELECTROOM"
                and self.free_match_label(frame)
                and self.text(frame, (789, 367, 1100, 442)) == "ベテランマッチ"
                and "5vs5" in self.text(frame, (732, 280, 1115, 338), .85).lower())

    def free_match_label(self, frame):
        # 排除下方英文和右侧背景字，搜索遮罩下也须准确区分活动与普通协力。
        return self.text(frame, (792, 184, 1052, 246)) == "フリーマッチ"

    def bonus_notice_amount(self, frame):
        # 完成横幅挡住资深房。这里只识别回复结果，不能把这张图当成可点击的选房页。
        if (frame.shape[:2] != (720, 1280)
                or _coverage(frame, (658, 177, 1195, 274), (13, 76, 178), (30, 220, 255)) < .70
                or _coverage(frame, (657, 364, 1185, 471), (5, 72, 170), (19, 218, 255)) >= .70):
            return None
        # 浊点与半浊点可能混淆，实际数量和完成时态必须完整匹配，严禁接管确认用药的问句。
        text = self.text(frame, (465, 342, 808, 380))
        match = re.fullmatch(r"ライ[ブプ][ボポ]ーナスを(\d{1,3})回復しました[。.]?", text)
        if (match and self.text(frame, (674, 95, 840, 136)) == "SELECTROOM"
                and self.free_match_label(frame)):
            return int(match[1])
        return None

    def matching_stage(self, frame):
        if frame.shape[:2] != (720, 1280):
            return None
        if _opposing_colors(frame, (150, 104, 456, 165), (890, 107, 1190, 155)):
            if self.text(frame, (843, 86, 1210, 135)) == "相手チームとのマッチングまで":
                return "team"
            if self.text(frame, (847, 96, 1097, 163)).rstrip(".…") == "マッチング中":
                return "opponent"
        # 队伍未满时没有双方标题。空位同时具备对话框图标和 WAITING，不能只靠卡片背景。
        for center in (152, 396, 640, 884, 1128):
            mask = cv2.inRange(frame[320:380, center - 34:center + 34], (205, 205, 205), (255, 255, 255))
            for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, width, height = cv2.boundingRect(contour)
                if (45 <= width <= 55 and 40 <= height <= 50 and abs(x + width / 2 - 34) <= 4
                        and abs(y + height / 2 - 30) <= 4 and 1450 <= cv2.contourArea(contour) <= 1900
                        and self.text(frame, (center - 71, 370, center + 79, 406), .85).rstrip(".…") == "WAITING"):
                    return "matching"
        return None

    def team_result(self, frame):
        # 双方总分的位置与普通协力不同。只提供结算页证据，仍由共用结束门槛决定能否返回。
        if (frame.shape[:2] != (720, 1280)
                or not _opposing_colors(frame, (599, 16, 1024, 132), (238, 588, 652, 705))):
            return False
        for label, digits in (((161, 178, 289, 218), (169, 208, 507, 277)),
                              ((769, 445, 905, 485), (765, 479, 1114, 540))):
            if self.text(frame, label) != "合計スコア" or not re.fullmatch(r"[0-9]{9}", self.text(frame, digits)):
                return False
        return True
