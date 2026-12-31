from __future__ import annotations

import time

import cv2
import numpy as np

from .live_end import blank_transition
from .song_identity import normalize_title


REWARD_MODES = ("crystal", "manual")
_STAMP_LINKS = ((468, 330), (612, 330), (757, 330), (468, 491), (612, 491))


def _stamp_layout(frame):
    # 七个印章格之间的白线不随 GET 和 NEXT 的位置变化。
    return all(np.mean(frame[y:y + 7, x:x + 29].min(axis=2) > 225) > .85 for x, y in _STAMP_LINKS)


def _reward_grid(frame):
    # 宝箱预览和实际选择页的格距可能不同。按画面中的八张方形图标定位，不沿用预览坐标。
    saturation = cv2.cvtColor(frame[204:540, 310:970], cv2.COLOR_BGR2HSV)[:, :, 1]
    tiles = cv2.morphologyEx((saturation > 38).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    points = []
    for contour in cv2.findContours(tiles, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if 96 <= w <= 116 and abs(h - w) <= 4 and cv2.contourArea(contour) >= .85 * w * h:
            points.append((310 + x + w // 2, 204 + y + h // 2))
    if len(points) != 8:
        return None
    points.sort(key=lambda p: p[1])
    top, bottom = sorted(points[:4]), sorted(points[4:])
    step = (top[-1][0] - top[0][0]) / 3
    if not (118 <= step <= 152 and abs(top[0][0] + top[-1][0] - 1280) <= 8):
        return None
    for i, ((x, y), (u, v)) in enumerate(zip(top, bottom)):
        if (abs(x - top[0][0] - i * step) > 4 or abs(y - top[0][1]) > 4
                or abs(x - u) > 4 or abs(v - y - step) > 5):
            return None
    return top + bottom


def _reward_text(frame, ocr, top, bottom):
    # 只读弹窗内奖品上方的深色文字。预览写的是集齐条件，领取页才会要求玩家选择。
    dark = frame[top:bottom, 310:970].max(axis=2) < 160
    rows = (dark.sum(axis=1) > 5).astype(np.uint8).reshape(-1, 1)
    rows = cv2.morphologyEx(rows, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    lines = set()
    for contour in cv2.findContours(rows, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        _, y, _, h = cv2.boundingRect(contour)
        if 12 <= h <= 36:
            xs = np.flatnonzero(dark[y:y + h].any(axis=0))
            if xs.size:
                box = (int(304 + xs[0]), top + y - 4, int(317 + xs[-1]), top + y + h + 4)
                reading = ocr.read(frame, box)
                if reading.confidence >= .85:
                    lines.add(normalize_title(reading.text))
    return lines


def _crystal(frame, ocr, point):
    # 同时验证钻石的左右两片青蓝切面、淡黄中心和数量，列表调整后不按格子猜奖品。
    x, y = point
    left, center, right = (frame[y - 8:y + 2, x + dx - 4:x + dx + 4].mean(axis=(0, 1))
                           for dx in (-21, 0, 21))
    if not (left[0] > 170 and left[1] > 185 and left[2] < 100
            and right[0] > 200 and right[1] > 135 and right[2] < 135
            and center[0] < 210 and center[1] > 215 and center[2] > 195):
        return False
    count = ocr.read(frame, (x - 17, y + 22, x + 48, y + 54))
    return count.confidence >= .85 and count.text.strip().lower() in {"×100", "x100", "100"}


def _marked_cards(frame, grid):
    marked = []
    for x, y in grid:
        card = frame[y - 65:y + 66, x - 65:x + 66]
        colored = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)[:, :, 1] > 70
        colored[10:-10, 10:-10] = False
        if np.count_nonzero(colored) > 500:
            marked.append((x, y))
    return marked


def _dialog_top(frame):
    mask = cv2.inRange(frame, (211, 211, 211), (255, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if (400 <= width <= 990 and 170 <= height <= 680
                and abs(x + width / 2 - 640) < 50 and abs(y + height / 2 - 360) < 70
                and cv2.contourArea(contour) >= width * height * .8):
            return y
    return None


class ChallengeRewards:
    """只在这一局的结算范围内处理挑战印章及每周自选，不跨局沿用点击记录。"""

    def __init__(self, live, report, directory, mode):
        self.live, self.report, self.directory = live, report, directory
        self.mode = mode
        self.last_request = float("-inf")
        self.state = report.setdefault("challenge_reward", {
            "mode": mode, "stamp_taps": 0, "selection_requests": 0, "confirm_requests": 0,
        })

    def inspect(self, frame):
        if frame.shape[:2] != (720, 1280) or blank_transition(frame):
            return None
        if _stamp_layout(frame) and self.live._text(frame, (380, 181, 876, 242), "今週のチャレンジスタンプ"):
            # 点印章旁的手势提示，避开尚未取得、标着 NEXT 的宝箱。
            return "stamp", (832, 510)
        top = _dialog_top(frame)
        if top is None:
            return None
        grid = _reward_grid(frame)
        if not grid:
            if (not self.state["confirm_requests"]
                    and (self.state["selection_requests"] or self.state.get("manual_required"))):
                return "manual", None
            if top < 160 and "受け取る報酬を1つ選んでください" in _reward_text(frame, self.live.ocr, top + 5, 236):
                return "manual", None
            return None
        lines = _reward_text(frame, self.live.ocr, top + 5, grid[0][1] - 53)
        if any(line.startswith("7個スタンプを集めると") for line in lines):
            return None
        if (self.mode == "manual" or "今週のチャレンジスタンプ報酬" not in lines
                or "受け取る報酬を1つ選んでください" not in lines):
            return "manual", None
        crystals = [point for point in grid if _crystal(frame, self.live.ocr, point)]
        if len(crystals) != 1:
            return "manual", None
        marked = _marked_cards(frame, grid)
        if not marked:
            return "select", crystals[0]
        # 只有本次已请求钻石、且唯一选框仍在钻石上，才可确认；不接管用户手动选中的其他物品。
        if marked == crystals and self.state["selection_requests"]:
            button = self.live.dialog_action(frame, {"ok", "決定", "受け取る"})
            if button and 520 <= button[0] <= 760 and 540 <= button[1] <= 632:
                return "confirm", button
        return "manual", None

    def _wait_manual(self):
        if not self.state.get("manual_required"):
            self.state["manual_required"] = True
            self.live.log("挑战自选奖励等待手动处理，请在游戏中选择并确认。任务不会代按返回或重复领取")
        self.live.pause(.5)

    def handle(self, frame, ended, deadline):
        action = self.inspect(frame)
        if action is None:
            return False
        live = self.live
        if not ended:
            # 第一张无 LIFE 的画面可能已是印章页，不能仅凭 LIVE CLEAR 提前点击或返回。
            live.pause(.3)
            return True
        if (not live.can_recover_settlement(self.report)
                or self.report["end_detection"].get("life_seen_during_playback") is not True
                or not live._safe(frame)):
            raise RuntimeError("挑战奖励缺少本局完整输入、释放或结束证明，停止领奖")
        kind, point = action
        if self.state.get("manual_required") and kind != "stamp":
            self._wait_manual()
            return True
        if kind == "stamp" and self.state["stamp_taps"] >= 2:
            raise RuntimeError("挑战印章页仍未关闭，请手动处理")
        if ((kind == "select" and self.state["selection_requests"])
                or (kind == "confirm" and self.state["confirm_requests"])):
            if time.monotonic() - self.last_request < 3:
                live.pause(.3)
            else:
                self._wait_manual()
            return True
        login = live.settlement_login_service(self.report)
        live.pause(.35)
        if not login.foreground():
            raise RuntimeError("挑战奖励确认前游戏不在前台")
        current = live.screenshot()
        if not live._safe(current) or self.inspect(current) != action:
            # 动画、转场或用户已处理，交回结算循环重新观察，旧坐标作废。
            return True
        if not login.foreground():
            raise RuntimeError("挑战奖励点击前游戏已离开前台")
        login.check_stop()
        if time.monotonic() >= deadline:
            raise TimeoutError("挑战奖励复核超过结算期限")
        if kind == "manual":
            self._wait_manual()
        else:
            key, reason = {
                "stamp": ("stamp_taps", "推进挑战印章"),
                "select": ("selection_requests", "选择挑战奖励钻石"),
                "confirm": ("confirm_requests", "确认挑战奖励钻石"),
            }[kind]
            # 先占用本次预算。设备点击回执不证明奖励到账，也不允许在旧页面重复点选。
            self.state[key] += 1
            live.navigator.tap(*point, reason)
            self.last_request = time.monotonic()
            live.pause(.8)
        live.record_settlement_screenshot(self.directory / f"challenge-{kind}.png", current)
        return True
