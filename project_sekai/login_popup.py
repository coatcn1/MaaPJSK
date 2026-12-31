"""登录阶段可关闭页面的正向证据，坐标仅适用于 1280×720 的日服界面。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import unicodedata

import cv2
import numpy as np

from .live_end import LIFE_HUD_AREA, blank_transition
from .song_identity import normalize_title


@dataclass(frozen=True)
class LoginPopup:
    kind: str
    label: str
    point: tuple[int, int] | None
    # 同种奖励连续出现时，用奖励内容区区分上一张，不能把上一张的补点发给下一张。
    content: tuple[int, int, int, int]

    def fingerprint(self, frame):
        x1, y1, x2, y2 = self.content
        return cv2.resize(frame[y1:y2, x1:x2], (64, 24), interpolation=cv2.INTER_AREA)


def same_content(first, second):
    return first is not None and cv2.absdiff(first, second).mean() < 12.


def _line(ocr, frame, box, floor=.85):
    item = ocr.read(frame, box)
    if item.confidence < floor:
        return ""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", item.text))


def login_tips(frame, ocr):
    # 登录卡片的标题、横线和三行点线位置固定，正文会轮换。仅有蓝色背景不表明卡在登录。
    if frame.shape[:2] != (720, 1280) or ocr is None:
        return False
    red = frame[:, 370:910, 2]
    if (np.mean(red[299:302] < 191) < .94 or np.mean(red[303:310] > 198) < .94
            or any(not .30 < np.mean(red[y] < 191) < .68 for y in (350, 393, 436))):
        return False
    return _line(ocr, frame, (383, 265, 453, 298), .92).upper() == "TIPS"


def menu_back_visible(frame):
    # 演出菜单、选曲和单人准备页左上角共用白色圆形返回键，遮罩下不操作。
    patch = frame[12:73, 12:73].min(axis=2)
    y, x = np.ogrid[-30:31, -30:31]
    distance = x*x + y*y
    return (np.mean(patch[(distance >= 18**2) & (distance <= 25**2)] > 231) > .9
            and np.mean(patch[distance >= 29**2] > 231) < .20
            and np.mean(patch[33:38, 23:33] > 232) > .88
            and np.mean(patch[25:29, 24:37] < 146) > .80
            and .15 < np.mean(patch[distance <= 15**2] < 146) < .65)


def notice_popup(frame):
    # 公告正文含活动链接，只在右上角确实有深色双斜线时才允许点叉。
    area = frame[25:65, 1127:1168]
    dark = cv2.inRange(area, (0, 0, 0), (152, 110, 110))
    point = None
    for c in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if not (17 <= w <= 26 and 17 <= h <= 26):
            continue
        glyph = cv2.resize(dark[y:y+h, x:x+w], (21, 21), interpolation=cv2.INTER_NEAREST)
        if (np.mean(np.diag(glyph) > 0) > .7 and np.mean(np.diag(glyph[:, ::-1]) > 0) > .7
                and .22 < np.mean(glyph > 0) < .6):
            point = (1127 + x + w // 2, 25 + y + h // 2)
            break
    return LoginPopup("notice", "お知らせ公告", point, (164, 25, 1060, 68))


def reward_band(frame):
    # 横跨两侧的蓝灰遮罩、中央白字和获得提示缺一不可。排除白色确认窗与普通活动海报。
    sides = np.hstack((frame[302:439:4, :250:4], frame[302:439:4, -250::4]))
    blue, _, red = cv2.split(sides)
    if np.mean((blue.astype(np.int16) - red >= 8) & (sides.max(axis=2) < 185)) < .55:
        return False
    text = frame[392:434, 505:775]
    return np.count_nonzero(text.min(axis=2) > 214) >= 110


def reward_popup(frame, ocr, *, managed):
    if not reward_band(frame):
        return None
    message = _line(ocr, frame, (512, 402, 766, 437)).rstrip("。.")
    if message in ("報酬を獲得しました", "報酬を受け取りました", "アイテムを獲得しました"):
        # 任务重开时可能直接停在上次登录的奖励页。此时额外要求登录标题，避免接管其他任务的结算。
        if not managed and not login_heading(frame, ocr):
            return None
        return LoginPopup("reward", "已领取的登录奖励", (1100, 535), (525, 281, 755, 438))
    if managed:
        description = _line(ocr, frame, (165, 382, 1110, 425))
        if ("途中まで参加していた" in description and "の報酬を獲得しました" in description
                and "応援P" in _line(ocr, frame, (428, 435, 665, 474))):
            return LoginPopup("live_reward", "已领取的虚拟演出奖励", (1070, 485), (385, 242, 895, 428))
    return None


def login_heading(frame, ocr):
    for box in ((354, 180, 925, 250), (123, 176, 692, 255), (320, 48, 960, 118)):
        line = _line(ocr, frame, box)
        if "ログイン" in line and any(tag in line for tag in ("記念", "ボーナス", "キャン", "キヤン")):
            return True
    return _line(ocr, frame, (506, 135, 1126, 231), .9).upper() == "LOGINBONUS"


def dialog_bounds(frame):
    # 日服标准弹窗宽度固定，正文长度会改变上下边界。只在两侧都有浅色边框时找轮廓。
    sides = frame[322:398:4, (262, 1017)]
    if np.mean(sides.min(axis=2) > 215) < .8:
        return None
    mask = cv2.inRange(frame, (222, 215, 215), (255, 255, 255))
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if abs(x - 251) <= 4 and abs(w - 778) <= 8 and 155 <= h < 690 and abs(2 * y + h - 720) <= 12:
            return y, y + h
    return None


def date_update_notice(frame, navigator, ocr):
    return _title_return_notice(frame, navigator, ocr, "日付が更新されました。", "タイトルに戻ります。")


def new_data_notice(frame, navigator, ocr):
    # 新数据与日更弹窗外观相同，启动登录和广告返回可接手前者。两组文案不能交叉匹配。
    return _title_return_notice(frame, navigator, ocr, "新しいデータがあります。", "タイトルへ戻ります。")


def _title_return_notice(frame, navigator, ocr, first_line, second_line):
    if (ocr is None or frame.shape[:2] != (720, 1280) or blank_transition(frame)
            or 'life_hud' not in navigator.templates or 'playing' not in navigator.templates):
        return None
    hsv = cv2.cvtColor(frame[220:500, 220:1100], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 225), (179, 25, 245))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    modal = next((row for row in stats[1:]
                  if abs(row[0] - 31) <= 8 and abs(row[1] - 28) <= 8
                  and abs(row[2] - 778) <= 16 and abs(row[3] - 224) <= 16
                  and row[4] >= row[2] * row[3] * .86), None)
    if modal is None:
        return None
    if (navigator.match(frame, 'playing')[0] >= navigator.threshold
            or navigator.match(frame, 'life_hud', LIFE_HUD_AREA)[0] >= navigator.threshold):
        return None
    # 只在固定几何成立后读两行日文，不能把其它单按钮提示当成返回标题。
    updated = ocr.read(frame, (510, 306, 778, 337))
    title = ocr.read(frame, (520, 335, 774, 365))
    if (updated.confidence < .85 or title.confidence < .85
            or normalize_title(updated.text) != normalize_title(first_line)
            or normalize_title(title.text) != normalize_title(second_line)):
        return None
    return {'updated': asdict(updated), 'return_to_title': asdict(title),
            'modal_box': [int(modal[0] + 220), int(modal[1] + 220), int(modal[2]), int(modal[3])]}


def date_update_ok(frame, ocr):
    return _center_ok(frame, ocr, 424)


def _center_ok(frame, ocr, center_y):
    # 只接受提示下方居中的白色按钮，拒绝同一位置的双选弹窗或文字变化。
    hsv = cv2.cvtColor(frame[center_y-44:center_y+44, 500:780], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 250), (179, 25, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if not any(abs(x - 34) <= 6 and abs(y - 18) <= 6 and abs(w - 212) <= 12
               and abs(h - 52) <= 6 and area >= w * h * .82 for x, y, w, h, area in stats[1:]):
        return False
    label = ocr.read(frame, (608, center_y-18, 672, center_y+19))
    return label.confidence >= .85 and normalize_title(label.text) == 'ok'


def received_items_popup(frame, ocr, bounds):
    # 这里只处理已发放的物品清单。带「领取」或「选择」等操作的对话框不能借用这个 OK。
    if not bounds or abs(bounds[0] - 16) > 5 or abs(bounds[1] - 704) > 5:
        return None
    if _line(ocr, frame, (446, 53, 830, 95)).rstrip("。.") != "以下のアイテムを受け取りました":
        return None
    if not _center_ok(frame, ocr, 656):
        return None
    return LoginPopup("received_items", "已到账物品清单", (640, 656), (287, 50, 993, 620))


def additional_data_size(frame, read):
    """登录和虚拟演出共用同款追加资源弹窗，调用者必须另行确认所处流程。"""
    if (read(frame, (683, 521, 835, 558)) != "ダウンロード"
            or read(frame, (457, 522, 590, 559)) != "キャンセル"):
        return None
    statement = read(frame, (413, 254, 874, 293))
    size = re.fullmatch(r"追加データ([0-9]+(?:\.[0-9]+)?[KMG]B)をダウンロードします。?", statement)
    if not size or read(frame, (523, 282, 757, 319)) != "よろしいですか?":
        return None
    return size.group(1)


def login_download_popup(frame, ocr, bounds):
    # 登录只接收当前日服的双按钮确认窗。只出现下载字样、容量变化或按钮反色时都不授权点击。
    if not bounds or abs(bounds[0] - 131) > 6 or abs(bounds[1] - 589) > 6:
        return None
    cancel = frame[522:558, 430:605]
    b, g, r = cv2.split(frame[522:558, 670:850])
    if np.mean(cancel.min(axis=2) > 245) < .65 or np.mean((b > 175) & (g > 190) & (r < 155)) < .65:
        return None
    size = additional_data_size(frame, lambda image, box: _line(ocr, image, box))
    if not size or not any(ch in "123456789" for ch in size):
        return None
    return LoginPopup("data_download", f"游戏追加数据 {size}", (760, 541), (406, 250, 880, 324))


def standard_dialog(frame, ocr, *, bounds=None):
    bounds = bounds or dialog_bounds(frame)
    if not bounds:
        return None
    top, bottom = bounds
    y = bottom - 50
    content = (287, top + 20, 993, y - 26)
    # 白色单按钮须写明「关闭」。通用 OK、下载、购买或授权不能按关闭处理。
    button = frame[y-18:y+18, 550:730]
    if (np.mean(button.min(axis=2) > 248) >= .8
            and _line(ocr, frame, (560, y-20, 720, y+20)) == "閉じる"):
        return LoginPopup("close", "可关闭的信息窗", (640, y), content)
    # 通信失败与重试字样必须同时成立，不能只凭按钮颜色或位置。
    candidates = []
    for x in (640, 760):
        b, g, r = cv2.split(frame[y-21:y+21, x-91:x+91])
        if (np.mean((b > 170) & (g > 190) & (r < 155)) > .65
                and _line(ocr, frame, (x-80, y-19, x+80, y+19)) in ("リトライ", "再試行", "再接続")):
            candidates.append((x, y))
    if len(candidates) == 1:
        for cy in (top + 42, top + 60, 323, 346):
            if cy + 21 >= y - 24:
                continue
            line = _line(ocr, frame, (346, cy-21, 934, cy+21))
            if any(text in line for text in ("通信エラー", "通信に失敗", "接続に失敗", "接続が切れ")):
                return LoginPopup("network", "通信错误", candidates[0], content)
    return LoginPopup("blocked", "待确认的对话框", None, content)
