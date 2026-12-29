import cv2
import numpy as np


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
