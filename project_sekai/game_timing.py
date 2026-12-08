from __future__ import annotations

import json
import math
from pathlib import Path
import zlib

import cv2
import numpy as np

from .song_identity import read_image


TIMING_AREA = (555, 383, 727, 424)
JUDGEMENT_AREA = (535, 421, 750, 469)
COMBO_AREA = (980, 270, 1200, 367)


def glyph_mask(image, ink):
    blue, green, red = cv2.split(image[:, :, :3])
    if ink == "white":
        mask = (blue >= 232) & (green >= 232) & (red >= 232)
    elif ink == "pink":
        mask = (blue >= 180) & (red >= 180) & (green.astype(np.float32) < np.minimum(blue, red) * .83)
    elif ink == "pastel":
        low = np.minimum(np.minimum(blue, green), red).astype(np.int16)
        high = np.maximum(np.maximum(blue, green), red).astype(np.int16)
        mask = (low >= 145) & (high >= 220) & (high - low >= 15)
    else:
        raise ValueError("游戏判定模板颜色无效")
    return mask.astype(np.uint8) * 255


class GameTimingTemplates:
    """只匹配固定 HUD 的字形；方向文字与 GREAT 必须在同帧同时成立。"""

    def __init__(self, templates, threshold=.90, direction_margin=.08):
        if set(templates) != {"fast", "late", "great", "perfect"}:
            raise ValueError("游戏判定模板必须包含 FAST、LATE、GREAT 与 PERFECT")
        self.templates = templates
        self.threshold = float(threshold)
        self.direction_margin = float(direction_margin)
        if not .90 <= self.threshold <= 1 or not .08 <= self.direction_margin <= 1:
            raise ValueError("游戏判定模板门槛无效")
        for name, template in templates.items():
            area = JUDGEMENT_AREA if name in {"great", "perfect"} else TIMING_AREA
            if (template.ndim != 2 or template.dtype != np.uint8 or not 3 <= template.shape[0] <= area[3] - area[1]
                    or not 3 <= template.shape[1] <= area[2] - area[0]
                    or np.count_nonzero(template) < 20 or np.count_nonzero(template) == template.size
                    or not np.isin(template, (0, 255)).all()):
                raise ValueError(f"游戏判定字形模板无效：{name}")

    @classmethod
    def load(cls, path: Path):
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if value.get("schema_version") != 1:
            raise ValueError("游戏判定模板版本无效")
        templates = {}
        for name, relative in value["templates"].items():
            image = read_image(path.parent / relative)
            if not np.array_equal(image[:, :, 0], image[:, :, 1]) or not np.array_equal(image[:, :, 0], image[:, :, 2]):
                raise ValueError("游戏判定模板必须是二值灰度图")
            templates[name] = image[:, :, 0]
        return cls(templates, value.get("threshold", .90), value.get("direction_margin", .08))

    @staticmethod
    def _score(mask, template):
        result = cv2.matchTemplate(mask, template, cv2.TM_CCOEFF_NORMED)
        score = float(result.max())
        return score if math.isfinite(score) else 0.

    def observe(self, frame):
        if frame.shape[:2] != (720, 1280):
            return {"direction": None, "judgement": None, "reason": "unsupported_frame_size"}
        x1, y1, x2, y2 = TIMING_AREA
        timing = glyph_mask(frame[y1:y2, x1:x2], "white")
        x1, y1, x2, y2 = JUDGEMENT_AREA
        judgement = glyph_mask(frame[y1:y2, x1:x2], "pink")
        perfect = glyph_mask(frame[y1:y2, x1:x2], "pastel")
        scores = {name: self._score(judgement if name == "great" else perfect if name == "perfect" else timing, template)
                  for name, template in self.templates.items()}
        direction = "fast" if scores["fast"] >= scores["late"] else "late"
        other = "late" if direction == "fast" else "fast"
        reason = "confirmed"
        if scores["great"] >= self.threshold and scores["perfect"] >= self.threshold:
            reason = "judgement_conflict"
        elif scores["perfect"] >= self.threshold:
            reason = "perfect_confirmed"
        elif scores["great"] < self.threshold:
            reason = "great_unconfirmed"
        elif scores["fast"] >= self.threshold and scores["late"] >= self.threshold:
            reason = "direction_conflict"
        elif scores[direction] < self.threshold or scores[direction] - scores[other] < self.direction_margin:
            reason = "direction_unconfirmed"
        x1, y1, x2, y2 = COMBO_AREA
        combo = glyph_mask(frame[y1:y2, x1:x2], "white")
        signature = f"{zlib.crc32(combo.tobytes()):08x}" if np.count_nonzero(combo) >= 150 else None
        if reason == "confirmed" and signature is None:
            reason = "combo_unconfirmed"
        return {"direction": direction if reason == "confirmed" else None,
                "judgement": None if reason == "judgement_conflict" else "perfect" if reason == "perfect_confirmed" else "great" if scores["great"] >= self.threshold else None,
                "scores": scores, "combo_signature": signature, "reason": reason}
