from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import os
import json
from pathlib import Path
import unicodedata

import cv2
import numpy as np

from .chart_catalog import ChartRepository, _safe_local_path, _sha256
from .ocr import LineOcr, Reading


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法解码图片：{path.name}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    from .diagnostics import enabled
    if not enabled():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    success, data = cv2.imencode(".png", image)
    if not success:
        raise OSError("截图编码失败")
    path.write_bytes(data.tobytes())


def normalize_title(title: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", title).casefold()
                   if unicodedata.category(char)[0] in {"L", "N"})


def title_score(observed: str, expected: str) -> float:
    a, b = normalize_title(observed), normalize_title(expected)
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def thumbnail(image: np.ndarray) -> np.ndarray:
    # 平均亮度和对比度归一化，使开场封面的淡入与准备页阴影不会改变身份。
    gray = cv2.cvtColor(cv2.resize(image, (48, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray -= gray.mean()
    return (gray / max(float(np.linalg.norm(gray)), 1e-6)).ravel()


def inner_thumbnails(features: np.ndarray) -> np.ndarray:
    # 部分封面共用上下黑边。去掉两端各 1/8 后重新归一化，避免黑边主导相关性。
    middle = features.reshape(-1, 48, 48)[:, 6:-6, :].reshape(-1, 36 * 48)
    centered = middle - middle.mean(axis=1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-6)


class UnconfirmedSong(ValueError):
    """当前帧没有唯一歌曲。明确冲突、难度错误和缺谱不属于此类。"""


COOPERATIVE_DIFFICULTIES = {
    "easy": ((872, 486), (65, 90)), "normal": ((952, 492), (90, 115)),
    "hard": ((1031, 496), (18, 38)), "expert": ((1109, 503), (155, 179)),
    "master": ((1191, 510), (128, 153)),
}

# 5V5 的五个圆钮整体上移，沿用普通协力取样框时会把下方文字和背景算入圆心。
FIVE_VS_FIVE_POINTS = {"easy": (873, 468), "normal": (953, 472), "hard": (1033, 476),
                       "expert": (1113, 480), "master": (1193, 484)}


def cooperative_difficulty_selected(frame: np.ndarray, difficulty: str) -> bool:
    if difficulty not in COOPERATIVE_DIFFICULTIES:
        return False
    # 协力准备页没有独立难度条；选中圆钮的实心颜色是本机难度的证据，其他玩家卡片不参与确认。
    point, (low, high) = COOPERATIVE_DIFFICULTIES[difficulty]
    yy, xx = np.ogrid[-23:24, -23:24]
    disk = xx * xx + yy * yy <= 23 * 23
    for x, y in (point, FIVE_VS_FIVE_POINTS[difficulty]):
        crop = cv2.cvtColor(frame[y - 23:y + 24, x - 23:x + 24], cv2.COLOR_BGR2HSV)
        colored = ((crop[:, :, 0] >= low) & (crop[:, :, 0] <= high)
                   & (crop[:, :, 1] >= 110) & (crop[:, :, 2] >= 150))
        if float(np.mean(colored[disk])) >= .55:
            return True
    return False


@dataclass(frozen=True)
class Identity:
    song_id: int
    title: str
    difficulty: str
    level: int
    cover_score: float
    runner_up_score: float
    observed_title: str
    title_confidence: float
    title_score: float
    phase: str

    def to_dict(self) -> dict:
        return asdict(self)


class SongMatcher:
    def __init__(self, repository: ChartRepository, ocr: LineOcr) -> None:
        self.repository = repository
        self.ocr = ocr
        self.shared_cover_opening_identity = os.environ.get("MAAPJSK_SHARED_COVER_OPENING_IDENTITY") == "1"
        self.cooperative_title_grayscale = os.environ.get("MAAPJSK_COOPERATIVE_TITLE_GRAYSCALE") == "1"
        self.ids, features = [], []
        self._shared_cover_verified = set()
        for song_id, song in repository.songs.items():
            jacket = song.get("jacket")
            if not jacket:
                continue
            path = _safe_local_path(repository.root, jacket["path"])
            body = path.read_bytes()
            if _sha256(body) != jacket["sha256"]:
                continue
            image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                self._shared_cover_verified.add((song_id, jacket["path"], jacket["sha256"]))
                self.ids.append(song_id)
                features.append(thumbnail(image))
        self.features = np.stack(features) if features else np.empty((0, 2304))
        self._cover_features = {}

    def read_preparation_title(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> Reading:
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV),
                           np.array([0, 0, 195], np.uint8), np.array([179, 65, 255], np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        # 封面底边会进入标题区域；先用标题下半部的字形定位横向范围，再保留范围内的浊点。
        anchors = [(x, width) for x, y, width, height, area in stats[1:]
                   if y > 0 and height >= 7 and area >= 10 and y + height >= mask.shape[0] * .55]
        if not anchors:
            return Reading("", 0.0)
        left = min(x for x, _ in anchors)
        right = max(x + width for x, width in anchors)
        foreground = np.zeros_like(mask)
        for label in range(1, count):
            x, y, width, _, area = stats[label]
            if y > 0 and area >= 2 and left <= x and x + width <= right:
                foreground[labels == label] = 255
        points = cv2.findNonZero(foreground)
        if points is None:
            return Reading("", 0.0)
        x, y, width, height = cv2.boundingRect(points)
        text = cv2.copyMakeBorder(255 - foreground[y:y + height, x:x + width], 5, 5, 6, 6,
                                 cv2.BORDER_CONSTANT, value=255)
        text = cv2.cvtColor(text, cv2.COLOR_GRAY2BGR)
        return self.ocr.read(text, (0, 0, text.shape[1], text.shape[0]))

    def registered_cover(self, song_id: int, observed_features) -> dict:
        result = {"song_id": song_id, "confirmed": False}
        cache = getattr(self, "_cover_features", None)
        if cache is None:
            cache = self._cover_features = {}
        if song_id not in cache:
            entry = self.repository.songs[song_id].get("jacket")
            if not entry:
                return result
            body = _safe_local_path(self.repository.root, entry["path"]).read_bytes()
            if _sha256(body) != entry["sha256"]:
                return result
            image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                return result
            points, descriptors = cv2.AKAZE_create().detectAndCompute(cv2.resize(image, (256, 256)), None)
            cache[song_id] = (points, descriptors)
        points, descriptors = cache[song_id]
        observed_points, observed_descriptors = observed_features
        if descriptors is None or observed_descriptors is None or len(observed_descriptors) < 2:
            return result
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors, observed_descriptors, k=2)
        matches = [first for pair in pairs if len(pair) == 2 for first, second in [pair]
                   if first.distance < .7 * second.distance]
        if len(matches) < 16:
            return result
        source = np.float32([points[match.queryIdx].pt for match in matches])
        target = np.float32([observed_points[match.trainIdx].pt for match in matches])
        transform, mask = cv2.findHomography(source, target, cv2.RANSAC, 3)
        if transform is None or mask is None:
            return result
        inliers = mask.ravel().astype(bool)
        count, ratio = int(np.count_nonzero(inliers)), float(np.mean(inliers))
        if count < 16 or ratio < .6:
            return result
        corners = cv2.perspectiveTransform(np.float32([[[0, 0], [255, 0], [255, 255], [0, 255]]]), transform)[0]
        coverage = float(cv2.contourArea(cv2.convexHull(target[inliers])) / (256 * 256))
        area = float(cv2.contourArea(corners) / (256 * 256))
        # 评级标记遮挡、轻微缩放与透视由几何配准处理；局部相似图案不能冒充整张封面。
        confirmed = (np.all(np.isfinite(corners)) and cv2.isContourConvex(corners)
                     and np.all(corners >= -32) and np.all(corners <= 287)
                     and .65 <= area <= 1.45 and coverage >= .2)
        return dict(result, confirmed=bool(confirmed), inliers=count, inlier_ratio=ratio, coverage=coverage)

    def _match_title(self, reading: Reading) -> dict:
        titles = sorted(((title_score(reading.text, song["title"]), song_id)
                         for song_id, song in self.repository.songs.items()), reverse=True)
        score, title_id = titles[0] if titles else (0.0, None)
        margin = score - (titles[1][0] if len(titles) > 1 else 0.0)
        matched = reading.confidence >= .85 and score >= .9 and margin >= .08
        return {"status": "matched" if matched else "unconfirmed", "text": reading.text,
                "confidence": reading.confidence, "best_song_id": title_id, "score": score, "margin": margin,
                "song_id": title_id if matched else None}

    def _shared_cover_identity(self, jacket, title, read_actual_difficulty, *, allow_group_title=False, read_group_title=None):
        # 同名同图不能靠下载范围消歧；完整候选从已校验主数据取得。
        if title.confidence < .85:
            return None
        try:
            master = getattr(self, "_identity_master", None)
            if master is None:
                self._identity_master = {}
                master = {}
                for name in ("musics", "musicDifficulties"):
                    entry = self.repository.manifest["master"][name]
                    body = _safe_local_path(self.repository.root, entry["path"]).read_bytes()
                    if _sha256(body) != entry["sha256"]:
                        return None
                    data = json.loads(body.decode("utf-8-sig"))
                    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
                        return None
                    master[name] = data
                groups, difficulties = {}, {}
                for item in master["musics"]:
                    groups.setdefault(normalize_title(item["title"]), []).append(item["id"])
                for row in master["musicDifficulties"]:
                    difficulties.setdefault(row["musicId"], []).append(row["musicDifficulty"])
                master = {"groups": groups, "difficulties": difficulties}
                self._identity_master = master
            if not master:
                return None
            group_title = normalize_title(title.text)
            if allow_group_title and group_title not in master["groups"]:
                # 普通曲目不追加全库排序与复读；提名必须先指向真实多条目的标题组。
                proposed_id = self.last_evidence["title"].get("best_song_id")
                proposed_song = self.repository.songs.get(proposed_id, {})
                proposed_group = normalize_title(proposed_song.get("title", ""))
                if len(master["groups"].get(proposed_group, [])) < 2:
                    return None
                # 标题组独立于封面和请求难度排名；同名条目不能互相占用次选差值。
                ranked_groups = sorted(((title_score(title.text, name), name) for name in master["groups"]), reverse=True)
                score, group_title = ranked_groups[0] if ranked_groups else (0.0, "")
                margin = score - (ranked_groups[1][0] if len(ranked_groups) > 1 else 0.0)
                if title.confidence < .9 or score < .85 or margin < .08:
                    return None
                self.last_evidence["shared_title_group"] = {"title": group_title, "text": title.text,
                    "confidence": title.confidence, "score": score, "margin": margin}
            candidates = master["groups"].get(group_title, [])
            if len(candidates) < 2 or len(set(candidates)) != len(candidates):
                return None
            self.last_evidence["shared_cover_candidates"] = candidates
            declared = [self.repository.songs[song_id]["jacket"]["sha256"] for song_id in candidates]
            if len(set(declared)) != 1:
                self.last_evidence.pop("shared_cover_candidates", None)
                return None
            if allow_group_title:
                # 同图必须只属于这个完整同名组，组外共享图不允许靠近似文字消歧。
                digest_groups = {normalize_title(song["title"]) for song in self.repository.songs.values()
                                 if (song.get("jacket") or {}).get("sha256") == declared[0]}
                if digest_groups != {group_title}:
                    return None
            if allow_group_title and normalize_title(title.text) != group_title:
                # 近似组名仅提名；整框归一灰度必须独立读回精确标题，才允许进入派发身份。
                alternate = read_group_title() if read_group_title is not None else Reading("", 0.0)
                self.last_evidence["shared_title_retry"] = {"text": alternate.text, "confidence": alternate.confidence,
                                                           "expected": group_title}
                if alternate.confidence < .9 or normalize_title(alternate.text) != group_title:
                    return None
            digest = None
            observed = cv2.AKAZE_create().detectAndCompute(cv2.cvtColor(jacket, cv2.COLOR_BGR2GRAY), None)
            checks = []
            for song_id in candidates:
                song = self.repository.songs[song_id]
                if normalize_title(song["title"]) != group_title:
                    return None
                entry = song["jacket"]
                verified = getattr(self, "_shared_cover_verified", None)
                if verified is None:
                    verified = self._shared_cover_verified = set()
                key = (song_id, entry["path"], entry["sha256"])
                if key not in verified:
                    body = _safe_local_path(self.repository.root, entry["path"]).read_bytes()
                    if _sha256(body) != entry["sha256"]:
                        return None
                    verified.add(key)
                digest = entry["sha256"]
                check = (dict(checks[0], song_id=song_id) if checks
                         else self.registered_cover(song_id, observed))
                checks.append(check)
                if not check["confirmed"]:
                    return None
            available = {}
            for song_id in candidates:
                names = master["difficulties"].get(song_id, [])
                if (not names or len(set(names)) != len(names)
                        or any(name not in {"easy", "normal", "hard", "expert", "master", "append"} for name in names)):
                    return None
                available[song_id] = names
            difficulty = read_actual_difficulty()
            eligible = [song_id for song_id, names in available.items() if difficulty in names]
            self.last_evidence["shared_cover"] = {"candidates": candidates, "sha256": digest,
                "feature_checks": checks, "master_difficulties": available, "actual_difficulty": difficulty,
                "eligible": eligible}
            return eligible[0] if len(eligible) == 1 else None
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def identify(self, jacket: np.ndarray, title: Reading, phase: str, *,
                 read_grayscale_title: Callable[[], Reading] | None = None,
                 read_actual_difficulty: Callable[[], str | None] | None = None,
                 read_group_title: Callable[[], Reading] | None = None) -> tuple[int, float, float, float]:
        cover = {"status": "unavailable", "song_id": None}
        observed_thumbnail = thumbnail(jacket)
        scores = self.features @ observed_thumbnail if len(self.ids) else np.empty(0)
        ranked = np.argsort(scores)[::-1]
        if len(ranked):
            best = float(scores[ranked[0]])
            second = float(scores[ranked[1]]) if len(ranked) > 1 else 0.0
            cover.update(status="ambiguous", best_song_id=self.ids[int(ranked[0])], score=best, runner_up_score=second)
            if best >= .85 and best - second >= .06:
                cover.update(status="matched", song_id=self.ids[int(ranked[0])], method="thumbnail")
            elif best >= .35:
                observed = cv2.AKAZE_create().detectAndCompute(cv2.cvtColor(jacket, cv2.COLOR_BGR2GRAY), None)
                checks = [self.registered_cover(self.ids[int(index)], observed) for index in ranked[:3]]
                verified = [check["song_id"] for check in checks if check["confirmed"]]
                cover["feature_checks"] = checks
                if len(verified) == 1:
                    cover.update(status="matched", song_id=verified[0], method="features")
                elif not verified and best >= .98 and best > second:
                    # 只复核整图高度相似的第一名。主体仍须在全库独立胜出，不能借此挑选同图条目。
                    inner = inner_thumbnails(self.features) @ inner_thumbnails(observed_thumbnail)[0]
                    winner = int(ranked[0])
                    score = float(inner[winner])
                    runner_up = float(np.max(np.delete(inner, winner)))
                    cover.update(inner_score=score, inner_runner_up_score=runner_up)
                    if score >= .85 and score - runner_up >= .06:
                        cover.update(status="matched", song_id=self.ids[winner], method="inner_thumbnail")
        title_evidence = self._match_title(title)
        self.last_evidence = {"phase": phase, "cover": cover, "title": title_evidence}
        cover_id = cover["song_id"]
        cover_candidate = cover.get("best_song_id")
        if (read_grayscale_title is not None and cover_id is None and title_evidence["song_id"] is None
                and title_evidence["confidence"] >= .85 and title_evidence["score"] >= .8
                and title_evidence["best_song_id"] == cover_candidate
                and cover.get("score", 0) >= .35 and cover["score"] - cover["runner_up_score"] >= .06):
            # 二值化可能丢掉浊点笔画。灰度复读仍须唯一精确匹配，并与封面首选同曲。
            alternate = self._match_title(read_grayscale_title())
            if alternate["song_id"] == cover_candidate and alternate["score"] == 1.0 and alternate["confidence"] >= .9:
                self.last_evidence["initial_title"] = title_evidence
                self.last_evidence["title"] = title_evidence = alternate
        title_id = title_evidence["song_id"]
        if (getattr(self, "shared_cover_opening_identity", False)
                and phase in {"final", "cooperative_final", "one_shot_final"} and title_id is not None):
            verified_ids = [check["song_id"] for check in cover.get("feature_checks", []) if check["confirmed"]]
            verified_titles = {normalize_title(self.repository.songs[item]["title"]) for item in verified_ids}
            verified_digests = {(self.repository.songs[item].get("jacket") or {}).get("sha256") for item in verified_ids}
            # 多条目共享整图证据也构成明确组身份，不能让组外唯一标题绕过冲突保护。
            if (len(verified_ids) >= 2 and len(verified_titles) == 1 and len(verified_digests) == 1
                    and None not in verified_digests
                    and normalize_title(self.repository.songs[title_id]["title"]) not in verified_titles):
                raise ValueError("封面与标题组身份冲突")
        if cover_id is not None and title_id is not None and cover_id != title_id:
            raise ValueError(f"封面与标题身份冲突：封面={cover_id}，标题={title_id}")
        song_id = cover_id if cover_id is not None else title_id
        if read_actual_difficulty is not None:
            shared_id = self._shared_cover_identity(jacket, title, read_actual_difficulty,
                allow_group_title=(phase in {"final", "cooperative_final", "one_shot_final"}
                                   and getattr(self, "shared_cover_opening_identity", False)),
                read_group_title=read_group_title)
            if "shared_cover_candidates" in self.last_evidence:
                if cover_id is not None and cover_id not in self.last_evidence["shared_cover_candidates"]:
                    raise ValueError("封面与同名标题候选身份冲突")
                if title_id is not None and title_id not in self.last_evidence["shared_cover_candidates"]:
                    raise ValueError("标题与同名封面候选身份冲突")
                song_id = shared_id
        if song_id is None:
            raise UnconfirmedSong(f"歌曲封面与标题均未确认：封面={cover.get('score', 0):.3f}，"
                                  f"次选={cover.get('runner_up_score', 0):.3f}，标题={title.text!r}，"
                                  f"相似度={title_evidence['score']:.3f}，置信度={title.confidence:.3f}")
        self.last_evidence["resolved_song_id"] = song_id
        self.last_evidence["identified_by"] = ("cover_and_title" if cover_id is not None and title_id is not None
                                               else "cover" if cover_id is not None else
                                               "shared_cover_difficulty" if "shared_cover" in self.last_evidence else "title")
        chosen = self.ids.index(song_id) if song_id in self.ids else None
        best = float(scores[chosen]) if chosen is not None else 0.0
        other_scores = np.delete(scores, chosen) if chosen is not None else scores
        second = float(np.max(other_scores)) if len(other_scores) else 0.0
        return song_id, best, second, title_score(title_evidence["text"], self.repository.songs[song_id]["title"])

    def read_opening_text(self, frame: np.ndarray, box: tuple[int, int, int, int], *, badge=False,
                          preserve_grayscale=False) -> Reading:
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        # 开场标题后有背景图案，难度条还会竖向移动；提取白字并完整裁剪，避免背景或字形边缘干扰。
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 0, 195], np.uint8), np.array([179, 65, 255], np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        foreground = np.zeros_like(mask)
        for label in range(1, count):
            x, y, width, height, area = stats[label]
            # 难度只含拉丁字母，可去除封面底边；日文标题保留浊点等小部件。
            keep = height >= 7 and width >= 2 and area >= 10 if badge else area >= 2
            if keep:
                foreground[labels == label] = 255
        points = cv2.findNonZero(foreground)
        if points is None:
            return Reading("", 0.0)
        x, y, width, height = cv2.boundingRect(points)
        glyphs = (cv2.cvtColor(crop[y:y + height, x:x + width], cv2.COLOR_BGR2GRAY) if preserve_grayscale
                  else foreground[y:y + height, x:x + width])
        text = cv2.copyMakeBorder(255 - glyphs, 5, 5, 6, 6,
                                 cv2.BORDER_CONSTANT, value=255)
        text = cv2.cvtColor(text, cv2.COLOR_GRAY2BGR)
        return self.ocr.read(text, (0, 0, text.shape[1], text.shape[0]))

    def read_result_title(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> Reading:
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        # 个人页标题使用灰底深字；去掉短标题后的留白，避免横向压缩漏掉长音和浊点。
        mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 0, 120)
        points = cv2.findNonZero(mask)
        if points is None:
            return Reading("", 0.0)
        x, y, width, height = cv2.boundingRect(points)
        text = cv2.cvtColor(255 - mask[y:y + height, x:x + width], cv2.COLOR_GRAY2BGR)
        text = cv2.copyMakeBorder(text, 5, 5, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        return self.ocr.read(text, (0, 0, text.shape[1], text.shape[0]))

    def _confirm_difficulty(self, badge, difficulty, requested):
        confirmed = badge.confidence >= .7 and normalize_title(badge.text) == difficulty
        self.last_evidence["difficulty"] = {"requested": requested, "text": badge.text,
                                            "confidence": badge.confidence, "confirmed": confirmed}
        if requested is None:
            self.last_evidence["difficulty"].update(source="opening_badge", actual=difficulty)
        if not confirmed:
            raise ValueError(f"实际难度不一致：请求={difficulty}，实读={badge.text!r}，置信度={badge.confidence:.3f}")

    def match(self, frame: np.ndarray, difficulty: str | None, phase: str) -> Identity:
        requested = difficulty
        if phase in {"prepare", "song_select"}:
            corners = np.float32([(910, 80), (1159, 92), (1146, 341), (897, 327)])
            target = np.float32([(0, 0), (255, 0), (255, 255), (0, 255)])
            jacket = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(corners, target), (256, 256))
            title_box, difficulty_box = (821, 340, 1227, 378), (965, 443, 1090, 483)
        elif phase in {"final", "cooperative_final", "one_shot_final"}:
            jacket = frame[390:657, 95:361]
            title_box, difficulty_box = (384, 541, 1240, 581), (65, 653, 320, 692)
        elif phase in {"cooperative_select", "cooperative_prepare"}:
            corners = ([(886, 79), (1146, 92), (1131, 355), (872, 341)] if phase == "cooperative_select"
                       else [(922, 79), (1182, 92), (1171, 355), (904, 341)])
            target = np.float32([(0, 0), (255, 0), (255, 255), (0, 255)])
            jacket = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(np.float32(corners), target), (256, 256))
            title_box = (808, 340, 1170, 379) if phase == "cooperative_select" else (839, 340, 1238, 382)
        elif phase == "cooperative_result":
            jacket = frame[19:98, 152:231]
            title_box, difficulty_box = (248, 17, 627, 59), (268, 64, 374, 103)
        else:
            raise ValueError("歌曲匹配阶段无效")
        # 两个通道都先完成判断，封面分数不足不能阻止标题提供独立身份。
        title = (self.read_opening_text(frame, title_box) if phase in {"final", "cooperative_final", "one_shot_final"} else
                 self.read_result_title(frame, title_box) if phase == "cooperative_result" else
                 self.read_preparation_title(frame, title_box))
        if phase == "cooperative_prepare" and self._match_title(title)["song_id"] is None:
            # 5V5 曲名随面板向右下倾斜，固定横条会切掉长标题末尾。旋正后只接纳唯一完整曲名。
            crop = frame[340:410, 835:1240]
            aligned = cv2.warpAffine(crop, cv2.getRotationMatrix2D((6, 25), 2.8, 1.), (405, 70))
            alternate = self.read_preparation_title(aligned, (4, 10, 403, 48))
            evidence = self._match_title(alternate)
            if evidence["song_id"] is not None and evidence["score"] == 1.:
                title = alternate
        title_options = {}
        actual_badge = []
        if difficulty is None:
            if phase != "cooperative_final":
                raise ValueError("仅协力开场可从实际难度条确定谱面")
            # 已入房后倒计时可能自动确认其他难度。先读左下角，再用实读难度消解同名封面。
            badge = self.read_opening_text(frame, difficulty_box, badge=True)
            if badge.confidence < .7 or normalize_title(badge.text) not in COOPERATIVE_DIFFICULTIES:
                badge = self.read_opening_text(frame, difficulty_box, badge=True, preserve_grayscale=True)
            difficulty = normalize_title(badge.text)
            if badge.confidence < .7 or difficulty not in COOPERATIVE_DIFFICULTIES:
                self.last_evidence = {"phase": phase, "difficulty": {"text": badge.text,
                    "confidence": badge.confidence, "confirmed": False}}
                raise ValueError(f"协力开场左下角难度未确认：{badge.text!r}")
            actual_badge.append(badge)
        if phase == "cooperative_final" and getattr(self, "cooperative_title_grayscale", False):
            title_options["read_grayscale_title"] = lambda: self.read_opening_text(frame, title_box, preserve_grayscale=True)
        shared_opening = (phase in {"final", "cooperative_final", "one_shot_final"}
                          and getattr(self, "shared_cover_opening_identity", False))
        if shared_opening:
            def group_title():
                x1, y1, x2, y2 = title_box
                gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
                image = cv2.cvtColor(255 - gray, cv2.COLOR_GRAY2BGR)
                return self.ocr.read(image, (0, 0, image.shape[1], image.shape[0]))
            title_options["read_group_title"] = group_title
        if (shared_opening or (phase in {"cooperative_prepare", "cooperative_final", "cooperative_result"}
                              and getattr(self, "cooperative_title_grayscale", False))):
            def actual_difficulty():
                if phase == "cooperative_prepare":
                    selected = [name for name in COOPERATIVE_DIFFICULTIES if cooperative_difficulty_selected(frame, name)]
                    return difficulty if selected == [difficulty] else None
                if requested is None and actual_badge:
                    return difficulty
                badge = (self.read_opening_text(frame, difficulty_box, badge=True) if phase in {"final", "cooperative_final", "one_shot_final"}
                         else self.ocr.read(frame, difficulty_box))
                if shared_opening and (badge.confidence < .7 or normalize_title(badge.text) not in
                                       {"easy", "normal", "hard", "expert", "master", "append"}):
                    # 二值字形丢笔时仅复读同帧灰度；已明确的其他难度不能被请求值覆盖。
                    initial_badge = badge
                    alternate = self.read_opening_text(frame, difficulty_box, badge=True, preserve_grayscale=True)
                    self.last_evidence["shared_cover_badge_retry"] = {
                        "initial": {"text": initial_badge.text, "confidence": initial_badge.confidence},
                        "grayscale": {"text": alternate.text, "confidence": alternate.confidence}}
                    if alternate.confidence >= .7 and normalize_title(alternate.text) in {
                            "easy", "normal", "hard", "expert", "master", "append"}:
                        badge = alternate
                actual_badge.append(badge)
                return difficulty if badge.confidence >= .7 and normalize_title(badge.text) == difficulty else None
            title_options["read_actual_difficulty"] = actual_difficulty
        try:
            song_id, best, second, similarity = self.identify(jacket, title, phase, **title_options)
        except UnconfirmedSong:
            # 只有歌曲身份可留待开场。即使曲名滚出了画面，准备页的难度条仍须独立核对。
            if phase == "prepare":
                self._confirm_difficulty(self.ocr.read(frame, difficulty_box), difficulty, requested)
            raise
        title = self.last_evidence["title"]
        song = self.repository.songs[song_id]
        chart = song["charts"].get(difficulty, {})
        self.last_evidence["chart_available"] = bool(chart)
        if phase == "one_shot_final":
            # 一键任务仅确认最终封面与标题；用户负责使任务难度和已手动选择的游戏难度一致。
            self.last_evidence["difficulty"] = {"requested": difficulty, "source": "task_setting", "confirmed": None}
        elif phase not in {"song_select", "cooperative_select", "cooperative_prepare"}:
            badge = actual_badge[0] if actual_badge else (self.read_opening_text(frame, difficulty_box, badge=True) if phase in {"final", "cooperative_final"}
                     else self.ocr.read(frame, difficulty_box))
            self._confirm_difficulty(badge, difficulty, requested)
        if difficulty not in song["charts"] and phase not in {"cooperative_prepare", "cooperative_final", "one_shot_final"}:
            raise ValueError(f"本地缺少歌曲 {song_id} 的 {difficulty} 谱面")
        if phase == "cooperative_prepare":
            confirmed = cooperative_difficulty_selected(frame, difficulty)
            self.last_evidence["difficulty"] = {"requested": difficulty, "confirmed": confirmed}
            if not confirmed:
                raise ValueError(f"协力实际难度未选中：{difficulty}")
        return Identity(song_id, song["title"], difficulty, chart.get("play_level", 0), best, second,
                        title["text"], title["confidence"], similarity, phase)
