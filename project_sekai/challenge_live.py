from __future__ import annotations

from dataclasses import asdict
import time

import numpy as np

from .live_end import LIFE_HUD_AREA, blank_transition
from .challenge_rewards import ChallengeRewards, REWARD_MODES
from .solo_live import DIFFICULTY_POINTS, SoloLive, is_light_mode
from .song_identity import normalize_title


# 顺序对应日服选人页左侧队伍和队内卡片，切换后还要从画面复核名字。
TEAMS = {
    "VirtualSinger": ("初音ミク", "鏡音リン", "鏡音レン", "巡音ルカ", "MEIKO", "KAITO"),
    "LeoNeed": ("星乃一歌", "天馬咲希", "望月穂波", "日野森志歩"),
    "MoreMoreJump": ("花里みのり", "桐谷遥", "桃井愛莉", "日野森雫"),
    "VividBadSquad": ("小豆沢こはね", "白石杏", "東雲彰人", "青柳冬弥"),
    "WonderlandsShowtime": ("天馬司", "鳳えむ", "草薙寧々", "神代類"),
    "Nightcord": ("宵崎奏", "朝比奈まふゆ", "東雲絵名", "暁山瑞希"),
}
TEAM_Y = (136, 224, 312, 400, 488, 576)
CARD_X = {6: (267, 448, 629, 811, 992, 1173), 4: (312, 584, 856, 1128)}


def validate_character(team, character):
    if not isinstance(team, str) or team not in TEAMS or character not in TEAMS[team]:
        raise ValueError("请在所选队伍中选择挑战角色")


def selected_team(frame):
    selected = []
    for team, y in zip(TEAMS, TEAM_Y):
        b, g, r = frame[y - 33:y + 33, 14:154].transpose(2, 0, 1)
        if np.mean((b > 185) & (g > 203) & (r < 160)) > .45:
            selected.append(team)
    return selected[0] if len(selected) == 1 else None


def daily_marker(frame):
    # 只在确认的 LIVE 菜单读取挑战按钮的红色叹号，缺标时不能假称今天已演出。
    b, g, r = frame[338:373, 882:919].transpose(2, 0, 1)
    pink = np.count_nonzero((r > 225) & (g < 150) & (b > 100) & (b < 195))
    if pink >= 360:
        return True
    if pink < 40:
        return False
    return None


class ChallengeLive(SoloLive):
    task_label = "挑战演出"

    def __init__(self, *args, team, character, reward="crystal", **kwargs):
        validate_character(team, character)
        if reward not in REWARD_MODES:
            raise ValueError("挑战演出自选奖励无效")
        self.reward = reward
        super().__init__(*args, **kwargs)
        self.team, self.character = team, character
        self.stage = None

    def _text(self, frame, box, expected):
        reading = self.ocr.read(frame, box)
        return reading.confidence >= .85 and normalize_title(reading.text) == normalize_title(expected)

    def _safe(self, frame):
        return (not blank_transition(frame)
                and self.navigator.match(frame, "playing")[0] < self.navigator.threshold
                and self.navigator.match(frame, "life_hud", LIFE_HUD_AREA)[0] < self.navigator.threshold)

    def _menu_status(self, frame):
        if (not self._safe(frame) or self.navigator.match(frame, "live_menu")[0] < self.navigator.threshold
                or not self._text(frame, (704, 361, 897, 405), "チャレンジライブ")):
            raise RuntimeError("未确认 LIVE 菜单的挑战演出入口")
        return daily_marker(frame)

    def enter_challenge(self):
        self.navigator.return_to_home()
        self.navigator.tap(1194, 649, "主页 Live")
        first = self._menu_status(self.navigator.wait_stable_live_menu())
        self.pause(.4)
        second = self._menu_status(self.screenshot())
        if first is None or second != first:
            raise RuntimeError("今日挑战提示不稳定，未进入挑战演出")
        if not first:
            self.log("未见今日挑战提示，可能已完成，本次跳过，未开演")
            self.navigator.return_to_home()
            return False
        self.navigator.tap(756, 390, "挑战演出")
        return True

    def _character_page(self, frame):
        if (self._safe(frame)
                and self._text(frame, (574, 23, 854, 62), "今週のチャレンジスタンプ")
                and self._text(frame, (529, 653, 913, 693), "キャラクターを選択してください")):
            return selected_team(frame)
        return None

    def _stage(self, frame, label_box, value_box):
        if self._text(frame, label_box, "STAGE"):
            number = self.ocr.read(frame, value_box)
            if number.confidence >= .85 and number.text.isdecimal() and int(number.text) > 0:
                return int(number.text)
        return None

    def _card(self, frame):
        names = TEAMS[self.team]
        x = CARD_X[len(names)][names.index(self.character)]
        width, stage_x = (75, x - 43) if len(names) == 6 else (105, x - 82)
        # 望月穂波的繁体异体字在本机 OCR 中稳定出现，只接受完整姓名。
        for half in (width, width - 12):
            name = self.ocr.read(frame, (x - half, 492, x + half, 540))
            if name.confidence >= .85 and normalize_title(name.text).replace("穗", "穂") == normalize_title(self.character):
                stage = self._stage(frame, (stage_x - 30, 577, stage_x + 30, 602),
                                    (stage_x - 25, 596, stage_x + 25, 624))
                if stage is None:
                    raise RuntimeError(f"{self.character} 的 STAGE 未确认，请检查角色是否解锁")
                return x, stage
        raise RuntimeError(f"未在所选队伍确认角色 {self.character}，拒绝改选其他角色")

    def _wait_team(self, wanted=None):
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            frame = self.screenshot()
            team = self._character_page(frame)
            if team and (wanted is None or team == wanted):
                return team, frame
            self.pause(.3)
        raise TimeoutError("未确认挑战演出选人页或指定队伍，请检查是否已解锁、今天是否已完成")

    def open_song_select(self):
        current, frame = self._wait_team()
        if current != self.team:
            self.navigator.tap(80, TEAM_Y[tuple(TEAMS).index(self.team)], "切换挑战队伍")
            self.pause(.5)
            _, frame = self._wait_team(self.team)
        x, stage = self._card(frame)
        self.pause(.3)
        confirmation = self.screenshot()
        if self._character_page(confirmation) != self.team or self._card(confirmation) != (x, stage):
            raise RuntimeError("挑战角色在点击前发生变化")
        self.stage = stage
        self.last_report["challenge"] = {"team": self.team, "character": self.character, "stage": stage}
        self.navigator.tap(x, 370, f"挑战角色 {self.character}")
        return self.navigator.wait("song_select")

    def wait_preparation(self):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            frame = self.screenshot()
            if self._safe(frame) and self._text(frame, (471, 150, 692, 192), "チャレンジステージ"):
                stage = self._stage(frame, (530, 220, 586, 240), (534, 233, 582, 256))
                if stage is not None:
                    if stage != self.stage:
                        raise RuntimeError("准备页与所选挑战角色的 STAGE 不一致，拒绝开演")
                    return frame
            self.pause(.3)
        raise TimeoutError("未确认挑战准备页，请检查所选歌曲、难度和角色编队")

    def _auto_state(self, frame):
        area = (490, 615, 705, 709)
        off, on = (self.navigator.match(frame, name, area)[0] >= self.navigator.threshold
                   for name in ("auto_off", "auto_on"))
        if off == on:
            raise RuntimeError("挑战演出 AUTO 状态不明确")
        return on

    def prepare_round(self, report, directory, bonus_snapshot, bonus_consumption, recovery_mode, recovery_count):
        # 挑战准备页没有体力面板，普通单人的消耗和回复控件在这里不能点击。
        report["bonus"] = {"availability": "not_applicable"}
        frame = self.wait_preparation()
        if self._auto_state(frame):
            self.navigator.tap(620, 667, "关闭挑战演出 AUTO")
            self.pause(.5)
            frame = self.wait_preparation()
            if self._auto_state(frame):
                raise RuntimeError("挑战演出 AUTO 未关闭")
        for _ in range(5):
            mode = self.ocr.read(frame, (43, 647, 153, 685))
            if is_light_mode(mode):
                report["background"] = asdict(mode)
                self.log(f"挑战准备已确认：{self.character} STAGE {self.stage}，AUTO 关闭、轻量背景")
                return
            self.navigator.tap(94, 665, "切换到轻量演出")
            self.pause(.4)
            frame = self.wait_preparation()
        raise RuntimeError("未确认挑战演出的轻量背景")

    def confirm_ready(self, identity):
        frame = self.wait_preparation()
        if self._auto_state(frame) or not is_light_mode(self.ocr.read(frame, (43, 647, 153, 685))):
            raise RuntimeError("挑战演出开演前 AUTO 或背景状态发生变化")
        actual = self.matcher.match(frame, identity.difficulty, "prepare")
        if actual.song_id != identity.song_id:
            raise RuntimeError("挑战演出开演前歌曲发生变化")

    def start(self, chart, identity, report, directory, **kwargs):
        def ready():
            self.confirm_ready(identity)
            self.navigator.tap(1013, 563, "开始挑战演出")

        return super().start(chart, identity, report, directory, ready_action=ready, **kwargs)

    def collect(self, report, directory):
        rewards = ChallengeRewards(self, report, directory, self.reward)
        return super().collect(report, directory, handle_overlay=rewards.handle)

    def run(self, count, difficulty, song_mode, offset_ms=0, *, bonus_consumption=0, recovery_mode="off",
            play_failure_retry_count=0, song_name=None, **kwargs):
        if count != 1 or play_failure_retry_count != 0 or recovery_mode != "off" or bonus_consumption != 0:
            raise ValueError("挑战演出仅限一曲，不设置体力、不用药、不自动重试")
        if difficulty not in {*DIFFICULTY_POINTS, "append"} or song_mode not in {"current", "random", "specified"}:
            raise ValueError("挑战演出选曲或难度无效")
        if song_mode == "specified":
            self.resolve_specified_song(song_name, difficulty)
        self.device.preflight()
        self.performed_rounds = self.completed_rounds = 0
        if not self.enter_challenge():
            return []
        return super().run(1, difficulty, song_mode, offset_ms, bonus_consumption=0, song_name=song_name, **kwargs)
