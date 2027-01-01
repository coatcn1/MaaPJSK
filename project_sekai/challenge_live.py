from __future__ import annotations

from dataclasses import asdict
import time

import numpy as np

from .live_end import LIFE_HUD_AREA, blank_transition
from .challenge_rewards import ChallengeRewards, REWARD_MODES
from .device import navigation_read
from .failure_retry import validate_retry_count
from .navigator import ENTRY_RESTART_AFTER, request_live_entry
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


class _UnconfirmedChallengeMenu(RuntimeError):
    """尚未取得没有演奏或其他页面冲突的 LIVE 菜单。"""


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
        self._daily_ready = False

    def _text(self, frame, box, expected):
        reading = self.ocr.read(frame, box)
        return reading.confidence >= .85 and normalize_title(reading.text) == normalize_title(expected)

    def _safe(self, frame):
        return (not blank_transition(frame)
                and self.navigator.match(frame, "playing")[0] < self.navigator.threshold
                and self.navigator.match(frame, "life_hud", LIFE_HUD_AREA)[0] < self.navigator.threshold)

    def _menu_status(self, frame):
        if (not self._safe(frame) or self.navigator.match(frame, "live_menu")[0] < self.navigator.threshold
                or any(self.navigator.match(frame, key)[0] >= self.navigator.threshold
                       for key in ("home", "song_select", "prepare"))):
            raise _UnconfirmedChallengeMenu("未确认 LIVE 菜单的挑战演出入口")
        if not self._text(frame, (704, 361, 897, 405), "チャレンジライブ"):
            return None
        return daily_marker(frame)

    def _entry_read(self, read):
        return navigation_read(read, check_stop=self.navigator._check_stop, retry_log=self.log, pause=self.pause)

    def _read_daily(self, frame):
        previous = None
        menu_confirmations = 0
        for attempt in range(6):
            if attempt:
                self.pause(.4)
                frame = self._entry_read(self.screenshot)
            # 入口闪动和转场只等新帧。末尾仍不能连续确认菜单时不能继续操作。
            try:
                current = self._menu_status(frame)
            except _UnconfirmedChallengeMenu:
                menu_confirmations = 0
                current = None
            else:
                menu_confirmations += 1
            if current is not None and current == previous:
                if current:
                    return True
                reason = "未见今日挑战提示，今日可能已完成"
                break
            if attempt == 1:
                self.log("今日挑战提示暂不稳定，重新读取 LIVE 菜单")
            previous = current
        else:
            if menu_confirmations < 2:
                raise RuntimeError("多次复查仍未确认 LIVE 菜单的挑战演出入口，未执行点击")
            reason = "多次复查仍无法确定今日挑战是否可用"
        # 缺标与读数不确定都不点挑战入口，更不能把跳过计作已经演出。
        self.navigator.return_to_home()
        self.log(f"{reason}，本次跳过，未开演，继续后续任务")
        return False

    def check_daily(self):
        self._daily_ready = False
        self.performed_rounds = self.completed_rounds = 0
        self._entry_read(self.device.preflight)
        self.navigator.return_to_home()
        request_live_entry(self.navigator, 1194, 649, "主页 Live")
        try:
            frame = self.navigator.wait_stable_live_menu()
        except TimeoutError:
            # 菜单入口已在原期限内重试。只读确认仍在主页才可跳过，未知页面不代按返回。
            self._entry_read(self.device.preflight)
            self.navigator.return_to_home(max_backs=0)
            self.log("多次尝试仍未打开 LIVE 菜单，已确认在主页，跳过本次挑战并继续后续任务")
            return False
        self._daily_ready = self._read_daily(frame)
        return self._daily_ready

    def enter_challenge(self):
        if getattr(self, "_daily_ready", False):
            # MFA 查询校准与指定歌曲期间可能跨日或切页，不能凭旧的可用标记进场。
            self._daily_ready = False
            if not self._read_daily(self._entry_read(self.screenshot)):
                return False
        elif not self.check_daily():
            return False
        self._daily_ready = False
        request_live_entry(self.navigator, 756, 390, "挑战演出")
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
        previous, requests, restarted = None, 1, False
        retry_at = time.monotonic() + 1.
        while time.monotonic() < deadline:
            frame = self._entry_read(self.screenshot)
            team = self._character_page(frame)
            if team and (wanted is None or team == wanted):
                return team, frame
            source = team if wanted is not None else None
            if wanted is None and not team:
                try:
                    source = "menu" if self._menu_status(frame) is True else None
                except _UnconfirmedChallengeMenu:
                    pass
            if source and source == previous and retry_at <= time.monotonic() < deadline:
                if wanted is not None:
                    request_live_entry(self.navigator, 80, TEAM_Y[tuple(TEAMS).index(wanted)], "切换挑战队伍")
                elif requests >= ENTRY_RESTART_AFTER and not restarted:
                    restarted = True
                    if self.navigator.restart_stalled_entry("live_menu"):
                        request_live_entry(self.navigator, 1194, 649, "主页 Live")
                        self.navigator.wait_stable_live_menu(allow_restart=False)
                        deadline = time.monotonic() + 12
                else:
                    requests += 1
                    request_live_entry(self.navigator, 756, 390, "挑战演出")
                source, retry_at = None, time.monotonic() + 1.
            previous = source
            self.pause(.3)
        raise TimeoutError("未确认挑战演出选人页或指定队伍，请检查是否已解锁、今天是否已完成")

    def open_song_select(self):
        current, frame = self._wait_team()
        if current != self.team:
            request_live_entry(self.navigator, 80, TEAM_Y[tuple(TEAMS).index(self.team)], "切换挑战队伍")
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
        difficulty = identity.difficulty if identity is not None else self.last_report["requested_difficulty"]
        actual = self.match_before_opening(frame, difficulty, "prepare", "ready")
        if actual is not None and identity is not None and actual.song_id != identity.song_id:
            raise RuntimeError("挑战演出开演前歌曲发生变化")
        return actual

    def start(self, chart, identity, report, directory, **kwargs):
        def ready():
            actual = self.confirm_ready(identity)
            if identity is None and actual is not None:
                # 此时才确认的歌曲也在开演前校验本地谱面，后续最终封面仍须与其一致。
                report["ready_identity"] = actual.to_dict()
                kwargs["on_final_identity"](actual)
            self.navigator.tap(1013, 563, "开始挑战演出")
            return actual

        return super().start(chart, identity, report, directory, ready_action=ready, **kwargs)

    def collect(self, report, directory):
        rewards = ChallengeRewards(self, report, directory, self.reward)
        return super().collect(report, directory, handle_overlay=rewards.handle)

    def prepare_retry(self):
        # 失败退出后仍以游戏当前的提示为准，不能继承首次进入时的可用状态。
        self._daily_ready = False
        return self.enter_challenge()

    def run(self, count, difficulty, song_mode, offset_ms=0, *, bonus_consumption=0, recovery_mode="off",
            play_failure_retry_count=0, song_name=None, **kwargs):
        validate_retry_count(play_failure_retry_count)
        if count != 1 or recovery_mode != "off" or bonus_consumption != 0:
            raise ValueError("挑战演出每日完成一曲，不设置体力、不用药")
        if difficulty not in {*DIFFICULTY_POINTS, "append"} or song_mode not in {"current", "random", "specified"}:
            raise ValueError("挑战演出选曲或难度无效")
        if song_mode == "specified":
            self.resolve_specified_song(song_name, difficulty)
        self.performed_rounds = self.completed_rounds = 0
        if not self.enter_challenge():
            return []
        return super().run(1, difficulty, song_mode, offset_ms, bonus_consumption=0, song_name=song_name,
                           play_failure_retry_count=play_failure_retry_count, **kwargs)
