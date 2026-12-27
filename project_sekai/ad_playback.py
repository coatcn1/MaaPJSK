from __future__ import annotations

from .ad_controls import tiktok_reveal, visible_control
from .diagnostics import enabled
from .song_identity import write_image
from .uu_game_start import GAME, focused_app


STORE = "com.android.vending"
PLAYER_ACTIVITIES = frozenset((
    "AdActivity", "RewardedAdActivity", "UnityAdsFullscreenActivity",
    "UnityAdsFullscreenTransparentActivity", "AppLovinFullscreenActivity",
    "AppLovinFullscreenImmersiveActivity", "MaxFullscreenActivity",
    "TTRewardVideoActivity", "TTRewardExpressVideoActivity", "TTFullScreenVideoActivity",
    "TTFullScreenExpressVideoActivity", "TTPlayableLandingPageActivity", "TTLandingPageActivity",
    "MBRewardVideoActivity", "MBCommonActivity", "VungleActivity", "VungleWebViewActivity",
    "FullScreenHolder", "InterstitialActivity", "RewardedVideoActivity", "IronSourceActivity",
))
WATCH_LIMIT = 150.
MIN_PLAYBACK = 32.
REVEAL_AFTER = 70.
MAX_CONTROLS = 4
MAX_STORE_RETURNS = 2


class AdPlayback:
    """仅在本任务确认观看后处理前台广告。奖励页、播放器和商店使用相互独立的证据。"""

    def __init__(self, task, attempt):
        self.task = task
        self.attempt = attempt
        self.started = task.clock()
        self.deadline = self.started + WATCH_LIMIT
        self.player_since = None
        self.controls = []
        self.attempt.update(controls=self.controls, foreground=[], store_returns=0)
        self.next_sample = iter((4, 35, 65, 95, 125))
        self.sample_at = next(self.next_sample)
        self.last_focus = None
        self.previous = None
        self.blocked = None
        self.missing = 0
        self.in_store = False
        self.revealed = False

    def remaining(self):
        self.task.check_stop()
        if self.task.clock() >= self.deadline:
            self.attempt["status"] = "timeout"
            raise TimeoutError("广告等待达到 150 秒，未确认返回奖励页，保留当前画面")
        return self.deadline-self.task.clock()

    def pause(self, duration):
        self.task.pause(min(duration, self.remaining()))

    def focus(self):
        self.remaining()
        current = focused_app(self.task.device.checked_shell("dumpsys window"))
        self.remaining()
        return current

    def record_focus(self, current):
        if self.last_focus == current:
            return
        self.previous = None
        self.last_focus = current
        package, activity = current
        if len(self.attempt["foreground"]) < 24:
            # 外部窗口只留类别，不采集其他应用的内容和包名。
            name = activity if package == GAME else "store" if package == STORE else "external" if package else "unknown"
            self.attempt["foreground"].append({"at": round(self.task.clock()-self.started, 2), "page": name})
            self.task.persist()

    def store(self, current):
        # 不在商店取图、识别或点击。只有从已见的广告明确进入 Google Play 时才允许单次返回。
        if self.player_since is None:
            raise RuntimeError("未确认广告播放器就进入商店，停止操作")
        if self.in_store:
            self.pause(.65)
            return
        if self.attempt["store_returns"] >= MAX_STORE_RETURNS:
            raise RuntimeError("广告多次转到 Google Play，停止追加返回")
        self.pause(.55)
        if self.focus() != current:
            return
        self.task.log("广告转到 Google Play，尝试返回原播放器")
        if self.focus() != current:
            return
        self.attempt["store_returns"] += 1
        self.attempt["back_requests"] += 1
        self.in_store = True
        self.task.persist()
        if self.focus() != current:
            return
        self.task.device.checked_back()
        self.pause(1.)

    def detect(self, frame, elapsed):
        if elapsed < MIN_PLAYBACK or len(self.controls) >= MAX_CONTROLS:
            return None
        ocr = getattr(self.task.pages, "ocr", None)
        button = visible_control(frame, ocr, self.last_focus[1] if self.last_focus else None)
        if button is not None:
            return button
        if not self.revealed and not self.controls and elapsed >= REVEAL_AFTER:
            return tiktok_reveal(frame, ocr)
        return None

    def player(self, current, frame):
        task = self.task
        now = task.clock()
        if self.player_since is None:
            self.player_since = now
            self.attempt["status"] = "playing"
            task.persist()
        elapsed = now - self.player_since
        if self.in_store:
            self.in_store = False
            self.blocked = None
            self.previous = None
            task.log("已回到广告播放器，等待关闭或跳过按钮")
        if enabled() and elapsed >= self.sample_at:
            write_image(task.directory / f"ad-{self.attempt['index']:02d}-player-{self.sample_at:03d}.png", frame)
            self.sample_at = next(self.next_sample, float("inf"))
        control = self.detect(frame, elapsed)
        if control is None:
            self.previous = None
            self.missing += 1
            if self.missing >= 3:
                self.blocked = None
            self.pause(1.3 if elapsed < MIN_PLAYBACK else .72)
            return
        self.missing = 0
        if control.agrees(self.blocked):
            self.pause(.9)
            return
        if not control.agrees(self.previous):
            self.previous = control
            self.pause(.48)
            return
        self.previous = None
        action = {"close": "关闭", "skip": "跳过", "reveal": "在已识别的 TikTok 空白边缘唤出控件"}[control.kind]
        task.log(f"广告第 {self.attempt['index']} 次，确认{action}")
        # 日志与截图落盘可能耗时。最后一次前台和画面复查之后不再进行其他耗时工作。
        if self.focus() != current:
            return
        state, fresh = task.observe()
        self.remaining()
        if state["state"] != "unknown" or state.get("reason") or not control.agrees(self.detect(fresh, elapsed)):
            return
        if self.focus() != current:
            return
        self.revealed |= control.kind == "reveal"
        self.blocked = control
        record = dict(action=control.kind, point=[control.x, control.y], seconds=round(elapsed, 2))
        self.controls.append(record)
        task.device.tap(control.x, control.y)
        record["acknowledged"] = True
        task.persist()
        write_image(task.directory / f"ad-{self.attempt['index']:02d}-control-{len(self.controls)}.png", fresh)
        self.pause(1.2)

    def watch(self):
        if not self.attempt.get("start_requested"):
            raise RuntimeError("未确认本任务广告启动，停止操作")
        self.task.log(f"广告第 {self.attempt['index']} 次，等待播放及可确认的关闭或跳过按钮")
        while True:
            current = self.focus()
            self.record_focus(current)
            package, activity = current
            if package == STORE:
                self.store(current)
                continue
            if not package:
                self.pause(.6)
                continue
            if package != GAME:
                raise RuntimeError("前台已离开游戏且并非 Google Play，停止广告操作")
            state, frame = self.task.observe()
            self.remaining()
            if self.focus() != current:
                self.previous = None
                self.task.last_frame = None
                continue
            if state["state"] == "rewards" and self.player_since is not None and activity not in PLAYER_ACTIVITIES:
                return self.task.record_return(self.attempt, state)
            if state["state"] in {"home", "map", "street", "street_cm", "world_map", "title"}:
                raise RuntimeError("已离开广告且未确认奖励页，停止操作")
            if state["state"] == "watch_confirm" and self.task.clock()-self.started >= 5:
                raise RuntimeError("仍在观看确认弹窗，停止追加请求")
            if activity in PLAYER_ACTIVITIES and state["state"] == "unknown" and not state.get("reason"):
                self.player(current, frame)
            else:
                self.previous = None
                self.pause(.7)
