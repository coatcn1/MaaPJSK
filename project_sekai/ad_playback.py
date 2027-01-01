from __future__ import annotations

from .ad_android import APPLOVIN, active_window_command, ad_focus, read_native_layer, return_command, task_pair
from .ad_controls import UNITY_WEB_DISPLAY, AdWindow, read_window, web_overlay_control
from .device import DeviceReadError
from .uu_game_start import GAME, GAME_ACTIVITIES


STORE = "com.android.vending"
PLAYER_ACTIVITIES = frozenset((
    "AdActivity", "RewardedAdActivity", "UnityAdsFullscreenActivity",
    "UnityAdsFullscreenTransparentActivity", "AppLovinFullscreenActivity",
    "AppLovinFullscreenImmersiveActivity", "MaxFullscreenActivity",
    "TTRewardVideoActivity", "TTRewardExpressVideoActivity", "TTFullScreenVideoActivity",
    "TTFullScreenExpressVideoActivity", "TTPlayableLandingPageActivity", "TTLandingPageActivity",
    "MBRewardVideoActivity", "MBCommonActivity", "VungleActivity", "VungleWebViewActivity",
    "FullScreenHolder", "InterstitialActivity", "RewardedVideoActivity", "IronSourceActivity", "InMobiAdActivity",
))
WATCH_LIMIT = 150.
MIN_PLAYBACK = 32.
TIMER_CLEAR_WAIT = 2.
STORE_SETTLE = 1.5
REWARD_SETTLE = 1.5
MAX_CONTROLS = 4
MAX_STORE_RETURNS = 2
SWITCH_AFTER = 120.
MIN_STALLED = 15.
_WAIT_REASONS = {
    "pending": "Android 暂未返回界面树",
    "unavailable": "界面树不完整",
    "countdown": "仍有倒计时",
    "ambiguous": "同时出现多个候选按钮",
    "video": "仍在视频页，尚未出现结束控件",
    "native_video": "仍在原生视频页，等待视频层退出",
    "unverified_native": "未能确认此前的原生视频层，等待有明确标识的按钮",
    "requires_full_tree": "压缩树缺少完整层级，等待下一次完整读取",
    "control": "当前仍是已操作过的控件，正在等待页面变化",
    "waiting": "已读取界面树，当前页面没有匹配的跳过或关闭控件",
}


def is_player(activity):
    return activity in PLAYER_ACTIVITIES or activity.startswith("sdk:")


class AdPlayback:
    """在已请求的广告播放器内只读前台和 Android 界面树。回到游戏主窗口后才核对奖励页。"""

    def __init__(self, task, attempt):
        self.task = task
        self.attempt = attempt
        self.started = task.clock()
        self.deadline = self.started + WATCH_LIMIT
        self.controls = []
        self.attempt.update(controls=self.controls, foreground=[], store_returns=0, read_retries=0,
                            ui_reads=0, ui_pending=0, ui_state_counts={}, orientations=[])
        self.next_read = 4.
        self.next_wait_log = 40.
        self.play_seconds = 0.
        self.last_focus = self.last_player_at = self.resumed_at = None
        self.in_store = False
        self.blocked = None
        self.switch_from = None
        self.pending_trees = 0
        self.compact = False
        self.timer_active = False
        self.reset_detection()

    def reset_detection(self, *, keep_playback=False):
        if not keep_playback:
            self.active_at = None
            self.native_video_seen = False
            self.pending_trees = 0
            self.needs_full_tree = False
            self.active_tree = False
            self.compact = self.timer_active = False
            self.stalled_at = None
            self.return_candidate = None
            self.same_ad_after_switch = False
        self.previous_method = None
        self.previous = self.size = self.clear_since = self.tiktok_layout = None
        self.matches = self.timer_samples = self.missing = 0

    def remaining(self):
        self.task.check_stop()
        left = self.deadline - self.task.clock()
        if left <= 0:
            in_game = (self.attempt["status"] == "playing" and self.last_focus is not None
                       and self.last_focus[0] == GAME and self.last_focus[1] in GAME_ACTIVITIES)
            self.attempt["status"] = "timeout"
            if in_game:
                raise TimeoutError("广告已退出，150 秒内未确认游戏奖励列表，保留当前游戏页面")
            raise TimeoutError("广告等待达到 150 秒，未确认返回奖励页，保留当前页面")
        return left

    def pause(self, duration):
        self.task.pause(min(duration, self.remaining()))

    def focus(self):
        self.remaining()
        current = ad_focus(self.task.device.checked_shell("dumpsys window"), PLAYER_ACTIVITIES)
        self.remaining()
        return current

    def record_focus(self, current):
        if self.last_focus == current:
            return
        self.reset_detection()
        self.last_focus = current
        self.task.last_frame = None
        package, activity = current
        if package == GAME and not is_player(activity):
            self.last_player_at = None
        if len(self.attempt["foreground"]) < 24:
            # 外部窗口只留类别，不采集其他应用的内容和包名。
            name = activity if package == GAME else "store" if package == STORE else "external" if package else "unknown"
            self.attempt["foreground"].append({"at": round(self.task.clock()-self.started, 2), "page": name})
            self.task.persist()

    def alternate_control(self, current, window, xml, elapsed):
        # 系统 View 与无障碍树是两条独立来源。只在常规路径没有目标时查询，绝不覆盖倒计时或歧义。
        probe = getattr(self.task.device, "ad_activity_views", None)
        if (current[1] != APPLOVIN or not probe or self.timer_active
                or elapsed < MIN_PLAYBACK or (xml is not None and window.status != "waiting")
                or (xml is None and not self.native_video_seen) or window.tiktok_layout
                or (window.size is not None and window.size != (1280, 720))):
            return None
        self.attempt["system_reads"] = self.attempt.get("system_reads", 0) + 1
        try:
            layer = read_native_layer(probe(), current[1])
        except InterruptedError:
            raise
        except (DeviceReadError, OSError):
            self.task.check_stop()
            self.attempt["system_read_errors"] = self.attempt.get("system_read_errors", 0) + 1
            return None
        if not layer:
            return None
        self.attempt["last_system_layer"] = layer.kind
        if layer.kind == "native" and self.native_video_seen:
            return layer.control
        if layer.kind == "web" and xml is not None and not self.native_video_seen:
            return web_overlay_control(xml)
        return None

    def try_activity_return(self, current, stalled):
        task = self.task
        if not stalled or self.in_store or self.timer_active:
            self.stalled_at = None
            self.return_candidate = None
            return
        if task.ad_owner is None or "activity_return" in task.report:
            return
        now = task.clock()
        if self.stalled_at is None:
            self.stalled_at = now
            self.return_candidate = None
        if (now - self.started < SWITCH_AFTER or self.play_seconds < 90.
                or now - self.stalled_at < MIN_STALLED or self.remaining() < 10.):
            return
        if self.return_candidate is None and self.remaining() < 12.:
            return
        # 两次核栈之间走完整的一轮控件查询。期间如果出现新按钮、倒计时或窗口切换，优先按新状态处理。
        try:
            player = task_pair(task.device.ad_activity_stack(), task.ad_owner, current[1])
        except InterruptedError:
            raise
        except (DeviceReadError, OSError):
            task.check_stop()
            player = None
        if not player or self.focus() != current:
            self.stalled_at = None
            self.return_candidate = None
            return
        if self.return_candidate is None:
            self.return_candidate = player
            return
        if self.return_candidate != player or self.remaining() < 10.:
            self.stalled_at = None
            self.return_candidate = None
            return
        self.switch_from = player
        event = dict(index=self.attempt["index"], at=round(task.clock() - self.started, 2),
                     requested=True, original_game_confirmed=False)
        task.report["activity_return"] = event
        # 先在内存耗掉整批唯一机会，回执异常也不重发。系统受理不能证明原实例已恢复或奖励到账。
        try:
            result = task.device.checked_shell(return_command(task.ad_owner))
            event["shell_ok"] = not any(word in result.lower() for word in ("error", "exception", "denied"))
        except InterruptedError:
            raise
        except (DeviceReadError, OSError):
            task.check_stop()
            event["shell_ok"] = False
        task.persist()
        task.log("广告长时间没有可用操作，已请求安卓切回原游戏页面，等待核实返回结果，奖励未确认")
        self.pause(1.)

    def store(self, current):
        # 同一次商店访问最多返回一次。启动过渡页发生切换时，重新确认新前台。
        if self.in_store:
            self.pause(.65)
            return
        if self.last_player_at is None or self.task.clock()-self.last_player_at > 8:
            raise RuntimeError("未确认从广告播放器进入商店，停止操作")
        if self.attempt["back_requests"] >= MAX_STORE_RETURNS:
            raise RuntimeError("广告多次转到 Google Play，停止追加返回")
        self.pause(.55)
        if self.focus() != current:
            return
        self.task.log("广告转到 Google Play，尝试返回原播放器")
        if self.focus() != current:
            return
        self.attempt["back_requests"] += 1
        self.in_store = True
        self.task.device.checked_back()
        self.task.persist()
        self.pause(1.)

    def returned_from_store(self):
        self.in_store = False
        self.attempt["store_returns"] += 1
        self.resumed_at = self.task.clock()
        self.blocked = None
        self.reset_detection()
        self.task.persist()

    def detect(self, window, elapsed):
        # 商店返回后即使仍显示原文也不能重进，必须等待新出现的跳过或关闭控件。
        if window.control and window.control.kind == "store" and (self.controls or self.attempt["back_requests"]):
            return None
        if window.control and window.control.source.startswith("inmobi_"):
            # 只有明确收起覆盖层后，才重新允许确认底下卡片的关闭键。相同面板、反向变化或未知结构不重试。
            previous = [c for c in self.controls if c["source"].startswith("inmobi_")]
            if previous and not (len(previous) == 1 and previous[0]["source"] == "inmobi_close"
                                 and window.control.source == "inmobi_card_close"
                                 and list(window.control.bounds) == previous[0]["bounds"]):
                return None
        # 无文字网页控件没有可验证的操作名称。同一种布局即使经历商店往返，也只试一次。
        if window.control and window.control.source.startswith("applovin_") and any(
                c["source"] == window.control.source for c in self.controls):
            return None
        reveal_allowed = not self.controls and not self.attempt["back_requests"]
        if self.tiktok_layout != window.tiktok_layout:
            self.tiktok_layout = window.tiktok_layout
            self.timer_samples = 0
            self.clear_since = None
        if reveal_allowed and window.tiktok_layout and window.timer:
            self.timer_samples += 1
            self.clear_since = None
            if self.timer_samples == 1:
                # 完整树可能耗时数秒，按通常的九秒间隔会错过短倒计时。只提前第二次取样，不提前输入。
                self.next_read = min(self.next_read, elapsed + 2.)
            if self.timer_samples == 2:
                self.attempt["tiktok_timer_seen"] = round(elapsed, 2)
                self.task.log("界面树已确认 TikTok 倒计时，等待计时控件消失")
        elif reveal_allowed and window.reveal and self.timer_samples >= 2:
            if self.clear_since is None:
                self.clear_since = elapsed
            if elapsed >= MIN_PLAYBACK and elapsed-self.clear_since >= TIMER_CLEAR_WAIT:
                # 仅在同一双栏布局、原倒计时消失、右上区域始终未被任何控件覆盖时尝试一次。
                return window.reveal
        else:
            self.timer_samples = 0
            self.clear_since = None
        return window.control if elapsed >= MIN_PLAYBACK else None

    def record_window(self, state, window, elapsed):
        self.attempt["last_ui_state"] = state
        counts = self.attempt["ui_state_counts"]
        counts[state] = counts.get(state, 0) + 1
        if not window.unmatched_layout or elapsed < MIN_PLAYBACK:
            return
        # 只保留最近两种未识别结构。同一布局在翻页前后独立计数，读树时只更新内存。
        layouts = self.attempt.setdefault("unmatched_layouts", [])
        steps = len(self.controls)
        for index, item in enumerate(layouts):
            if item["after_controls"] == steps and item["nodes"] == window.unmatched_layout:
                item["reads"] += 1
                item["last_at"] = round(elapsed, 2)
                layouts.append(layouts.pop(index))
                return
        layouts.append(dict(after_controls=steps, reads=1, first_at=round(elapsed, 2),
                            last_at=round(elapsed, 2), nodes=window.unmatched_layout))
        del layouts[:-2]

    def report_wait(self, elapsed):
        # 只在本轮无需输入时更新日志，不在复查和点击之间写盘。长视频与缺少可用控件要能区分。
        if elapsed < self.next_wait_log:
            return
        self.next_wait_log = elapsed + 35.
        state = self.attempt["last_ui_state"]
        reason = _WAIT_REASONS.get(state, "尚未找到可确认的跳过或关闭控件")
        debug_available = getattr(self.task.device, "ad_webview_debug_available", None)
        if (state == "waiting" and self.attempt.get("last_system_layer") == "web"
                and "webview_debug_available" not in self.attempt and debug_available
                and self.switch_from is None and self.focus() == (GAME, APPLOVIN)):
            try:
                present = debug_available()
            except InterruptedError:
                raise
            except (DeviceReadError, OSError):
                present = None
            if self.focus() == (GAME, APPLOVIN):
                self.attempt["webview_debug_available"] = present
        self.task.persist()
        self.task.log(f"广告第 {self.attempt['index']} 次，播放器已在前台 {int(elapsed)} 秒，"
                      f"已操作 {len(self.controls)} 次，{reason}")

    def player(self, current):
        task = self.task
        now = task.clock()
        self.last_player_at = now
        if self.attempt["status"] != "playing":
            self.attempt["status"] = "playing"
            task.persist()
            task.log(f"广告第 {self.attempt['index']} 次，已确认日服广告播放器 {current[1].split('.')[-1]}")
        if self.switch_from is not None and not self.same_ad_after_switch:
            # 系统拒绝切回或没有切换时仍可能出现正常关闭键。只继续处理同一条广告，不重发切换命令。
            if (task_pair(task.device.ad_activity_stack(), task.ad_owner, current[1]) != self.switch_from
                    or self.focus() != current):
                self.pause(.65)
                return
            self.same_ad_after_switch = True
        if self.in_store:
            self.returned_from_store()
            task.log("已回到广告播放器，等待跳过或关闭控件")
        # 商店和未知窗口的时间不计入播放时长，整条广告的截止时间始终不变。
        if self.active_at is not None:
            self.play_seconds += now-self.active_at
        self.active_at = now
        elapsed = self.play_seconds
        if (self.resumed_at is not None and now-self.resumed_at < STORE_SETTLE
                or elapsed < self.next_read or len(self.controls) >= MAX_CONTROLS):
            self.pause(.75)
            return
        if self.focus() != current:
            self.reset_detection()
            return
        # 计时阶段只做间隔探测。持续播放的动画可能让 UI Automator 等不到空闲，不能连发重试。
        if elapsed < MIN_PLAYBACK:
            self.next_read = min(MIN_PLAYBACK, elapsed+9.)
        # Unity 网页的持续动画会让系统 dump 一直等不到空闲。仅在连续超时后改用短等待的完整树，
        # 每轮仍只读一次，坏树、计时和失焦都回到常规读取。不同来源的按钮不能累计确认。
        active = None
        if (current[1] == "sdk:" + UNITY_WEB_DISPLAY and elapsed >= MIN_PLAYBACK
                and not self.timer_active and (self.active_tree or self.pending_trees >= 2)):
            active = active_window_command()
        compact_reader = getattr(task.device, "ad_compact_hierarchy", None)
        compact = bool(not active and compact_reader and not self.timer_active and not self.needs_full_tree
                       and elapsed >= MIN_PLAYBACK and (self.compact or self.pending_trees >= 2))
        self.attempt["ui_reads"] += 1
        if active:
            self.attempt["active_reads"] = self.attempt.get("active_reads", 0) + 1
            xml = task.device.checked_shell(active)
            if xml.strip() == "MAAPJSK_UI_PENDING":
                xml = None
            method = "active_window"
        elif compact:
            self.attempt["compact_reads"] = self.attempt.get("compact_reads", 0) + 1
            xml = compact_reader()
            method = "compressed"
        else:
            xml = task.device.ad_hierarchy()
            method = "uiautomator"
        if self.focus() != current:
            self.reset_detection()
            return
        self.last_player_at = task.clock()
        window = read_window(xml, current[1], compressed=compact,
                             native_video_seen=self.native_video_seen)
        self.active_tree = bool(active and window.size and not window.timer)
        # 动画可能只留出连续三次成功的读取窗口。已经知道需要父层的播放器不能让压缩树占掉首个样本。
        if (window.status in {"video", "native_video", "requires_full_tree", "unverified_native"}
                or window.tiktok_layout or window.control and window.control.source.startswith(
                    ("applovin_", "unity_", "inmobi_"))):
            self.needs_full_tree = True
        # 压缩树去掉了部分父容器，只能用明确 ID 或完整文字。出现有效候选后需从同一来源再确认。
        self.compact = compact and window.control is not None
        self.pending_trees = self.pending_trees + 1 if xml is None and method == "uiautomator" else 0
        if window.timer or (window.size and not compact):
            self.timer_active = window.timer
        self.record_window("pending" if xml is None else window.status, window, elapsed)
        if xml is None:
            self.attempt["ui_pending"] += 1
            if self.attempt["ui_pending"] == 1:
                task.log("广告界面树暂未就绪，继续等待播放器控件")
        alternate = self.alternate_control(current, window, xml, elapsed) if not compact or xml is None else None
        if alternate is not None:
            if self.focus() != current:
                self.reset_detection()
                return
            window = AdWindow("control", (1280, 720), alternate)
            method = "activity_view" if alternate.source == "applovin_native_close" else "web_overlay"
            self.attempt["last_ui_state"] = "control"
            self.pending_trees = 0
        elif compact and window.tiktok_layout:
            window = AdWindow(window.status, window.size, window.control, timer=window.timer)
        if window.size is None:
            # 两侧焦点一致仍算前台播放。缺失界面树不能证明计时消失，也不能累积之前的控件证据。
            self.reset_detection(keep_playback=True)
            self.try_activity_return(current, xml is None)
            self.report_wait(elapsed)
            self.pause(1.5)
            return
        if window.size != self.size:
            self.reset_detection(keep_playback=True)
            self.size = window.size
            orientation = "portrait" if self.size[1] > self.size[0] else "landscape"
            history = self.attempt["orientations"]
            if not history or history[-1] != orientation:
                self.stalled_at = None
                history.append(orientation)
        if window.status == "native_video":
            self.native_video_seen = True
            self.attempt.setdefault("native_video_seen_at", round(elapsed, 2))
        elif window.size != (1280, 720) or window.status == "video":
            self.native_video_seen = False
        control = self.detect(window, elapsed)
        if control is None or control.agrees(self.blocked):
            self.previous = None
            self.matches = 0
            self.missing = self.missing+1 if window.status in ("waiting", "video", "native_video") else 0
            if self.missing >= 3:
                self.blocked = None
            self.try_activity_return(current, window.status in ("waiting", "control"))
            self.report_wait(elapsed)
            self.pause(1.25)
            return
        self.missing = 0
        self.stalled_at = None
        self.return_candidate = None
        self.matches = self.matches+1 if method == self.previous_method and control.agrees(self.previous) else 1
        self.previous_method = method
        self.previous = control
        if self.matches < 3:
            self.pause(.35)
            return
        action = {"close": "关闭", "skip": "跳过", "advance": "点击 AppLovin 结束页控件",
                  "store": "打开商店，返回后重新确认跳过或关闭键",
                  "reveal": "轻点 TikTok 空白边缘唤出控件"}[control.kind]
        # 三次读树后直接核对前台并输入，不让界面日志和磁盘操作延长控件的有效期。
        if self.focus() != current:
            self.reset_detection()
            return
        self.blocked = control
        self.matches = 0
        self.previous = None
        record = dict(action=control.kind, point=[control.x, control.y], seconds=round(elapsed, 2),
                      source=control.source, bounds=list(control.bounds), method=method)
        if control.kind == "reveal":
            record.update(trigger="countdown_cleared", timer_cleared_at=round(self.clear_since, 2))
        self.controls.append(record)
        self.compact = False
        task.device.tap(control.x, control.y)
        record["acknowledged"] = True
        task.persist()
        channel = {"compressed": "压缩控件树", "activity_view": "安卓原生窗口", "active_window": "动态页面控件树",
                   "web_overlay": "网页悬浮层", "uiautomator": "界面树"}[method]
        task.log(f"广告第 {self.attempt['index']} 次，{channel}连续三次确认并已请求{action}")
        self.pause(1.2)

    def watch(self):
        if not self.attempt.get("start_requested"):
            raise RuntimeError("未确认本任务广告启动，停止操作")
        self.task.last_frame = None
        self.task.log(f"广告第 {self.attempt['index']} 次，等待 Android 跳过或关闭控件")
        while True:
            try:
                result = self.step()
                if result is not None:
                    return result
            except DeviceReadError:
                # 旋转时可短暂读不到窗口。重新检查整个前台，不重放上一次的输入。
                self.reset_detection()
                self.task.last_frame = None
                self.remaining()
                if self.attempt["read_retries"] >= 2:
                    raise
                self.attempt["read_retries"] += 1
                self.task.log("广告窗口或界面树暂时不可用，重新确认前台")
                self.pause(.35)

    def step(self):
        current = self.focus()
        self.record_focus(current)
        package, activity = current
        if package == STORE:
            self.store(current)
        elif not package:
            self.pause(.6)
        elif package != GAME:
            raise RuntimeError("前台已离开游戏且并非 Google Play，停止广告操作")
        elif is_player(activity):
            self.player(current)
        elif activity in GAME_ACTIVITIES and self.attempt["status"] == "playing":
            # 回到游戏主窗口后才交还给游戏页面识别。前后台变化时不接受本次结果。
            if self.focus() != current:
                return
            if self.switch_from is not None:
                evidence = self.task.report["activity_return"]
                if not evidence["original_game_confirmed"]:
                    owner = self.task.ad_owner
                    if task_pair(self.task.device.ad_activity_stack(), owner, restored=self.switch_from) != owner:
                        self.pause(.6)
                        return
                    if self.focus() != current:
                        return
                    evidence["original_game_confirmed"] = True
                    self.task.log("已核实原游戏页面恢复，正在确认实际奖励列表")
            state = self.task.observe_game_return(lambda: self.focus() == current)
            if self.switch_from is not None and state in {"home", "street", "street_cm"}:
                self.pause(.6)
                if self.focus() != current:
                    return
                fresh = self.task.observe_game_return(lambda: self.focus() == current)
                if fresh == state:
                    self.remaining()
                    self.attempt["game_return_state"] = fresh
                    return {"state": "switch_home"}
                state = fresh
            if state == "rewards":
                # 游戏会先恢复旧列表，再弹出本条奖励。只在退出播放器时给它留出时间，不延长整条期限。
                self.pause(REWARD_SETTLE)
                if self.focus() != current:
                    return
                state = self.task.observe_game_return(lambda: self.focus() == current)
            if state is not None:
                self.attempt["game_return_state"] = state
            if state in ("reward_notice", "watch_incomplete"):
                state = self.task.clear_reward_notice(self.attempt, self.deadline, state)
                self.attempt["game_return_state"] = state
                if state in {"home", "street", "street_cm"}:
                    # 只有收起已确认的提示并复核主页后，才离开播放器循环去找手机。普通意外退回仍拒绝。
                    self.remaining()
                    return {"state": "reward_home"}
            if state == "new_data" and self.task.game_login is not None:
                self.remaining()
                return {"state": state}
            if state == "rewards":
                if self.in_store:
                    self.returned_from_store()
                self.remaining()
                return self.task.record_return(self.attempt, {"state": state})
            if state in {"home", "map", "street", "street_cm", "world_map", "title", "watch_confirm"}:
                raise RuntimeError("已离开广告且未确认奖励页，停止操作")
            self.pause(.7)
        else:
            self.pause(.7)
