import json
import hashlib
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from agent import ad_rewards as agent
from project_sekai.ad_rewards import (AdRewardPages, AdRewards, REWARD_NOTICE_POINT, REWARD_POINT,
                                      WATCH_POINT, loading_spinner)
from project_sekai.ad_controls import AdControl, read_window
from project_sekai.ad_playback import MIN_PLAYBACK, WATCH_LIMIT
from project_sekai.device import DeviceReadError
from project_sekai.login_popup import date_update_notice
from project_sekai.maa_device import MaaDevice
from project_sekai.ocr import Reading
from project_sekai.navigator import Navigator
from project_sekai.song_identity import read_image
from project_sekai import diagnostics

ROOT = Path(__file__).resolve().parents[1]


class SimulatedAdDevice:
    def __init__(self, clock, *, returns=True, popups=True, max_popup_starts=None, card_counts=(4, 3, 1),
                 world_map=False, ignored_world_requests=0):
        self.clock, self.state, self.events = clock, 'home', []
        self.returns, self.popups = returns, popups
        self.max_popup_starts = max_popup_starts
        self.card_counts, self.card_count = tuple(card_counts), card_counts[0]
        self.starts, self.returned, self.screenshots = 0, 0, 0
        self.screens_before_taps, self.fixed_click_observations = [], []
        self.last_reward_seen = None
        self.store = False
        self.live_activity = "TTRewardVideoActivity"
        self.window = None
        self.preflight = Mock()
        self.shell = Mock(side_effect=self._shell)
        self.world_map, self.ignored_world_requests = world_map, ignored_world_requests
        self.world_requests = 0

    def _shell(self, command):
        self.events.append(('shell', command, self.clock.now))
        if command.startswith('monkey '):
            self.state = 'home'
        return ''

    def screenshot(self):
        if self.store:
            raise AssertionError("不能采集商店页面")
        self.screenshots += 1
        frame = np.full((720, 1280, 3), 255, np.uint8)
        frame[0, 0] = self.card_count
        if self.state == "unknown" and self.starts:
            raise AssertionError("广告播放时不得截屏")
        return frame

    def ad_hierarchy(self):
        if self.state != "unknown" or self.store or not self.starts:
            raise AssertionError("只有本次请求的广告播放器可以取界面树")
        return _window(_node("Close")) if self.returns else _window()

    def checked_shell(self, command):
        if command != "dumpsys window":
            raise AssertionError("广告只能读取当前窗口")
        activity = self.live_activity if self.state == "unknown" else "UnityPlayerActivity"
        window = self.window or ("com.android.vending/.AssetBrowserActivity" if self.store
                                 else "com.sega.pjsekai/." + activity)
        return "mCurrentFocus=Window{ab u0 " + window + "}"

    def observe(self, frame):
        if self.state == 'rewards':
            self.last_reward_seen = self.clock.now
        return {'state': self.state,
                **({'target': [223, 435]} if self.state == 'map' else {}),
                **({'target': [1174, 627]} if self.state == 'world_map' else {}),
                **({'target': [1152, 190]} if self.state == 'street_cm' else {})}

    def tap(self, x, y):
        self.events.append(('tap', (x, y), self.clock.now))
        self.screens_before_taps.append(((x, y), self.screenshots))
        if (x, y) == (42, 42):
            self.state = 'world_map' if self.world_map else 'map'
        elif (x, y) == (1174, 627):
            if self.state != 'world_map':
                raise AssertionError('世界地图输入前必须是新帧明确世界地图')
            self.world_requests += 1
            if self.world_requests > self.ignored_world_requests:
                self.state = 'map'
        elif (x, y) == (223, 435):
            self.state = 'street'
        elif (x, y) == (1152, 190):
            self.state = 'rewards'
        elif (x, y) == REWARD_POINT:
            self.fixed_click_observations.append((self.card_count, self.clock.now, self.last_reward_seen))
            if self.popups and (self.max_popup_starts is None or self.starts < self.max_popup_starts):
                self.state = 'watch_confirm'
        elif (x, y) == WATCH_POINT:
            if self.state != 'watch_confirm':
                raise AssertionError('未知页不得点击观看开始')
            self.starts += 1
            self.state = 'unknown'
        elif (x, y) == (1234, 40) and self.state == "unknown" and not self.store:
            self.state = "rewards"
            self.returned += 1
            self.card_count = self.card_counts[min(self.returned, len(self.card_counts) - 1)]
        else:
            raise AssertionError('未经授权的广告页面点击')

    def swipe(self, *args):
        self.events.append(('swipe', args, self.clock.now))
        self.state = 'street_cm'

    def checked_back(self):
        if not self.store:
            raise AssertionError("BACK 只能用于已确认的商店")
        self.events.append(('back', (), self.clock.now))
        self.store = False


def _node(text="", rid="", bounds="[1210,16][1258,64]", *, clickable="true", enabled="true",
          cls="android.widget.TextView", package="com.sega.pjsekai", desc="", extra="", child=""):
    return (f'<node package="{package}" class="{cls}" text="{text}" content-desc="{desc}" '
            f'resource-id="{rid}" bounds="{bounds}" clickable="{clickable}" enabled="{enabled}" '
            f'{extra}>{child}</node>')


def _window(*children, portrait=False):
    box = "[0,0][720,1280]" if portrait else "[0,0][1280,720]"
    return '<hierarchy>' + _node(bounds=box, clickable="false", child="".join(children)) + '</hierarchy>'


def _tiktok_window(*extra):
    return _window(
        _node("TikTok", bounds="[820,244][1090,321]", clickable="false"),
        _node("今すぐダウンロード", bounds="[732,405][1089,482]"),
        _node(bounds="[150,0][535,720]", cls="android.view.SurfaceView"),
        *extra,
    )


def _applovin_native(*, video=False, box="[1177,30][1217,70]", extra="", focusable="true"):
    full = "[0,0][1280,720]"

    def layer(name, child="", **options):
        return _node(bounds=full, clickable="false", cls="android." + name, child=child, **options)

    ad = _node(rid="adFrame", bounds=full)
    content = layer("widget.RelativeLayout", layer("webkit.WebView", layer("webkit.WebView", ad)))
    if video:
        control = layer("view.View") + layer("widget.VideoView")
    else:
        icon = _node(cls="android.view.View", bounds=box, clickable="false")
        control = _node(cls="android.widget.FrameLayout", bounds=box, extra=f'focusable="{focusable}"',
                        child=icon)
    return _window(layer("widget.FrameLayout", layer("widget.FrameLayout", content + control) + extra,
                         rid="android:id/content"))


def _applovin_card(*, icon_text="", icon_id="", inset="[24,18][60,54]", button="[15,9][66,60]",
                   enabled="true", extra="", privacy="[0,696][24,720]", cta="[429,603][852,684]",
                   final=False, ready=True, feedback=True, split=False, placeholder=False, playable=False,
                   carousel=False):
    full = "[0,0][1280,720]"

    def view(bounds, child, clickable="false", **kw):
        return _node(bounds=bounds, cls="android.view.View", child=child, clickable=clickable, **kw)

    def image(bounds, text="", rid=""):
        return _node(text, rid, bounds, clickable="false", cls="android.widget.Image")

    # 网页有全屏入口、隐私、左上角和底部安装四个不同的可点区域。
    background = view(full, image(full, "Ad", "image"), "true")
    badge = view(privacy, view(privacy, image(privacy), "true"))
    if split and not final:
        button, inset = "[1203,0][1266,60]", "[1212,6][1257,51]"
        icon = "[1227,21][1242,36]"
        if carousel:
            button, inset, icon = "[1203,0][1266,57]", "[1212,3][1257,51]", "[1227,18][1242,34]"
    elif final:
        button = inset = "[1212,18][1257,63]"
        cta = "[510,513][771,588]"
        icon = "[1227,33][1242,48]"
    else:
        icon = "[33,27][48,42]"
    mark = image(icon, icon_text, icon_id)
    corner = view(button, view(button, view(inset, mark), "true", enabled=enabled))
    card = view(full, background + badge + corner)
    install = view(cta, _node("Install", bounds=cta, cls="android.widget.Button"), "true")
    content = view(full, card + view("[0,0][0,0]", install) + extra, rid="root")
    if placeholder:
        empty = _node(bounds="[0,0][0,0]", clickable="false")
        content = view(full, view(full, view(full, card) + empty + extra), rid="root")
    if playable:
        video = view(full, "", rid="endVideo")
        link = view(full, video, "true", rid="card")
        background = view(full, view(full, view(full, link), text="Preview"), rid="playable")
        panel = view(full, background + corner + badge)
        empty = _node(bounds="[0,0][0,0]", clickable="false")
        content = view(full, view(full, view(full, panel) + empty + extra), rid="root")
    if split:
        header = view("[0,0][1280,58]", _node("Title", bounds="[60,16][180,40]", clickable="false")
                      + _node("Info", bounds="[1054,18][1200,39]", clickable="false"))
        preview = view("[0,57][591,525]", view("[0,57][591,525]", _node(bounds="[0,72][591,525]")))
        if carousel:
            items = "".join(_node(bounds=box) for box in (
                "[0,69][591,519]", "[588,69][1179,519]", "[1177,69][1280,519]", *["[0,0][0,0]"] * 5))
            preview = view("[0,54][591,543]", view("[0,54][591,519]", items))
        details = (_node("App", bounds="[612,81][1257,123]", clickable="false")
                   + _node("Description", bounds="[636,144][1162,168]", clickable="false"))
        footer = view("[588,597][1280,720]", _node("Install", bounds="[612,615][1260,684]"))
        page = view(full, view(full, view(full, header + preview + details) + footer))
        content = view(full, view(full, page + (corner if ready else "") + badge) + extra, rid="root")
        background = page
    if final:
        app = view("[564,132][717,288]", image("[564,132][717,282]", "App"), "true")
        app += _node("Name", bounds="[540,336][741,385]", clickable="false")
        app += _node("Info", bounds="[30,408][1251,465]", clickable="false")
        panel = view(full, view(full, view("[0,102][1280,618]", app + install), "true"), rid="endcard")
        if ready:
            panel += corner
            if feedback:
                panel += view("[393,549][888,612]", view("[393,549][636,612]", "", "true") +
                              view("[645,549][888,612]", "", "true"))
        content = view(full, view(full, background) + view(full, panel + badge) + extra, rid="root")
    return _window(_node(bounds=full, cls="android.webkit.WebView", clickable="false", child=content))


class AdRewardsTests(unittest.TestCase):
    def assert_agent_completion(self, report, completed):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        with patch.object(agent, 'create_workflow') as create, \
                patch('project_sekai.diagnostics.load_policy'), patch.object(agent, 'visible_log') as visible:
            create.return_value.run.return_value = report
            self.assertIs(agent.ProjectSekaiAdRewards().run(context, SimpleNamespace()), completed)
            if completed:
                visible.assert_not_called()
            else:
                self.assertIn(report.get("error") or "本次广告点击循环未完整结束", visible.call_args.args[1])

    def confirmation_pages(self, question):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.threshold = .9
        pages.navigator = None
        pages.ocr = Mock()
        pages.ocr.read.side_effect = AssertionError('观看确认不得使用 OCR')
        boxes = {'ad_watch_question': (459, 242, 821, 270),
                 'ad_watch_bonus_question': (408, 245, 872, 295),
                 'ad_watch_start': (714, 528, 808, 557),
                 'ad_rewards': (139, 312, 358, 344)}
        rng = np.random.default_rng(42)
        pages.anchors = {name: (rng.integers(0, 256, (y2 - y1, x2 - x1, 3), dtype=np.uint8), box)
                         for name, box in boxes.items() for x1, y1, x2, y2 in [box]}
        frame = np.full((720, 1280, 3), 255, np.uint8)
        for name in (question, 'ad_watch_start'):
            template, (x1, y1, x2, y2) = pages.anchors[name]
            frame[y1:y2, x1:x2] = template
        return pages, frame

    def workflow(self, root, **options):
        clock = SimpleNamespace(now=0.)
        device = SimulatedAdDevice(clock, **options)
        workflow = AdRewards(device, device, root, log_message=Mock(), clock=lambda: clock.now,
                             sleeper=lambda seconds: setattr(clock, 'now', clock.now + seconds))
        workflow.game_login = Mock()
        workflow.game_login.run.return_value = {'completed': True, 'phase': 'already_running'}
        return workflow, device, clock

    def test_missed_city_map_tap_rechecks_destination_without_clicking_an_ad(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            workflow.directory = Path(directory)
            workflow.report = {"started_ads": 0, "navigation": []}
            tap, missed = device.tap, []
            def send(x, y):
                if (x, y) == (223, 435) and not missed:
                    missed.append(True)
                    raise RuntimeError("点击回执丢失")
                tap(x, y)
            device.tap = send
            self.assertIn(workflow.navigate()[0]["state"], {"reward_entry", "rewards"})
            self.assertTrue(missed)
            self.assertEqual(device.starts, 0)

    def test_story_notices_before_map_never_repeat_ad_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            workflow.directory = Path(directory)
            workflow.report = {"started_ads": 0, "navigation": []}
            tap = device.tap
            device.tap = Mock(side_effect=lambda x, y: tap(x, y) if device.tap.call_count > 3 else None)
            self.assertEqual(workflow.open_home_map()["state"], "map")
            self.assertEqual([c.args for c in device.tap.call_args_list], [(42, 42)] * 4)
            self.assertEqual(workflow.report["started_ads"], 0)
            workflow.game_login.navigator.restart_stalled_entry.assert_not_called()

    def test_map_does_not_restart_or_repeat_during_ad_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            workflow.directory = Path(directory)
            workflow.report = {"started_ads": 1, "navigation": []}
            device.tap = Mock()
            with self.assertRaises(TimeoutError):
                workflow.open_home_map()
            device.tap.assert_called_once_with(42, 42)
            workflow.game_login.navigator.restart_stalled_entry.assert_not_called()

    def test_reordered_four_three_one_cards_always_use_fixed_top_left_and_stop_on_no_popup(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=3)
            report = workflow.run()
        self.assertEqual([card for card, _, _ in device.fixed_click_observations[:3]], [4, 3, 1])
        self.assertEqual(report['started_ads'], 3)
        self.assertEqual(report['normal_returns'], 3)
        self.assertIsNone(report['completed_ads'])
        self.assertIsNone(report['daily_exhausted'])
        self.assertEqual(report['finish_reason'], 'fixed_position_no_confirmation')
        self.assertIs(report['completed'], False)
        self.assertIn('观看确认', report['error'])
        self.assertTrue(all(event[1] in {REWARD_POINT, WATCH_POINT, (42, 42), (223, 435), (1152, 190), (1234, 40)}
                            for event in device.events if event[0] == 'tap'))
        for _, clicked_at, observed_at in device.fixed_click_observations[1:3]:
            self.assertEqual(clicked_at, observed_at)

    def test_initial_reward_page_one_frame_immediately_clicks_fixed_point(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=1)
            device.state = 'rewards'
            report = workflow.run()
        self.assertEqual(device.screens_before_taps[0], (REWARD_POINT, 1))
        self.assertEqual(report['started_ads'], 1)
        self.assertFalse(any(event[:2] == ('tap', (42, 42)) for event in device.events))

    def test_game_new_data_requires_both_exact_lines_separate_from_date_update_and_one_ok(self):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.anchors = {}
        pages.ocr = Mock()
        pages.navigator = SimpleNamespace(templates={"life_hud": None, "playing": None}, threshold=.83,
                                          match=Mock(return_value=(0., (0, 0))))
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[248:472, 251:1029] = (235, 235, 240)
        frame[398:450, 534:746] = 255
        update, title = "新しいデータがあります。", "タイトルへ戻ります。"
        for first, second, button, confidence in (
            (update, title, "OK", .99), (update, "タイトルに戻ります。", "OK", .99),
            ("日付が更新されました。", title, "OK", .99), (update, title, "OK", .51),
            ("ダウンロードしますか？", title, "OK", .99), (update, title, "購入", .99),
        ):
            pages.ocr.read.side_effect = [Reading(first, confidence), Reading(second, .99), Reading(button, .99)]
            expected = "new_data" if (first, second, button, confidence) == (update, title, "OK", .99) else "unknown"
            self.assertEqual(pages.observe(frame)["state"], expected)
        pages.ocr.read.side_effect = [Reading(update, .99), Reading(title, .99)]
        self.assertIsNone(date_update_notice(frame, pages.navigator, pages.ocr))
        pages.ocr.read.reset_mock()
        pages.navigator.match.return_value = (1., (0, 0))
        self.assertNotEqual(pages.observe(frame)["state"], "new_data")
        pages.ocr.read.assert_not_called()

    def test_incomplete_cm_requires_the_entire_message_and_single_ok_without_game_conflicts(self):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.anchors = {}
        pages.ocr = Mock()
        pages.navigator = SimpleNamespace(templates={"life_hud": None, "playing": None}, threshold=.83)
        first, last, ok = (294, 306, 986, 337), (600, 335, 680, 365), (608, 406, 672, 443)
        line = "CM視聴を完了できなかったため、報酬を受け取ることができませんで"
        for case in ("valid", "partial", "question", "low", "other", "purchase", "two_buttons",
                     "life_hud", "playing", "title", "wrong_size"):
            with self.subTest(case=case), patch("project_sekai.ad_rewards.title_screen_visible",
                                                return_value=case == "title"):
                pages.navigator.match = lambda _, name, *args: (float(name == case), (0, 0))
                frame = np.zeros((720, 1280, 3), np.uint8)
                top = 200 if case == "wrong_size" else 248
                frame[top:720-top, 251:1029] = (235, 235, 240)
                if case == "two_buttons":
                    frame[398:450, 414:626] = frame[398:450, 654:866] = 255
                else:
                    frame[398:450, 534:746] = 255
                labels = {first: line, last: "した。", ok: "OK"}
                if case == "partial":
                    labels[first] = line[4:]
                if case == "question":
                    labels[last] = "すか？"
                if case == "other":
                    labels[first] = "CM視聴を開始します。"
                if case == "purchase":
                    labels[ok] = "購入"
                pages.ocr.read.side_effect = lambda _, box: Reading(
                    labels.get(box, ""), .7 if case == "low" and box == first else .99)
                self.assertEqual(pages.observe(frame)["state"], "watch_incomplete" if case == "valid" else "unknown")

    def test_reward_notice_requires_cm_game_banner_and_receipt_without_hud(self):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.anchors = {}
        pages.ocr = Mock()
        pages.navigator = SimpleNamespace(templates={"life_hud": None, "playing": None},
                                          threshold=.83, match=Mock(return_value=(0., (0, 0))))
        frame = np.full((720, 1280, 3), 255, np.uint8)
        frame[271:450] = (118, 96, 82)
        frame[409:428, 530:749] = 255
        for case in ("valid", "wrong_cm", "missing_receipt", "low_confidence", "hud", "no_back"):
            with self.subTest(case=case), patch("project_sekai.ad_rewards.menu_back_visible",
                                                return_value=case != "no_back"):
                pages.navigator.match.return_value = (float(case == "hud"), (0, 0))
                labels = {(186, 308, 295, 344): "CM視聴" if case != "wrong_cm" else "CM",
                          (512, 402, 766, 437): "報酬を獲得しました。" if case != "missing_receipt" else "報酬を選択"}
                pages.ocr.read.side_effect = lambda _, box: Reading(
                    labels.get(box, ""), .6 if case == "low_confidence" else .99)
                self.assertEqual(pages.observe(frame)["state"], "reward_notice" if case == "valid" else "unknown")

    def test_reward_notice_accepts_only_completed_bonus_in_the_short_cm_banner(self):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.ocr = Mock()
        pages.navigator = SimpleNamespace(templates={"life_hud": None, "playing": None},
                                          threshold=.83, match=Mock(return_value=(0., (0, 0))))
        tests = (("ライブボーナスを5回復しました。", True), ("ライプボーナスを５回復しました。", True),
                 ("ライプポーナスを5回復しました。", True), ("ライブボーナスを5回復しますか？", False),
                 ("ライブボーナスを10回復しました。", False), ("アイテムで5回復しました。", False))
        for label, ok in tests:
            for scene in ("correct", "low", "no_template", "no_cm", "wide", "hud"):
                with self.subTest(label=label, scene=scene), patch(
                        "project_sekai.ad_rewards.menu_back_visible", return_value=True):
                    pages.navigator.match.return_value = (float(scene == "hud"), (0, 0))
                    pages.matches = lambda _, name: name == "ad_rewards" and scene != "no_template"
                    frame = np.full((720, 1280, 3), 216, np.uint8)
                    frame[145:157, 141:170] = 255
                    frame[307:413] = (125, 90, 90)
                    if scene == "wide":
                        frame[271:450] = (125, 90, 90)
                    labels = {(186, 308, 295, 344): "CM視聴" if scene != "no_cm" else "",
                              (452, 337, 828, 384): label}
                    pages.ocr.read.side_effect = lambda _, box: Reading(
                        labels.get(box, ""), .85 if scene == "low" else .99)
                    expected = "reward_notice" if ok and scene == "correct" else "unknown"
                    self.assertEqual(pages.observe(frame)["state"], expected)

    def test_timeout_after_player_closes_identifies_unconfirmed_game_window(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            observe = device.observe
            device.observe = lambda frame: {"state": "unknown"} if device.returned else observe(frame)
            with self.assertRaisesRegex(TimeoutError, "广告已退出"):
                workflow.run()
            self.assertEqual(workflow.report["ads"][0]["game_return_state"], "unknown")
            self.assertEqual(workflow.report["normal_returns"], 0)
            self.assertEqual(device.starts, 1)

    def test_reward_notice_at_entry_and_after_playback_needs_actual_list_before_next_ad(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=2)
            device.state = "reward_notice"
            tap = device.tap
            notices = []

            def send(x, y):
                if (x, y) == REWARD_NOTICE_POINT:
                    self.assertEqual(device.state, "reward_notice")
                    notices.append(device.starts)
                    device.state = "rewards"
                    return
                if (x, y) == REWARD_POINT:
                    self.assertEqual(device.state, "rewards")
                tap(x, y)
                if (x, y) == (1234, 40):
                    device.state = "reward_notice"

            device.tap = send
            report = workflow.run()
        self.assertEqual(notices, [0, 1, 2])
        self.assertEqual(report["reward_notice_requests"], 1)
        self.assertEqual([a["reward_notice_requests"] for a in report["ads"][:2]], [1, 1])
        self.assertEqual((report["started_ads"], report["normal_returns"]), (2, 2))
        self.assertIsNone(report["rewards_claimed"])
        self.assertFalse(any(e[0] == "back" for e in device.events))

    def street_return_workflow(self, directory, *, phone=False):
        workflow, device, clock = self.workflow(Path(directory), max_popup_starts=2)
        device.state = "rewards"
        tap = device.tap

        def send(x, y):
            if (x, y) == REWARD_NOTICE_POINT:
                self.assertEqual(device.state, "reward_notice")
                device.events.append(("tap", (x, y), clock.now))
                device.state = "home"
                return
            if (x, y) == REWARD_POINT:
                self.assertEqual(device.state, "rewards")
            tap(x, y)
            if (x, y) == (1234, 40) and device.returned == 1:
                device.state = "reward_notice"

        device.tap = send
        if not phone:
            device.swipe = lambda *args: device.events.append(("swipe", args, clock.now))
        return workflow, device, clock
    def test_ad_reward_street_without_phone_skips_only_on_confirmed_home_and_does_not_infer_quota(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.street_return_workflow(directory)
            report = workflow.run()
        self.assertEqual([e[1] for e in device.events if e[0] == "tap"],
                         [REWARD_POINT, WATCH_POINT, (1234, 40), REWARD_NOTICE_POINT])
        self.assertEqual(sum(e[0] == "swipe" for e in device.events), 3)
        self.assertEqual((report["started_ads"], report["normal_returns"], report["recovered_returns"]), (1, 0, 0))
        self.assertEqual(report["ads"][0]["status"], "home_after_notice")
        self.assertEqual(report["ads"][0]["game_return_state"], "home")
        self.assertEqual(report["finish_reason"], "cm_unavailable")
        self.assertFalse(report["completed"])
        self.assertTrue(report["home_confirmed"] and report["skipped"])
        self.assertIsNone(report["rewards_claimed"])
        self.assertIsNone(report["daily_exhausted"])
        self.assert_agent_completion(report, True)
        for missing in ({"home_confirmed": False}, {"skipped": False}, {"finish_reason": "timeout"},
                        {"cancelled": True}, {"error": "中止"}):
            self.assert_agent_completion(dict(report, **missing), False)

    def test_missed_phone_on_return_rechecks_street_without_starting_an_extra_ad(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.street_return_workflow(directory, phone=True)
            tap, missed = device.tap, []
            def send(x, y):
                if (x, y) == (1152, 190) and not missed:
                    missed.append(True)
                    return
                tap(x, y)
            device.tap = send
            report = workflow.run()
            self.assertEqual((report["started_ads"], report["normal_returns"]), (2, 2))
            self.assertTrue(missed)

    def test_ad_reward_street_reopens_phone_and_requires_a_real_list_before_more_requests(self):
        for ready in (True, False):
            with self.subTest(ready=ready), tempfile.TemporaryDirectory() as directory:
                workflow, device, _ = self.street_return_workflow(directory, phone=True)
                tap = device.tap

                def send(x, y):
                    tap(x, y)
                    if (x, y) == (1152, 190) and not ready:
                        device.state = "home"

                device.tap = send
                if ready:
                    report = workflow.run()
                    self.assertEqual((report["started_ads"], report["normal_returns"]), (2, 2))
                else:
                    with self.assertRaises(TimeoutError):
                        workflow.run()
                    self.assertEqual(workflow.report["normal_returns"], 0)
                    self.assertEqual(device.starts, 1)
                taps = [e[1] for e in device.events if e[0] == "tap"]
                self.assertEqual(taps.count((1152, 190)), 1)
                self.assertEqual(taps.count(REWARD_NOTICE_POINT), 1)

    def test_ad_reward_street_must_not_skip_on_stop_foreground_change_transitions_or_deadline(self):
        for case in ("stop", "store", "unknown", "deadline", "dialog", "unprompted"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.street_return_workflow(directory)
                tap, swipe = device.tap, device.swipe
                if case == "unprompted":
                    def leave_player(x, y):
                        tap(x, y)
                        if (x, y) == (1234, 40):
                            device.state = "home"
                    device.tap = leave_player

                def change(*args):
                    swipe(*args)
                    if sum(e[0] == "swipe" for e in device.events) == 3:
                        if case == "stop":
                            workflow.stop_requested = lambda: True
                        elif case == "store":
                            device.store = True
                        elif case == "unknown":
                            device.observe = lambda frame: {"state": "unknown"}
                        elif case == "deadline":
                            clock.now += WATCH_LIMIT

                device.swipe = change
                with patch("project_sekai.ad_rewards.dialog_bounds", return_value=(180, 540) if case == "dialog" else None):
                    with self.assertRaises((RuntimeError, InterruptedError, TimeoutError)):
                        workflow.run()
                self.assertEqual((device.starts, workflow.report["normal_returns"]), (1, 0))
                self.assertFalse(workflow.report.get("skipped"))
                self.assertEqual(sum(e[0] == "swipe" for e in device.events),
                                 0 if case in ("dialog", "unprompted") else 3)

    def test_ad_reward_street_missing_phone_at_entry_is_not_a_watched_ad(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory))
            device.swipe = lambda *args: device.events.append(("swipe", args, clock.now))
            report = workflow.run()
        self.assertTrue(report["home_confirmed"] and report["skipped"])
        self.assertEqual((report["started_ads"], report["ads"]), (0, []))
        self.assertEqual([e[1] for e in device.events if e[0] == "tap"], [(42, 42), (223, 435)])
        self.assert_agent_completion(report, True)

    def test_ad_reward_street_rechecks_moving_phone_and_never_reuses_an_old_position(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.street_return_workflow(directory, phone=True)
            observe = device.observe
            targets = iter([[360, 165], [1148, 192], [1152, 190]])

            def moving(frame):
                if device.state == "street_cm":
                    return {"state": "street_cm", "target": next(targets)}
                return observe(frame)

            device.observe = moving
            report = workflow.run()
        self.assertEqual(report["normal_returns"], 2)
        self.assertEqual([e["point"] for e in report["navigation"] if e["request"] == "打开 CM 奖励页"],
                         [[1152, 190]])

    def test_delayed_reward_notice_is_cleared_before_marking_return(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
            capture, tap = device.screenshot, device.tap
            first_list = []
            dismissed = []

            def receive():
                if device.returned and not dismissed:
                    if not first_list:
                        first_list.append(clock.now)
                    elif clock.now - first_list[0] >= 1.:
                        device.state = "reward_notice"
                return capture()

            def send(x, y):
                if (x, y) == REWARD_NOTICE_POINT:
                    self.assertEqual(device.state, "reward_notice")
                    self.assertEqual(workflow.report["normal_returns"], 0)
                    dismissed.append(clock.now)
                    device.state = "rewards"
                    return
                if (x, y) == REWARD_POINT and device.returned:
                    self.assertTrue(dismissed)
                tap(x, y)

            device.screenshot, device.tap = receive, send
            report = workflow.run()
            self.assertEqual(report["normal_returns"], 1)
            self.assertEqual(len(dismissed), 1)
            self.assertGreaterEqual(dismissed[0] - first_list[0], 1.)

    def test_reward_notice_rechecks_focus_fresh_content_deadline_stop_and_attempt_budget(self):
        for case in ("store", "stop", "changed", "expired", "gone", "stuck", "interrupted"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory), popups=False)
                device.state = "reward_notice"

                capture, tap = device.screenshot, device.tap
                notices = []

                def receive():
                    frame = capture()
                    if case == "store":
                        device.store = True
                    if case == "changed":
                        frame[288:438, 320:960] = (device.screenshots % 2) * 255
                    if case == "expired" and device.screenshots == 2:
                        clock.now += 10.
                    if case == "gone" and device.screenshots == 2:
                        device.state = "rewards"
                    return frame

                def send(x, y):
                    if (x, y) == REWARD_NOTICE_POINT:
                        notices.append(clock.now)
                        if case == "interrupted":
                            raise InterruptedError()
                        return
                    tap(x, y)

                device.screenshot, device.tap = receive, send
                workflow.stop_requested = lambda: case == "stop" and device.screenshots >= 2
                if case == "gone":
                    workflow.run()
                else:
                    with self.assertRaises((InterruptedError, TimeoutError, RuntimeError)):
                        workflow.run()
                self.assertEqual(len(notices), {"stuck": 2, "interrupted": 1}.get(case, 0))
                self.assertEqual(workflow.report["normal_returns"], 0)
                self.assertEqual(workflow.report["started_ads"], 0)

    def test_incomplete_cm_at_start_and_after_delay_only_continues_from_actual_list(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory))
            device.state = "watch_incomplete"
            capture, tap = device.screenshot, device.tap
            dismissed, old_list = [], []

            def receive():
                if device.returned == 1 and len(dismissed) == 1:
                    if old_list:
                        device.state = "watch_incomplete"
                    else:
                        old_list.append(clock.now)
                return capture()

            def send(x, y):
                if (x, y) == (640, 424):
                    self.assertEqual(device.state, "watch_incomplete")
                    self.assertEqual(workflow.report["normal_returns"], 0)
                    dismissed.append((device.starts, clock.now))
                    device.state = "rewards"
                    raise RuntimeError("确认已生效但回执丢失")
                if (x, y) == REWARD_POINT:
                    self.assertEqual(device.state, "rewards")
                tap(x, y)

            device.screenshot, device.tap = receive, send
            report = workflow.run()
            self.assertEqual([count for count, _ in dismissed], [0, 1])
            self.assertGreaterEqual(dismissed[1][1] - old_list[0], 1.5)
            self.assertEqual((device.starts, report["started_ads"], report["normal_returns"]), (7, 7, 7))
            self.assertEqual(report["incomplete_notice_requests"], 1)
            self.assertEqual([item.get("reward_denied") for item in report["ads"]], [True] + [None] * 6)
            self.assertNotIn("reward_denied", report)
            self.assertIsNone(report["rewards_claimed"])
            self.assertTrue(report["completed"])

    def test_incomplete_cm_never_repeats_ok_or_proceeds_from_an_unconfirmed_page(self):
        for case in ("changed", "store", "stop", "expired", "stuck", "unknown", "gone", "interrupted"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory), popups=False)
                device.state = "watch_incomplete"
                capture, tap = device.screenshot, device.tap
                clicks = []

                def receive():
                    frame = capture()
                    if device.screenshots == 2:
                        if case == "store":
                            device.store = True
                        if case == "changed":
                            device.state = "watch_confirm"
                        if case == "gone":
                            device.state = "rewards"
                        if case == "expired":
                            clock.now += 9.
                    return frame

                def send(x, y):
                    if (x, y) == (640, 424):
                        clicks.append(clock.now)
                        if case == "unknown":
                            device.state = "unrecognized"
                        if case == "interrupted":
                            raise InterruptedError()
                        return
                    tap(x, y)

                device.screenshot, device.tap = receive, send
                workflow.stop_requested = lambda: case == "stop" and device.screenshots >= 2
                if case == "gone":
                    workflow.run()
                else:
                    with self.assertRaises((InterruptedError, TimeoutError, RuntimeError)):
                        workflow.run()
                    self.assertFalse(device.events)
                self.assertEqual(len(clicks), int(case in ("stuck", "unknown", "interrupted")))
                self.assertEqual(device.starts, 0)
                self.assertEqual(workflow.report["normal_returns"], 0)
                self.assertLess(clock.now, 10.)

    def game_update_workflow(self, directory, *, starting=False):
        workflow, device, clock = self.workflow(Path(directory), max_popup_starts=2)
        device.state = "new_data" if starting else "rewards"
        device.navigator = Mock()
        original = device.tap

        def tap(x, y):
            if (x, y) == (640, 424):
                self.assertEqual(device.state, "new_data")
                device.events.append(("tap", (x, y), clock.now))
                device.state = "title"
                return
            original(x, y)
            if not starting and (x, y) == (1234, 40) and device.returned == 1:
                device.state = "new_data"

        def login(**kwargs):
            if not kwargs:
                return {"completed": True, "phase": "already_running"}
            self.assertTrue(kwargs["wait_for_home"])
            self.assertTrue(kwargs["after_data_update"])
            self.assertEqual(device.state, "title")
            device.state = "home"
            return {"completed": True, "phase": "home_confirmed"}

        device.tap = tap
        workflow.game_login.run.side_effect = login
        return workflow, device, clock
    def test_new_data_login_returns_to_cm_without_replaying_the_original_request(self):
        for starting in (True, False):
            with self.subTest(starting=starting), tempfile.TemporaryDirectory() as directory:
                workflow, device, _ = self.game_update_workflow(directory, starting=starting)
                with patch("project_sekai.ad_rewards.title_screen_visible",
                           side_effect=lambda *_: device.state == "title") as title:
                    report = workflow.run()
                self.assertEqual(title.call_count, 2)
                self.assertEqual(report["game_update"]["ok_requests"], 1)
                self.assertIs(report["game_update"]["home_confirmed"], True)
                self.assertEqual(report["started_ads"], 2)
                self.assertEqual(report["normal_returns"], 2 if starting else 1)
                self.assertEqual(report["recovered_returns"], 0 if starting else 1)
                self.assertEqual([e[1] for e in device.events if e[0] == "tap"].count(WATCH_POINT), 2)
                self.assertEqual([e[1] for e in device.events if e[0] == "tap"].count((640, 424)), 1)
                self.assertIsNone(report["rewards_claimed"])
                self.assertFalse(any(e[0] in ("back", "shell") for e in device.events))

    def test_new_data_no_confirmation_after_change_stop_or_expiry_and_no_repeat_when_title_missing(self):
        for case in ("changed", "stop", "expired", "store", "no_title", "already_confirmed"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.game_update_workflow(directory)
                if case == "already_confirmed":
                    workflow.game_login.run.side_effect = None
                    workflow.game_login.run.return_value = {"completed": True, "new_data_requests": 1}

                def on_message(message):
                    if "新数据" not in message:
                        return
                    if case == "changed":
                        device.state = "watch_confirm"
                    elif case == "stop":
                        workflow.stop_requested = lambda: True
                    elif case == "expired":
                        clock.now += WATCH_LIMIT
                    elif case == "store":
                        device.store = True

                workflow.log.side_effect = on_message
                with patch("project_sekai.ad_rewards.title_screen_visible", return_value=False), \
                        self.assertRaises((InterruptedError, TimeoutError, RuntimeError)):
                    workflow.run()
                taps = [e[1] for e in device.events if e[0] == "tap"]
                self.assertEqual(taps.count((640, 424)), int(case == "no_title"))
                self.assertEqual(taps.count(WATCH_POINT), 1)
                self.assertEqual(workflow.report["recovered_returns"], 0)
                self.assertEqual(workflow.report["normal_returns"], 0)
                self.assertEqual(workflow.game_login.run.call_count, 1)

    def test_no_popup_has_three_fixed_clicks_with_short_wait_and_no_false_exhaustion(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), popups=False)
            device.state = 'rewards'
            report = workflow.run()
        self.assertEqual(len(device.events), 3)
        for event, expected_at in zip(device.events, (0., 2., 4.)):
            self.assertEqual(event[:2], ('tap', REWARD_POINT))
            self.assertAlmostEqual(event[2], expected_at, places=5)
        self.assertLessEqual(clock.now, 6.1)
        self.assertEqual(report['started_ads'], 0)
        self.assertEqual(report['finish_reason'], 'fixed_position_no_confirmation')
        self.assertIs(report['completed'], False)
        self.assert_agent_completion(report, False)
        self.assertIsNone(report['rewards_claimed'])
        self.assertIsNone(report['daily_exhausted'])
        workflow.log.assert_called_with('固定位置未弹出观看确认，结束本次点击循环')

    def test_seven_start_request_limit_does_not_claim_seven_rewards(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            report = workflow.run()
        self.assertEqual(report['started_ads'], 7)
        self.assertEqual(report['normal_returns'], 7)
        self.assertEqual(report['finish_reason'], 'start_request_limit')
        self.assertIs(report['completed'], True)
        self.assertIsNone(report['completed_ads'])
        self.assertEqual(len([e for e in device.events if e[:2] == ('tap', WATCH_POINT)]), 7)
        self.assert_agent_completion(report, True)

    def test_close_only_after_playback_and_no_game_back_or_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=1)
            report = workflow.run()
        started = next(e[2] for e in device.events if e[:2] == ("tap", WATCH_POINT))
        controls = [e for e in device.events if e[:2] == ("tap", (1234, 40))]
        self.assertEqual(len(controls), 1)
        self.assertGreaterEqual(controls[0][2] - started, MIN_PLAYBACK)
        self.assertEqual(report["ads"][0]["controls"][0]["action"], "close")
        self.assertEqual(report["normal_returns"], 1)
        self.assertEqual(report["restart_requests"], 0)
        self.assertFalse(any(e[0] == "back" for e in device.events))
        device.shell.assert_not_called()

    def test_applovin_immersive_window_is_a_player_only_in_game(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=1)
            device.live_activity = "AppLovinFullscreenImmersiveActivity"
            report = workflow.run()
        self.assertEqual(report["normal_returns"], 1)
        self.assertEqual(report["ads"][0]["controls"][0]["action"], "close")
        self.assertFalse(any(e[0] == "back" for e in device.events))

    def test_applovin_native_requires_video_exit_and_a_separate_button_outside_the_webview(self):
        activity = "AppLovinFullscreenImmersiveActivity"
        xml = _applovin_native()
        self.assertEqual(read_window(_applovin_native(video=True), activity).status, "native_video")
        self.assertEqual(read_window(xml, activity).status, "unverified_native")
        self.assertEqual(read_window(xml, activity, compressed=True, native_video_seen=True).status, "requires_full_tree")
        self.assertIsNone(read_window(xml, "AdActivity", native_video_seen=True).control)
        result = read_window(xml, activity, native_video_seen=True)
        self.assertEqual(result.control, AdControl("close", 1197, 50, "applovin_native_close", (1177, 30, 1217, 70)))
        for rejected in (
            _applovin_native(focusable="false"), _applovin_native(box="[15,12][55,52]"),
            _applovin_native(box="[1177,30][1277,130]"), _applovin_native(extra=_node("Install")),
            _applovin_native(extra=_node("6s", clickable="false")), xml.replace("adFrame", "other"),
            xml.replace("android.webkit.WebView", "android.widget.FrameLayout"),
            xml.replace('focusable="true"', 'long-clickable="true" focusable="true"'),
            xml.replace('text=""', 'text="Download"'),
        ):
            self.assertIsNone(read_window(rejected, activity, native_video_seen=True).control)

    def test_applovin_native_waits_for_three_new_trees_after_playback_and_drops_old_video_on_switch(self):
        for case in ("same", "no_video", "portrait", "store", "different_player"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
                device.live_activity = "AppLovinFullscreenImmersiveActivity"
                reads, taps = [], []
                original = device.tap

                def hierarchy():
                    start = next(e[2] for e in device.events if e[:2] == ("tap", WATCH_POINT))
                    elapsed = clock.now-start
                    reads.append(elapsed)
                    if len(reads) == 1 and case != "no_video":
                        return _applovin_native(video=True)
                    if len(reads) == 2 and case == "portrait":
                        return _window(portrait=True)
                    if len(reads) == 2 and case == "store":
                        device.store = True
                    if case == "different_player":
                        if len(reads) == 2:
                            device.live_activity = "AdActivity"
                        elif len(reads) == 3:
                            device.live_activity = "AppLovinFullscreenImmersiveActivity"
                    return _applovin_native()

                def tap(x, y):
                    if device.state == "unknown":
                        taps.append((x, y))
                        device.state = "rewards"
                    else:
                        original(x, y)

                device.ad_hierarchy, device.tap = hierarchy, tap
                if case == "same":
                    self.assertEqual(workflow.run()["normal_returns"], 1)
                    self.assertEqual(taps, [(1197, 50)])
                    self.assertGreaterEqual(min(reads[-3:]), MIN_PLAYBACK)
                else:
                    with self.assertRaises(TimeoutError):
                        workflow.run()
                    self.assertEqual(taps, [])

    def test_applovin_unlabelled_icon_requires_the_whole_uncompressed_card(self):
        activity = "AppLovinFullscreenImmersiveActivity"
        xml = _applovin_card()
        self.assertEqual(read_window(xml, activity).control,
                         AdControl("advance", 40, 34, "applovin_web_end_card", (15, 9, 66, 60)))
        self.assertIsNone(read_window(xml, activity, compressed=True).control)
        self.assertIsNone(read_window(xml, "MBRewardVideoActivity").control)
        for failed in (
            _applovin_card(icon_text="Install"), _applovin_card(icon_id="privacy"),
            _applovin_card(inset="[24,18][40,34]"), _applovin_card(button="[1080,15][1131,66]"),
            _applovin_card(enabled="false"), _applovin_card(privacy="[0,690][30,702]"),
            _applovin_card(cta="[10,10][210,99]"), _applovin_card(extra=_node("15秒", clickable="false")),
            _applovin_card(extra=_node("Download", bounds="[8,8][63,65]")),
            xml.replace('resource-id="image"', 'resource-id="other"'),
            xml.replace('class="android.webkit.WebView"', 'class="android.widget.FrameLayout"'),
            xml.replace('resource-id="root"', 'resource-id="landing"'),
        ):
            with self.subTest(case=failed[:80]):
                self.assertIsNone(read_window(failed, activity).control)

    def test_applovin_first_card_with_an_empty_footer_has_a_separate_structural_gate(self):
        activity = "AppLovinFullscreenImmersiveActivity"
        xml = _applovin_card(placeholder=True)
        expected = read_window(_applovin_card(), activity).control
        self.assertEqual(read_window(xml, activity).control, expected)
        self.assertIsNone(read_window(xml, activity, compressed=True).control)
        self.assertIsNone(read_window(xml, "AdActivity").control)
        for other in (
                xml.replace("[0,0][0,0]", "[200,440][1199,650]"),
                xml.replace("android.widget.TextView", "android.widget.Button"),
                xml.replace('class="android.widget.TextView" text=""', 'class="android.widget.TextView" text="Open"'),
                xml.replace('resource-id="image"', 'resource-id="video"'),
                _applovin_card(placeholder=True, icon_text="Install"),
                _applovin_card(placeholder=True, extra=_node("Ad choices")),
                _applovin_card(placeholder=True, privacy="[0,500][42,562]"),
                _applovin_card(placeholder=True, extra=_node("12s", clickable="false")),
                _applovin_card(placeholder=True, extra=_node(rid="ad_video", clickable="false"))):
            self.assertIsNone(read_window(other, activity).control)

    def test_applovin_playable_only_uses_the_independent_corner_after_end_video(self):
        activity = "AppLovinFullscreenImmersiveActivity"
        xml = _applovin_card(playable=True)
        self.assertEqual(read_window(xml, activity).control,
                         AdControl("advance", 40, 34, "applovin_web_playable", (15, 9, 66, 60)))
        self.assertIsNone(read_window(xml, activity, compressed=True).control)
        self.assertIsNone(read_window(xml, "AdActivity").control)
        for other in (
                xml.replace('resource-id="playable"', 'resource-id="landing"'),
                xml.replace('resource-id="endVideo"', 'resource-id="ad_video"'),
                xml.replace('resource-id="card"', 'resource-id="install"'),
                xml.replace('resource-id="card" bounds="[0,0][1280,720]"', 'resource-id="card" bounds="[0,0][65,65]"'),
                xml.replace("[0,0][0,0]", "[0,160][1090,570]"),
                _applovin_card(playable=True, enabled="false"),
                _applovin_card(playable=True, icon_text="Download"),
                _applovin_card(playable=True, extra=_node("Privacy")),
                _applovin_card(playable=True, extra=_node("3秒", clickable="false")),
                _applovin_card(playable=True, privacy="[0,0][70,70]")):
            self.assertIsNone(read_window(other, activity).control)

    def test_applovin_same_position_can_advance_two_distinct_layers_but_not_repeat_either(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=1)
            device.live_activity = "AppLovinFullscreenImmersiveActivity"
            first, playable = _applovin_card(), _applovin_card(playable=True)
            split = _applovin_card(split=True, carousel=True)
            final = _applovin_card(split=True, carousel=True, final=True)
            after_first = iter([first] * 4 + [playable] * 2 + [None] + [playable] * 3)
            after_playable = iter([playable] * 4 + [first] * 4 + [split] * 3 + [split] * 4 + [final] * 3)
            taps, reads = [], []
            original = device.tap

            def hierarchy():
                if not taps:
                    return first
                reads.append(len(taps))
                return next(after_first if len(taps) == 1 else after_playable)

            def send(x, y):
                if device.state == "unknown":
                    taps.append((x, y, len(reads)))
                    if len(taps) < 4:
                        return
                original(x, y)

            device.ad_hierarchy, device.tap = hierarchy, send
            report = workflow.run()
        self.assertEqual(taps, [(40, 34, 0), (40, 34, 10), (1234, 28, 21), (1234, 40, 28)])
        self.assertEqual([record["source"] for record in report["ads"][0]["controls"]],
                         ["applovin_web_end_card", "applovin_web_playable", "applovin_web_split", "applovin_web_close"])
        self.assertEqual((report["started_ads"], report["normal_returns"]), (1, 1))

    def test_applovin_requires_three_fresh_trees_then_rechecks_next_layer(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
            device.live_activity = "AppLovinFullscreenImmersiveActivity"
            original_tap = device.tap
            taps = []
            reads = []

            def tree():
                started = next(e[2] for e in device.events if e[:2] == ("tap", WATCH_POINT))
                if clock.now-started < MIN_PLAYBACK:
                    return _window()
                reads.append(clock.now)
                if taps:
                    return _applovin_card(final=True, ready=len(reads) > taps[0][2]+1)
                if len(reads) == 3:
                    return _applovin_card(icon_text="Install")
                return _applovin_card()

            def tap(x, y):
                if device.state == "unknown":
                    taps.append((x, y, len(reads)))
                    if len(taps) == 1:
                        return
                original_tap(x, y)

            device.ad_hierarchy, device.tap = tree, tap
            report = workflow.run()
        self.assertEqual([p[:2] for p in taps], [(40, 34), (1234, 40)])
        self.assertEqual(taps[0][2], 6)
        self.assertEqual(taps[1][2]-taps[0][2], 4)
        self.assertEqual(report["normal_returns"], 1)
        self.assertEqual([c["source"] for c in report["ads"][0]["controls"]],
                         ["applovin_web_end_card", "applovin_web_close"])

    def test_applovin_endcard_container_alone_does_not_authorize_close(self):
        activity = "AppLovinFullscreenImmersiveActivity"
        xml = _applovin_card(final=True)
        for feedback in (True, False):
            result = read_window(_applovin_card(final=True, feedback=feedback), activity)
            self.assertEqual(result.control,
                             AdControl("close", 1234, 40, "applovin_web_close", (1212, 18, 1257, 63)))
        self.assertIsNone(read_window(xml, activity, compressed=True).control)
        for rejected in (
            _applovin_card(final=True, ready=False), _applovin_card(final=True, enabled="false"),
            _applovin_card(final=True, icon_text="Download"), _applovin_card(final=True, icon_id="privacy"),
            _applovin_card(final=True, extra=_node("Install")), _applovin_card(final=True, extra=_node("5s")),
            xml.replace("endcard", "button"), xml.replace("[1212,18][1257,63]", "[0,0][1280,720]"),
            xml.replace("[1227,33][1242,48]", "[1212,18][1227,33]"),
        ):
            self.assertIsNone(read_window(rejected, activity).control)

    def test_applovin_uses_current_hit_area_and_resets_only_for_a_new_ad(self):
        activity = "AppLovinFullscreenImmersiveActivity"
        shifted = (_applovin_card(final=True)
                   .replace("[1212,18][1257,63]", "[1203,12][1248,57]")
                   .replace("[1227,33][1242,48]", "[1218,27][1233,42]"))
        control = read_window(shifted, activity).control
        self.assertEqual(control, AdControl("close", 1225, 34, "applovin_web_close", (1203, 12, 1248, 57)))
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=2)
            device.live_activity = activity
            device.ad_hierarchy = lambda: _applovin_card(final=True)
            report = workflow.run()
        self.assertEqual(report["normal_returns"], 2)
        for attempt in report["ads"][:2]:
            self.assertEqual([c["source"] for c in attempt["controls"]], ["applovin_web_close"])
            self.assertGreaterEqual(attempt["controls"][0]["seconds"], MIN_PLAYBACK)

    def test_applovin_split_advance_is_outside_content_and_only_after_it_appears(self):
        activity = "AppLovinFullscreenImmersiveActivity"
        xml = _applovin_card(split=True)
        result = read_window(xml, activity)
        self.assertEqual(result.control,
                         AdControl("advance", 1234, 30, "applovin_web_split", (1203, 0, 1266, 60)))
        self.assertIsNone(read_window(xml, activity, compressed=True).control)
        self.assertIsNone(read_window(xml, "TTRewardVideoActivity").control)
        for rejected in (
            _applovin_card(split=True, ready=False), _applovin_card(split=True, enabled="false"),
            _applovin_card(split=True, icon_text="Download"), _applovin_card(split=True, icon_id="privacy"),
            _applovin_card(split=True, extra=_node("Open")), _applovin_card(split=True, extra=_node("5s")),
            _applovin_card(split=True, extra=_node(rid="ad_video", clickable="false")),
            _applovin_card(split=True, privacy="[0,0][24,24]"),
            xml.replace("[0,72][591,525]", "[0,0][1280,720]"),
            xml.replace("[612,615][1260,684]", "[1203,0][1266,60]"),
            xml.replace("[1212,6][1257,51]", "[1203,0][1266,60]"),
            xml.replace("[1227,21][1242,36]", "[1227,0][1242,15]"),
        ):
            self.assertIsNone(read_window(rejected, activity).control)

    def test_applovin_carousel_requires_a_full_preview_strip_and_an_independent_clipped_button(self):
        activity = "AppLovinFullscreenImmersiveActivity"
        xml = _applovin_card(split=True, carousel=True)
        self.assertEqual(read_window(xml, activity).control,
                         AdControl("advance", 1234, 28, "applovin_web_split", (1203, 0, 1266, 57)))
        self.assertIsNone(read_window(xml, activity, compressed=True).control)
        self.assertIsNone(read_window(xml, "AdActivity").control)
        for rejected in (
            _applovin_card(split=True, carousel=True, ready=False),
            _applovin_card(split=True, carousel=True, extra=_node("Open")),
            _applovin_card(split=True, carousel=True, icon_text="Download"),
            _applovin_card(split=True, carousel=True, extra=_node("6s", clickable="false")),
            xml.replace("[588,69][1179,519]", "[603,69][1194,519]"),
            xml.replace("[1177,69][1280,519]", "[1177,0][1280,519]"),
            xml.replace("[1177,69][1280,519]", "[1177,69][1279,519]"),
            xml.replace("[0,0][0,0]", "[1190,10][1260,58]"),
            xml.replace(_node(bounds="[0,0][0,0]"), _node("Install", bounds="[0,0][0,0]")),
            xml.replace("[1203,0][1266,57]", "[1203,0][1266,56]"),
            xml.replace("[1212,3][1257,51]", "[1212,2][1257,51]"),
            xml.replace("[1227,18][1242,34]", "[1227,18][1242,35]"),
        ):
            self.assertIsNone(read_window(rejected, activity).control)

    def test_applovin_rechecks_final_overlay_even_when_split_links_remain_under_it(self):
        activity = "AppLovinFullscreenImmersiveActivity"
        final = _applovin_card(split=True, final=True)
        for rejected in (
            _applovin_card(split=True, final=True, ready=False),
            _applovin_card(split=True, final=True, extra=_node("Download")),
            final.replace("[0,72][591,525]", "[0,0][1280,720]"),
            final.replace("[612,615][1260,684]", "[1203,0][1266,60]"),
        ):
            self.assertIsNone(read_window(rejected, activity).control)
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=1)
            device.live_activity = activity
            original = device.tap
            taps = []
            layers = iter([_applovin_card()] * 4 + [_applovin_card(split=True, ready=False)]
                          + [_applovin_card(split=True)] * 5 + [_applovin_card(split=True, final=True, ready=False)]
                          + [final] * 3)

            def tap(x, y):
                if device.state == "unknown":
                    taps.append((x, y))
                    if (x, y) != (1234, 40):
                        return
                original(x, y)

            def hierarchy():
                if workflow.clock()-next(e[2] for e in device.events if e[:2] == ("tap", WATCH_POINT)) < MIN_PLAYBACK:
                    return _window()
                return next(layers)

            device.tap, device.ad_hierarchy = tap, hierarchy
            report = workflow.run()
        self.assertEqual(taps, [(40, 34), (1234, 30), (1234, 40)])
        self.assertEqual(report["normal_returns"], 1)
        self.assertEqual([c["source"] for c in report["ads"][0]["controls"]],
                         ["applovin_web_end_card", "applovin_web_split", "applovin_web_close"])

    def test_applovin_does_not_retry_anonymous_button_after_store_return(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            device.live_activity = "AppLovinFullscreenImmersiveActivity"
            original_tap = device.tap
            taps = []

            def tap(x, y):
                if device.state == "unknown":
                    taps.append((x, y))
                    device.store = True
                    return
                original_tap(x, y)

            device.ad_hierarchy, device.tap = _applovin_card, tap
            with self.assertRaises(TimeoutError):
                workflow.run()
        self.assertEqual(taps, [(40, 34)])
        self.assertEqual(workflow.report["ads"][0]["store_returns"], 1)

    def test_wait_status_distinguishes_long_video_from_unverified_native_without_tapping(self):
        player = "AppLovinFullscreenImmersiveActivity"
        video = _window(_node(rid="ad_video", bounds="[0,0][1280,720]", clickable="false"))
        for xml, status, reason in ((video, "video", "仍在视频页"),
                                    (_applovin_native(), "unverified_native", "未能确认此前")):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory))
                device.live_activity = player
                device.ad_hierarchy = lambda: xml
                with self.assertRaises(TimeoutError):
                    workflow.run()
                attempt = workflow.report["ads"][0]
                self.assertEqual(attempt["last_ui_state"], status)
                self.assertEqual(attempt["controls"], [])
                self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))
                updates = [call.args[0] for call in workflow.log.call_args_list if reason in call.args[0]]
                self.assertGreater(len(updates), 0)
                self.assertLessEqual(len(updates), 4)
                self.assertAlmostEqual(clock.now-device.events[-1][2], WATCH_LIMIT, places=4)

    def test_applovin_unmatched_structure_hides_page_content_and_excludes_external_windows(self):
        player = "AppLovinFullscreenImmersiveActivity"
        secret = "private-test-token"
        unknown = _node(text=secret, rid="https://example.org/" + secret, desc=secret,
                        cls="com.example." + secret, clickable="false")
        xml = _window(_node(rid="root", cls="android.view.View", clickable="false", child=unknown * 100))
        layout = read_window(xml, player).unmatched_layout
        self.assertEqual(len(layout), 80)
        self.assertEqual(layout[1][:3], (0, "View", "root"))
        self.assertEqual(layout[2], (1, "other", "other", (1210, 16, 1258, 64), "vet"))
        self.assertNotIn(secret, json.dumps(layout))
        self.assertFalse(read_window(xml, player, compressed=True).unmatched_layout)
        self.assertFalse(read_window(xml, "AdActivity").unmatched_layout)
        mixed = _window(unknown * 100, _node(package="com.android.vending"))
        self.assertFalse(read_window(mixed, player).unmatched_layout)

    def test_applovin_wait_report_counts_reads_and_bounds_unknown_layouts_after_advance(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            device.live_activity = "AppLovinFullscreenImmersiveActivity"
            actions = []
            original = device.tap
            pages = iter([None, _window(), _window(_node("hidden", bounds="[35,15][120,55]"))])
            last = _window(_node("hidden", bounds="[35,15][125,55]"))

            def send(x, y):
                if device.state == "unknown":
                    actions.append((x, y))
                    return
                original(x, y)

            device.tap = send
            device.ad_hierarchy = lambda: next(pages, last) if actions else _applovin_card(playable=True)
            with self.assertRaises(TimeoutError):
                workflow.run()
            saved = (workflow.directory / "report.json").read_text(encoding="utf-8-sig")
            self.assertNotIn("hidden", saved)
            attempt = json.loads(saved)["ads"][0]
            self.assertEqual(actions, [(40, 34)])
            self.assertEqual(attempt["ui_state_counts"]["pending"], 1)
            self.assertEqual(sum(attempt["ui_state_counts"].values()), attempt["ui_reads"])
            samples = attempt["unmatched_layouts"]
            self.assertEqual(len(samples), 2)
            self.assertEqual([item["after_controls"] for item in samples], [1, 1])
            self.assertEqual([item["nodes"][-1][3][2] for item in samples], [120, 125])
            self.assertEqual(samples[-1]["reads"], attempt["ui_state_counts"]["waiting"] - 2)
            self.assertGreater(samples[-1]["last_at"], samples[-1]["first_at"])
            self.assertTrue(any("已操作 1 次" in call.args[0] and "没有匹配" in call.args[0]
                                for call in workflow.log.call_args_list))

    def test_mintegral_webview_exposes_skip_alongside_game_canvas_and_privacy(self):
        xml = _window(
            _node(rid="GameCanvas", bounds="[0,0][1280,720]"),
            _node(rid="coppa_privacy_trigger", bounds="[0,0][58,58]"),
            _node(rid="m-playable-skip", bounds="[1212,21][1260,69]"),
        )
        control = read_window(xml, "MBRewardVideoActivity").control
        self.assertEqual(control, AdControl("skip", 1236, 45, "m-playable-skip", (1212, 21, 1260, 69)))
        self.assertIsNone(read_window(xml, "TTRewardVideoActivity").control)

    def test_two_skip_layers_then_close_are_one_playback(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=1)
            controls = [_node("Skip"), _node("スキップ", bounds="[15,12][115,68]"), _node("Close")]
            device.ad_hierarchy = lambda: _window(controls[0])
            original = device.tap
            actions = []

            def tap(x, y):
                if device.state == "unknown":
                    controls.pop(0)
                    actions.append((x, y))
                    if controls:
                        return
                original(x, y)

            device.tap = tap
            report = workflow.run()
        self.assertEqual(actions, [(1234, 40), (65, 40), (1234, 40)])
        self.assertEqual(report["started_ads"], 1)
        self.assertEqual([c["action"] for c in report["ads"][0]["controls"]], ["skip", "skip", "close"])
        # 计时阶段三次采样不纳入按钮一致性；到点后每一层都要重新读取三次。
        self.assertEqual(report["ads"][0]["ui_reads"], 3 + 3 * len(actions))

    def test_missing_button_times_out_with_zero_game_input(self):
        for activity in ("TTRewardVideoActivity", "UnityPlayerActivity", "ActivityNotRecognized"):
            with self.subTest(activity=activity), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory), returns=activity != "TTRewardVideoActivity")
                device.live_activity = activity
                with self.assertRaisesRegex(TimeoutError, "150"):
                    workflow.run()
                self.assertEqual(workflow.report["ads"][0]["status"], "timeout")
                self.assertFalse(workflow.report["completed"])
                self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))
                self.assertAlmostEqual(clock.now-device.events[-1][2], WATCH_LIMIT, places=4)
                device.shell.assert_not_called()

    def test_slow_observation_preserves_absolute_deadline_and_no_late_input(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory))
            def slow_hierarchy():
                clock.now += WATCH_LIMIT+3.
                return _window(_node("Close"))

            device.ad_hierarchy = slow_hierarchy
            with self.assertRaises(TimeoutError):
                workflow.run()
            self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))
            device.shell.assert_not_called()

    def test_known_store_visit_gets_one_back_then_waits_for_close(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
            original = device.checked_shell
            visited = False

            def focus(command):
                nonlocal visited
                if device.state == "unknown" and clock.now > 16. and not visited:
                    device.store = visited = True
                return original(command)

            device.checked_shell = focus
            report = workflow.run()
        self.assertTrue(visited)
        self.assertEqual(len([e for e in device.events if e[0] == "back"]), 1)
        self.assertEqual(report["ads"][0]["store_returns"], 1)
        self.assertEqual(report["normal_returns"], 1)
        self.assertIsNone(report["rewards_claimed"])

    def test_stuck_store_never_gets_a_second_back(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory))
            original = device.checked_shell

            def focus(command):
                if device.state == "unknown" and clock.now > 11.:
                    device.store = True
                return original(command)

            device.checked_shell = focus
            device.checked_back = Mock()
            with self.assertRaises(TimeoutError):
                workflow.run()
            device.checked_back.assert_called_once_with()
            self.assertEqual(workflow.report["ads"][0]["store_returns"], 0)
            self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))

    def test_time_spent_in_google_play_is_not_playback_time(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
            original_focus, original_back = device.checked_shell, device.checked_back
            visits = []

            def focus(command):
                if device.state == "unknown" and not visits and clock.now >= 10:
                    visits.append(clock.now)
                    device.store = True
                return original_focus(command)

            def back():
                clock.now += 42
                original_back()

            device.checked_shell, device.checked_back = focus, back
            report = workflow.run()
        self.assertEqual(report["normal_returns"], 1)
        started = next(e[2] for e in device.events if e[:2] == ("tap", WATCH_POINT))
        closed = next(e[2] for e in device.events if e[:2] == ("tap", (1234, 40)))
        self.assertGreaterEqual(closed-started, MIN_PLAYBACK+42)

    def test_store_splash_changes_before_back_and_returns_directly_to_rewards(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
            original_focus, original_back = device.checked_shell, device.checked_back
            windows = []

            def focus(command):
                if device.state == "unknown" and clock.now >= 12:
                    device.store = True
                    page = "SplashActivity" if len(windows) < 2 else "DetailsActivity"
                    windows.append(page)
                    return f"mCurrentFocus=Window{{ab u0 com.android.vending/.{page}}}"
                return original_focus(command)

            def back():
                self.assertEqual(windows[-3:], ["DetailsActivity"]*3)
                original_back()
                device.state = "rewards"

            device.checked_shell, device.checked_back = focus, back
            report = workflow.run()
        attempt = report["ads"][0]
        self.assertEqual((attempt["back_requests"], attempt["store_returns"]), (1, 1))
        self.assertEqual(report["normal_returns"], 1)
        self.assertFalse(attempt["controls"])

    def test_foreground_loss_and_direct_store_never_get_input(self):
        for name in ("com.android.vending/.Main", "com.android.browser/.Tab", "com.sega.pjsekai.other/.AdActivity"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                workflow, device, _ = self.workflow(Path(directory))
                current = device.checked_shell
                device.checked_shell = lambda cmd: f"mCurrentFocus=Window{{ab u0 {name}}}" if device.starts else current(cmd)
                with self.assertRaisesRegex(RuntimeError, "商店|Google Play"):
                    workflow.run()
                self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))
                device.shell.assert_not_called()

    def test_persistent_close_button_is_not_repeated(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            original = device.tap

            def tap(x, y):
                original(x, y)
                if (x, y) == (1234, 40):
                    device.state = "unknown"

            device.tap = tap
            with self.assertRaises(TimeoutError):
                workflow.run()
            self.assertEqual(sum(e[:2] == ("tap", (1234, 40)) for e in device.events), 1)

    def test_strict_controls_ignore_untrusted_nodes_and_incomplete_xml(self):
        for node in (
            _node("Close", clickable="false"), _node("Skip", enabled="false"),
            _node("Skip", extra='visible-to-user="false"'), _node("Close", package="com.android.vending"),
            _node("Skip", bounds="[0,0][0,0]"), _node("Skip", bounds="[0,0][1280,720]"),
            _node("Skip", bounds="[636,201][690,255]"), _node("Skip", bounds="[1210,15][1285,56]"),
            _node("Install", rid="ad_close"), _node("Skip", desc="Install"),
            _node("Skip", rid="feedback"), _node("Skip", rid="download_button"), _node("Skip in 3"),
            _node("Skip now to install"), _node("×"), _node(rid="coppa_privacy_trigger"),
            _node(clickable="false", enabled="false", child=_node("Close")),
            _node("Skip") + _node("Close", bounds="[0,12][65,64]"),
            _node("Close") + _node("残り5秒", bounds="[645,100][777,155]"),
        ):
            with self.subTest(node=node):
                self.assertIsNone(read_window(_window(node), "AdActivity").control)
        for xml in ("", None, "<xml>", "<!DOCTYPE x>" + _window(_node("Skip")), "x"*262145,
                    _window(_node("Close")).replace("1280,720", "1080,600"),
                    _window(_node("Close")).replace("com.sega.pjsekai", "other.app", 1)):
            self.assertEqual(read_window(xml, "AdActivity").status, "unavailable")

    def test_ui_labels_identifiers_and_portrait_bounds(self):
        for node, kind in ((_node("Ｓｋｉｐ Ａｄ"), "skip"), (_node(desc="広告を閉じる"), "close"),
                           (_node("跳过"), "skip"), (_node(rid="com.sega.pjsekai:id/ad_close"), "close")):
            self.assertEqual(read_window(_window(node), "AdActivity").control.kind, kind)
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=1)
            device.live_activity = "InMobiAdActivity"
            device.ad_hierarchy = lambda: _window(_node(desc="Close", bounds="[650,25][700,79]"), portrait=True)
            tap = device.tap

            def portrait_tap(x, y):
                if device.state == "unknown":
                    self.assertEqual((x, y), (675, 52))
                    device.state = "rewards"
                else:
                    tap(x, y)

            device.tap = portrait_tap
            report = workflow.run()
        self.assertEqual(report["ads"][0]["orientations"], ["portrait"])
        self.assertEqual(report["normal_returns"], 1)

    def test_small_native_button_may_own_one_contained_label_only(self):
        label = _node("Skip", bounds="[1216,22][1251,58]", clickable="false")
        window = read_window(_window(_node(child=label)), "AdActivity")
        self.assertEqual((window.control.kind, window.control.x, window.control.y), ("skip", 1234, 40))
        for child in (_node("Skip", bounds="[1216,22][1270,61]", clickable="false"),
                      _node("Install", clickable="false"), _node("Skip", rid="download", clickable="false"),
                      label + _node("Install", clickable="false")):
            with self.subTest(child=child):
                self.assertIsNone(read_window(_window(_node(rid="ad_skip", child=child)), "AdActivity").control)

    def test_disabled_countdown_and_layout_changes_block_reveal(self):
        for timer in ("残り15秒", "Skip in 5", "0:09", "5s"):
            xml = _window(_node("Close"), _node(timer, clickable="false", enabled="false"))
            self.assertEqual(read_window(xml, "AdActivity").status, "countdown")
        self.assertIsNone(read_window(_tiktok_window(_node("Install", enabled="false")), "AdActivity").reveal)
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory))
            device.ad_hierarchy = lambda: (_tiktok_window(_node("15秒")) if clock.now < 25 else
                                           _tiktok_window().replace("[820,244]", "[750,244]"))
            with self.assertRaises(TimeoutError):
                workflow.run()
            self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))

    def test_natural_return_requires_no_player_taps(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
            device.live_activity = "AppLovinFullscreenImmersiveActivity"
            focus = device.checked_shell
            device.ad_hierarchy = lambda: _window(
                _node(bounds="[0,0][1280,720]", cls="android.webkit.WebView"),
                _node(bounds="[18,680][46,702]", cls="android.widget.ImageView"),
                _node(bounds="[280,0][1000,720]", cls="android.widget.VideoView", clickable="false"))

            def window(command):
                if device.state == "unknown" and clock.now >= 31.:
                    device.state = "rewards"
                return focus(command)

            device.checked_shell = window
            report = workflow.run()
        self.assertEqual(report["normal_returns"], 1)
        self.assertEqual(report["ads"][0]["controls"], [])
        self.assertEqual(report["ads"][0]["back_requests"], 0)
        self.assertGreater(report["ads"][0]["ui_reads"], 0)

    def test_tiktok_countdown_to_play_store_then_delayed_skip_and_close(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
            actions = []
            original_tap, original_back = device.tap, device.checked_back
            after_back = []

            def tree():
                if not actions:
                    return _tiktok_window(_node("15秒")) if clock.now < 25 else _tiktok_window()
                if not after_back or clock.now-after_back[0] < 6:
                    return _window()
                return _window(_node("Skip" if len(actions) == 1 else "Close"))

            def tap(x, y):
                if device.state == "unknown":
                    self.assertEqual((x, y), (1234, 40))
                    actions.append(clock.now)
                    if len(actions) == 1:
                        device.store = True
                        return
                    if len(actions) == 2:
                        return
                original_tap(x, y)

            def back():
                original_back()
                after_back.append(clock.now)

            device.tap, device.checked_back, device.ad_hierarchy = tap, back, tree
            report = workflow.run()
        attempt = report["ads"][0]
        self.assertEqual([entry["action"] for entry in attempt["controls"]], ["reveal", "skip", "close"])
        self.assertEqual(attempt["controls"][0]["trigger"], "countdown_cleared")
        self.assertGreaterEqual(actions[0], MIN_PLAYBACK)
        self.assertGreaterEqual(actions[1]-after_back[0], 6)
        self.assertEqual((attempt["back_requests"], attempt["store_returns"], report["normal_returns"]), (1, 1, 1))

    def test_tiktok_short_timer_survives_slow_dumps_without_early_input(self):
        for duration in (2.1, 3.8):
            with self.subTest(duration=duration), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
                device.state = "rewards"
                tap, started, samples = device.tap, [], []

                def send(x, y):
                    if (x, y) == WATCH_POINT:
                        started.append(clock.now)
                    tap(x, y)

                def tree():
                    clock.now += duration
                    elapsed = clock.now - started[0]
                    if elapsed < 15:
                        samples.append(elapsed)
                        return _tiktok_window(_node(f"{15-int(elapsed)}秒", clickable="false"))
                    return _tiktok_window()

                device.tap, device.ad_hierarchy = send, tree
                attempt = workflow.run()["ads"][0]
                self.assertGreaterEqual(len(samples), 2)
                self.assertEqual([a["action"] for a in attempt["controls"]], ["reveal"])
                self.assertGreaterEqual(attempt["controls"][0]["seconds"], MIN_PLAYBACK)

    def test_tiktok_never_taps_on_weak_evidence(self):
        for case in ("no_timer", "still_counting", "occupied", "interrupted", "lost_on_recheck"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory))
                clear = []

                def tree():
                    if case != "no_timer" and (clock.now < 26 or case == "still_counting"):
                        return _tiktok_window(_node("15s"))
                    clear.append(clock.now)
                    if case == "interrupted" and len(clear) == 1:
                        return ""
                    if case == "occupied" or (case == "lost_on_recheck" and len(clear) >= 4):
                        return _tiktok_window(_node("Install"))
                    return _tiktok_window()

                device.ad_hierarchy = tree
                with self.assertRaises(TimeoutError):
                    workflow.run()
                self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))

    def test_three_new_reads_required_after_transient_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), max_popup_starts=1)
            close = _window(_node("Close"))
            device.ad_hierarchy = Mock(side_effect=[close, close, DeviceReadError("失焦"), close, close, close])
            report = workflow.run()
        attempt = report["ads"][0]
        self.assertEqual((attempt["read_retries"], attempt["ui_reads"]), (1, 6))
        self.assertEqual(device.starts, 1)
        self.assertEqual(len(attempt["controls"]), 1)

    def test_busy_animation_does_not_exhaust_device_retries_or_reuse_old_control(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), max_popup_starts=1)
            device.live_activity = "MBRewardVideoActivity"
            reads = []
            actions = []
            original = device.tap

            def tree():
                reads.append(clock.now)
                clock.now += 2.5
                if len(reads) <= 4 or len(reads) == 7:
                    return None
                page = _node(rid="m-playable-skip-page", bounds="[0,0][1280,720]")
                rid = "m-playable-close" if actions else "m-playable-skip"
                return _window(page, _node(rid=rid, bounds="[1212,21][1260,69]"))

            def tap(x, y):
                if device.state == "unknown":
                    self.assertEqual((x, y), (1236, 45))
                    actions.append(len(reads))
                    if len(actions) == 2:
                        device.state = "rewards"
                    return
                original(x, y)

            device.ad_hierarchy, device.tap = tree, tap
            report = workflow.run()
        attempt = report["ads"][0]
        self.assertEqual((device.starts, report["normal_returns"], attempt["read_retries"]), (1, 1, 0))
        self.assertEqual(attempt["ui_pending"], 5)
        self.assertEqual(actions, [10, 13])
        self.assertGreaterEqual(reads[1]-reads[0], 9.)
        self.assertEqual([e["source"] for e in attempt["controls"]], ["m-playable-skip", "m-playable-close"])

    def test_unreachable_controller_has_two_retries_and_no_more_watch_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            device.ad_hierarchy = Mock(side_effect=DeviceReadError("连接中断"))
            with self.assertRaises(DeviceReadError):
                workflow.run()
            self.assertEqual(device.ad_hierarchy.call_count, 3)
            self.assertEqual(workflow.report["ads"][0]["read_retries"], 2)
            self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))
            self.assertEqual(device.starts, 1)

    def test_unavailable_element_tree_never_falls_back_to_screenshots_or_back(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory))
            device.ad_hierarchy = Mock(return_value="<hierarchy>")
            with self.assertRaises(TimeoutError):
                workflow.run()
            self.assertEqual(workflow.report["ads"][0]["last_ui_state"], "unavailable")
            self.assertFalse((workflow.directory / "failure.png").exists())
            self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))
            self.assertFalse(workflow.report["ads"][0]["controls"])

    def test_lost_control_stop_and_activity_change_at_last_recheck_never_get_input(self):
        for case in ("lost", "activity", "stop", "deadline"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory))
                calls = []

                def tree():
                    calls.append(clock.now)
                    if len(calls) >= 3:
                        if case == "activity":
                            device.window = "com.sega.pjsekai/.Unknown"
                        if case == "stop":
                            workflow.stop_requested = lambda: True
                        if case == "deadline":
                            clock.now += WATCH_LIMIT
                        if case == "lost":
                            return _window(_node("Install"))
                    return _window(_node("Close"))

                device.ad_hierarchy = tree
                with self.assertRaises(InterruptedError if case == "stop" else TimeoutError):
                    workflow.run()
                self.assertEqual(device.events[-1][:2], ("tap", WATCH_POINT))
                self.assertEqual(device.starts, 1)

    def test_checked_back_requires_a_successful_job(self):
        controller = Mock()
        controller.post_click_key.return_value.succeeded = False
        with self.assertRaisesRegex(RuntimeError, "BACK"):
            MaaDevice(controller).checked_back()
        controller.post_click_key.assert_called_once_with(4)

    def test_stop_interrupts_no_popup_wait_and_player_loop(self):
        for stop_after, popups in [(1., False), (5., True), (14., True), (99., True)]:
            with self.subTest(stop_after=stop_after), tempfile.TemporaryDirectory() as directory:
                workflow, device, clock = self.workflow(Path(directory), returns=False, popups=popups)
                device.state = 'rewards'
                workflow.stop_requested = lambda: clock.now >= stop_after
                with self.assertRaises(InterruptedError):
                    workflow.run()
                self.assertLessEqual(clock.now, stop_after + .1)
                self.assertTrue(workflow.report['cancelled'])
                self.assertFalse(any(e[2] >= stop_after for e in device.events))


    def test_manual_unknown_ad_does_not_get_fixed_click_or_force_stop(self):
        for store in (False, True):
            with self.subTest(store=store), tempfile.TemporaryDirectory() as directory:
                workflow, device, _ = self.workflow(Path(directory))
                device.state, device.store = "unknown", store
                with self.assertRaisesRegex(RuntimeError, "不会接管"):
                    workflow.run()
                self.assertEqual(device.events, [])
                self.assertEqual(device.screenshots, 0)
                workflow.game_login.run.assert_not_called()
                device.preflight.assert_not_called()

    def test_first_fixed_click_changing_page_to_unknown_never_gets_followup_clicks(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), popups=False)
            device.state = 'rewards'
            tap = device.tap
            def changed_page(x, y):
                tap(x, y)
                device.state = 'unknown'
            device.tap = changed_page
            report = workflow.run()
        self.assertEqual(device.events, [('tap', REWARD_POINT, 0.)])
        self.assertEqual(report['started_ads'], 0)
        self.assertEqual(report['finish_reason'], 'fixed_position_no_confirmation')
        device.shell.assert_not_called()

    def test_rewards_and_confirmation_do_not_use_ocr(self):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.ocr = Mock()
        pages.ocr.read.side_effect = AssertionError('奖励与确认不得读取 OCR')
        frame = np.full((720, 1280, 3), 255, np.uint8)
        pages.matches = lambda image, name: name == 'ad_rewards'
        self.assertEqual(pages.observe(frame), {'state': 'rewards'})
        # 单件奖励没有遮挡按钮文字，模板仍能完整匹配，但遮罩下不得打开下一条。
        frame[312:344, 139:358] = (129, 99, 99)
        self.assertEqual(pages.observe(frame)["state"], "unknown")
        pages.matches = lambda image, name: name in {'ad_watch_question', 'ad_watch_start'}
        self.assertEqual(pages.observe(frame), {'state': 'watch_confirm'})
        pages.ocr.read.assert_not_called()

    def test_old_and_bonus_questions_both_require_start_button_without_ocr(self):
        for question in ('ad_watch_question', 'ad_watch_bonus_question'):
            for has_question, has_button in ((True, True), (True, False), (False, True), (False, False)):
                with self.subTest(question=question, has_question=has_question, has_button=has_button):
                    pages, frame = self.confirmation_pages(question)
                    for name, present in ((question, has_question), ('ad_watch_start', has_button)):
                        if not present:
                            _, (x1, y1, x2, y2) = pages.anchors[name]
                            frame[y1:y2, x1:x2] = 255
                    self.assertEqual(pages.observe(frame)['state'],
                                     'watch_confirm' if has_question and has_button else 'unknown')
                    pages.ocr.read.assert_not_called()
                    self.assertEqual(pages.threshold, .9)

    def test_old_template_config_without_optional_bonus_question_still_confirms(self):
        pages, frame = self.confirmation_pages('ad_watch_question')
        del pages.anchors['ad_watch_bonus_question']
        self.assertEqual(pages.observe(frame), {'state': 'watch_confirm'})
        frame[242:270, 459:821] = 255
        self.assertEqual(pages.observe(frame), {'state': 'unknown'})

    def test_bonus_question_start_ad_clicks_once_and_rechecks_changed_page(self):
        for changed_before_click in (False, True):
            with self.subTest(changed_before_click=changed_before_click), tempfile.TemporaryDirectory() as directory:
                workflow, device, _ = self.workflow(Path(directory), max_popup_starts=1)
                device.state = 'rewards'
                pages, confirm = self.confirmation_pages('ad_watch_bonus_question')
                original_observe = device.observe
                confirmation_observations = 0

                def observe(frame):
                    nonlocal confirmation_observations
                    if device.state == 'watch_confirm':
                        confirmation_observations += 1
                        if changed_before_click and confirmation_observations == 2:
                            device.state = 'unknown'
                        else:
                            return pages.observe(confirm)
                    return original_observe(frame)

                workflow.pages = SimpleNamespace(observe=observe)
                if changed_before_click:
                    with self.assertRaisesRegex(RuntimeError, '页面已改变'):
                        workflow.run()
                    self.assertEqual(device.starts, 0)
                    self.assertFalse(any(event[:2] == ('tap', WATCH_POINT) for event in device.events))
                else:
                    report = workflow.run()
                    self.assertEqual(device.starts, 1)
                    self.assertEqual(report['started_ads'], 1)
                    self.assertEqual(len([event for event in device.events if event[:2] == ('tap', WATCH_POINT)]), 1)
                pages.ocr.read.assert_not_called()

    def test_missing_question_or_button_never_clicks_start(self):
        for missing in ('ad_watch_bonus_question', 'ad_watch_start'):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                workflow, device, _ = self.workflow(Path(directory))
                device.state = 'rewards'
                pages, frame = self.confirmation_pages('ad_watch_bonus_question')
                _, (x1, y1, x2, y2) = pages.anchors[missing]
                frame[y1:y2, x1:x2] = 255
                original_observe = device.observe
                workflow.pages = SimpleNamespace(observe=lambda image: pages.observe(frame)
                    if device.state == 'watch_confirm' else original_observe(image))
                report = workflow.run()
                self.assertEqual(report['started_ads'], 0)
                self.assertIs(report['completed'], False)
                self.assertEqual(device.events, [('tap', REWARD_POINT, 0.)])

    def test_optional_template_builder_skips_only_missing_optional_capture(self):
        module_spec = importlib.util.spec_from_file_location('ad_template_builder', ROOT / 'scripts/build-ad-rewards-templates.py')
        builder = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(builder)
        for optional, exists, valid_image in ((True, False, False), (False, False, False),
                                             (True, True, False), (True, True, True)):
            with self.subTest(optional=optional, exists=exists, valid_image=valid_image), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                spec = {'screen': [1280, 720], 'threshold': .9, 'regions': {
                    'ad_watch_bonus_question': {'capture': 'bonus.png', 'box': [408, 245, 872, 295], 'optional': optional}}}
                manifest = root / 'manifest.json'
                manifest.write_text(json.dumps(spec), encoding='utf-8')
                if exists:
                    if valid_image:
                        self.assertTrue(cv2.imwrite(str(root / 'bonus.png'), np.full((720, 1280, 3), 255, np.uint8)))
                    else:
                        (root / 'bonus.png').write_bytes(b'broken image')
                if (not exists and not optional) or (exists and not valid_image):
                    with self.assertRaises((FileNotFoundError, ValueError, RuntimeError)):
                        builder.build(root, root / 'output', manifest)
                else:
                    builder.build(root, root / 'output', manifest)
                    config = json.loads((root / 'output/config.json').read_text(encoding='utf-8'))
                    if exists:
                        anchor = config['anchors']['ad_watch_bonus_question']
                        self.assertEqual(anchor['sha256'], hashlib.sha256((root / 'output' / anchor['path']).read_bytes()).hexdigest())
                        self.assertEqual(anchor['source_sha256'], hashlib.sha256((root / 'bonus.png').read_bytes()).hexdigest())
                    else:
                        self.assertEqual(config['anchors'], {})

    def test_optional_bonus_template_corrupt_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'bonus.png').write_bytes(b'corrupted')
            (root / 'config.json').write_text(json.dumps({'screen': [1280, 720], 'threshold': .9,
                'anchors': {'ad_watch_bonus_question': {'path': 'bonus.png', 'box': [408, 245, 872, 295],
                    'sha256': hashlib.sha256(b'original').hexdigest()}}}), encoding='utf-8')
            with patch('project_sekai.ad_rewards.LineOcr') as ocr:
                with self.assertRaisesRegex(ValueError, '哈希不符.*ad_watch_bonus_question'):
                    AdRewardPages(root / 'config.json', root / 'unused')
                ocr.assert_not_called()

    @unittest.skipUnless((ROOT / '.local/ad-rewards-templates/config.json').is_file()
                         and (ROOT / '.local/mfa-generic/config/maapjsk-templates.json').is_file(),
                         '本机原始奖励页回放，图片保持忽略')
    def test_real_five_and_four_card_pages_are_single_frame_rewards_without_ocr(self):
        navigator = Navigator(None, ROOT / '.local/mfa-generic/config/maapjsk-templates.json')
        pages = AdRewardPages(ROOT / '.local/ad-rewards-templates/config.json',
                              ROOT / 'resource/models/song_title_ocr', navigator=navigator)
        pages.ocr = Mock()
        pages.ocr.read.side_effect = AssertionError('奖励页点击之前不得调用次数 OCR')
        paths = [ROOT / '.local/ad-rewards-20261007/reward-list.png',
                 ROOT / '.local/mfa-generic/debug/ad-rewards-runs/20261007-233732-f12182e9/failure.png',
                 ROOT / '.local/ad-rewards-20261007/watch-confirm.png']
        for path in paths:
            with self.subTest(path=path.name):
                if not path.is_file():
                    self.skipTest(f"可选本机历史截图已清理：{path.name}")
                expected = 'watch_confirm' if path.name == 'watch-confirm.png' else 'rewards'
                self.assertEqual(pages.observe(read_image(path)), {'state': expected})
        pages.ocr.read.assert_not_called()

    def test_world_map_first_receipt_without_switch_retries_then_uses_actual_map(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, clock = self.workflow(Path(directory), popups=False,
                                                 world_map=True, ignored_world_requests=1)
            persist = workflow.persist
            delayed = False
            def slow_first_request_persistence():
                nonlocal delayed
                if (workflow.report['navigation'] and not delayed
                        and workflow.report['navigation'][-1].get('world_map_request') == 1):
                    delayed = True
                    clock.now += .8
                persist()
            workflow.persist = slow_first_request_persistence
            report = workflow.run()
        switches = [event for event in device.events if event[:2] == ('tap', (1174, 627))]
        self.assertEqual(len(switches), 2)
        self.assertGreaterEqual(switches[1][2] - switches[0][2], 1.)
        self.assertGreaterEqual(switches[0][2], .4)
        self.assertFalse(report['completed'])


    def test_world_map_unchanged_page_consumes_only_three_requests_then_times_out(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), world_map=True, ignored_world_requests=99)
            with self.assertRaisesRegex(TimeoutError, '世界地图三次请求'):
                workflow.run()
        self.assertEqual(device.world_requests, 3)
        self.assertEqual(device.state, 'world_map')
        self.assertFalse(any(event[:2] == ('tap', (223, 435)) for event in device.events))


    def test_world_map_unknown_transition_does_not_receive_retry_input(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow, device, _ = self.workflow(Path(directory), popups=False,
                                                 world_map=True, ignored_world_requests=1)
            observe, tap = device.observe, device.tap
            unknown_frames = 0
            def transient_observe(frame):
                nonlocal unknown_frames
                if unknown_frames > 0:
                    unknown_frames -= 1
                    return {'state': 'unknown'}
                return observe(frame)
            def request(x, y):
                nonlocal unknown_frames
                self.assertEqual(unknown_frames, 0)
                tap(x, y)
                if device.world_requests == 1 and (x, y) == (1174, 627):
                    unknown_frames = 3
            device.observe, device.tap = transient_observe, request
            report = workflow.run()
        self.assertFalse(report['completed'])
        self.assertEqual(device.world_requests, 2)


    def test_dynamic_map_and_phone_targets_reject_duplicate_candidates(self):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.threshold = .9
        template = np.random.default_rng(27).integers(0, 256, (23, 60, 3), dtype=np.uint8)
        pages.anchors = {'target': (template, (0, 0, 60, 23))}
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[180:203, 650:710] = template
        self.assertEqual(pages.unique_target(frame, 'target', (0, 100, 1280, 290))[0], [680, 191])
        frame[150:173, 100:160] = template
        self.assertIsNone(pages.unique_target(frame, 'target', (0, 100, 1280, 290)))


    def test_cm_two_scales_reject_different_phone_objects(self):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.threshold = .9
        template = np.random.default_rng(31).integers(0, 256, (31, 50, 3), dtype=np.uint8)
        pages.anchors = {'ad_cm': (template, (0, 0, 50, 31))}
        frame = np.zeros((720, 1280, 3), np.uint8)
        small = cv2.resize(template, (45, 28), interpolation=cv2.INTER_LINEAR)
        frame[185:213, 393:438] = small
        self.assertEqual(pages.cm_target(frame)[0], [415, 199])
        frame[150:181, 800:850] = template
        self.assertIsNone(pages.cm_target(frame))


    def test_two_scale_matches_of_same_phone_are_merged_without_lowering_threshold(self):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.threshold = .9
        pages.anchors = {'ad_cm': (np.zeros((31, 50, 3), np.uint8), (0, 0, 50, 31))}
        full, small = np.zeros((180, 1200), np.float32), np.zeros((180, 1200), np.float32)
        full[80, 300], small[80, 301] = .96, .95
        with patch('project_sekai.ad_rewards.cv2.matchTemplate', side_effect=[full, small]):
            self.assertEqual(pages.cm_target(np.zeros((720, 1280, 3), np.uint8))[0], [325, 195])
        self.assertEqual(pages.threshold, .9)


    def test_phone_core_with_non_cm_caption_cannot_become_clickable_cm(self):
        pages = AdRewardPages.__new__(AdRewardPages)
        pages.threshold = .9
        template = np.random.default_rng(34).integers(0, 256, (31, 50, 3), dtype=np.uint8)
        pages.anchors = {'ad_cm': (template, (0, 0, 50, 31))}
        pages.matches = lambda frame, name: name == 'ad_home'
        pages.navigator = SimpleNamespace(threshold=.83, templates={'home': None, 'life_hud': None, 'playing': None},
                                          match=lambda frame, name: (float(name == 'home'), (0, 0)))
        pages.ocr = Mock()
        pages.ocr.read.return_value = Reading('SHOP', .99)
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[150:181, 800:850] = template
        self.assertEqual(pages.observe(frame)['state'], 'home')


    def test_template_corruption_is_rejected_before_loading_ocr_or_device_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'template.png').write_bytes(b'corrupted')
            (root / 'config.json').write_text(json.dumps({'screen': [1280, 720], 'threshold': .9,
                'anchors': {'ad_home': {'path': 'template.png', 'box': [0, 0, 20, 20],
                                        'sha256': hashlib.sha256(b'original').hexdigest()}}}))
            with self.assertRaisesRegex(ValueError, '哈希不符'):
                AdRewardPages(root / 'config.json', root / 'unused')


    @unittest.skipUnless((ROOT / '.local/ad-rewards-templates/config.json').is_file()
                         and (ROOT / '.local/mfa-generic/config/maapjsk-templates.json').is_file(),
                         '仅本机保存帧回归，截图与模板保持忽略')
    def test_saved_home_map_phone_and_loading_frames_replay_actual_detection(self):
        navigator = Navigator(None, ROOT / '.local/mfa-generic/config/maapjsk-templates.json')
        pages = AdRewardPages(ROOT / '.local/ad-rewards-templates/config.json',
                              ROOT / 'resource/models/song_title_ocr', navigator=navigator)
        captures = ROOT / '.local/ad-rewards-20261007'
        for name, expected in [('home-initial', 'home'), ('restarted-home-clear', 'home'),
                               ('scramble-start', 'street'), ('restarted-home-ready', 'unknown'),
                               ('restarted-home', 'unknown'), ('first-ad-after10', 'unknown'),
                               ('restarted-map', 'world_map'), ('restarted-real-map', 'map')]:
            with self.subTest(name=name):
                self.assertEqual(pages.observe(read_image(captures / f'{name}.png'))['state'], expected)
        for name, x in [('scramble-right-1', 1152), ('restarted-street-right', 1224), ('restarted-street-right-2', 668)]:
            with self.subTest(name=name):
                state = pages.observe(read_image(captures / f'{name}.png'))
                self.assertEqual(state['state'], 'street_cm')
                self.assertAlmostEqual(state['target'][0], x, delta=3)
        self.assertTrue(loading_spinner(read_image(captures / 'first-ad-after10.png')))
        self.assertEqual(pages.observe(read_image(captures / 'reward-after-restart.png')), {'state': 'rewards'})
        failure = ROOT / '.local/mfa-generic/debug/ad-rewards-runs/20261007-213416-72bc2802/failure.png'
        if failure.is_file():
            state = pages.observe(read_image(failure))
            self.assertEqual(state['state'], 'world_map')
            self.assertAlmostEqual(state['target'][0], 1170, delta=5)
        small_phone = ROOT / '.local/mfa-generic/debug/ad-rewards-runs/20261007-215225-e51a49da/failure.png'
        if small_phone.is_file():
            state = pages.observe(read_image(small_phone))
            self.assertEqual(state['state'], 'street_cm')
            self.assertAlmostEqual(state['target'][0], 416, delta=3)
            self.assertAlmostEqual(state['target'][1], 203, delta=3)


    def test_new_entry_defaults_off_and_pipeline_agent_names_resolve(self):
        interface = json.loads((ROOT / 'interface.json').read_text(encoding='utf-8'))
        task = next(task for task in interface['task'] if task['name'] == 'AdRewards')
        self.assertFalse(task['default_check'])
        self.assertEqual(task['option'], [])
        self.assertFalse(any(task.get(key) for key in ("description", "advanced", "repeatable", "document")))
        self.assertNotIn("AdPlaybackRecovery", interface["option"])
        pipeline = json.loads((ROOT / 'resource/pipeline/ad_rewards.json').read_text(encoding='utf-8'))
        self.assertEqual(pipeline[task['entry']]['custom_action'], 'ProjectSekaiAdRewards')
        self.assertIn("可能无法领取", pipeline[task["entry"]]["focus"]["Node.Action.Starting"]["content"])
        self.assertNotIn("7 次", pipeline[task["entry"]]["focus"]["Node.Action.Succeeded"]["content"])
        self.assertEqual(pipeline[task["entry"]]["custom_action_param"], {})
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        with patch.object(agent, 'create_workflow') as create:
            create.return_value.run.return_value = {'completed': True}
            self.assertTrue(agent.ProjectSekaiAdRewards().run(context, SimpleNamespace()))
            create.return_value.run.assert_called_once()
            self.assertEqual(create.call_args.kwargs, {})
            for params in ({"enhanced": False}, {"enhanced": True}, {}):
                args = SimpleNamespace(custom_action_param=json.dumps(params))
                self.assertTrue(agent.ProjectSekaiAdRewards().run(context, args))
                self.assertEqual(create.call_args.kwargs, {})
        context.tasker.stopping = True
        with patch.object(agent, 'create_workflow') as create:
            self.assertFalse(agent.ProjectSekaiAdRewards().run(context, SimpleNamespace()))
            create.assert_not_called()

    def test_agent_uses_the_same_connected_controller_without_modes(self):
        context = SimpleNamespace(tasker=SimpleNamespace(controller=Mock(), stopping=False))
        with tempfile.TemporaryDirectory() as directory, patch.object(agent, "Navigator"), \
                patch.object(agent, "AdRewardPages"), patch.object(agent, "MaaDevice") as make_device:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "config/ad-rewards-templates.json").write_text("{}", encoding="utf-8")
            workflow = agent.create_workflow(context, root)
            make_device.assert_called_once_with(context.tasker.controller)
            self.assertIs(workflow.device, make_device.return_value)
            self.assertIs(workflow.game_login.device, workflow.device)
            self.assertFalse(hasattr(workflow, "enhanced"))

    def test_invalid_reveal_option_never_starts_flow(self):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        for params in ({"enhanced": "true"}, {"enhanced": 1}, {"other": True}, ["enhanced"],
                       {"return_to_game": True}, {"enhanced": True, "return_to_game": 1}):
            with self.subTest(params=params), patch.object(agent, "create_workflow") as create, \
                    patch("project_sekai.diagnostics.load_policy"), patch.object(agent, "visible_log"), \
                    patch.object(agent.traceback, "print_exc"):
                args = SimpleNamespace(custom_action_param=json.dumps(params))
                self.assertFalse(agent.ProjectSekaiAdRewards().run(context, args))
                create.assert_not_called()

    def test_agent_rejects_missing_false_or_non_boolean_completion_with_visible_error(self):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        for report in (None, [], {}, {'completed': False, 'error': '未弹出观看确认'},
                       {'completed': 'true'}, {'completed': 1}, {'completed': None}):
            with self.subTest(report=report), patch.object(agent, 'create_workflow') as create, \
                    patch('project_sekai.diagnostics.load_policy'), patch.object(agent, 'visible_log') as visible:
                create.return_value.run.return_value = report
                self.assertFalse(agent.ProjectSekaiAdRewards().run(context, SimpleNamespace()))
                self.assertIn('广告奖励中止', visible.call_args.args[1])
                if isinstance(report, dict) and report.get('error'):
                    self.assertIn(report['error'], visible.call_args.args[1])

    def test_agent_failed_no_confirmation_with_logging_disabled_creates_no_files(self):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        was_disabled = not diagnostics.enabled()
        try:
            diagnostics.configure(True, framework=False)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                workflow, device, _ = self.workflow(root / 'reports', popups=False)
                device.state = 'rewards'
                with patch.object(agent, 'create_workflow', return_value=workflow), \
                        patch('project_sekai.diagnostics.load_policy'), patch.object(agent, 'visible_log') as visible:
                    self.assertFalse(agent.ProjectSekaiAdRewards().run(context, SimpleNamespace()))
                self.assertEqual(workflow.report['started_ads'], 0)
                self.assertIs(workflow.report['completed'], False)
                self.assertIn('观看确认', visible.call_args.args[1])
                self.assertEqual(list(root.iterdir()), [])
        finally:
            diagnostics.configure(was_disabled, framework=False)


    def test_agent_propagates_failure_and_cancel_without_claiming_success(self):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        for failure in (TimeoutError('广告超时'), InterruptedError('停止')):
            with self.subTest(failure=failure), patch.object(agent, 'create_workflow') as create, \
                    patch.object(agent, 'visible_log'):
                create.return_value.run.side_effect = failure
                self.assertFalse(agent.ProjectSekaiAdRewards().run(context, SimpleNamespace()))



if __name__ == "__main__":
    unittest.main()
