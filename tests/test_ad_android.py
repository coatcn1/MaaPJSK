import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import test_ad_rewards as fixtures
from project_sekai import ad_android
from project_sekai.ad_android import APPLOVIN, Activity, ad_focus, read_native_layer, return_command, task_pair
from project_sekai.ad_controls import read_window, web_overlay_control
from project_sekai.ad_playback import MIN_PLAYBACK, PLAYER_ACTIVITIES, SWITCH_AFTER, WATCH_LIMIT, is_player
from project_sekai.ad_rewards import WATCH_POINT
from project_sekai.device import DeviceReadError


GAME = "com.sega.pjsekai"
COMPONENT = GAME + "/com.google.firebase.MessagingUnityPlayerActivity"
PLAYER = GAME + "/com.applovin.adview." + APPLOVIN
UNITY_WEB = "com.unity3d.ads.adplayer.FullScreenWebViewDisplay"
MAIN_RECORD = f"ActivityRecord{{a123 u0 {COMPONENT} t42}}"
AD_RECORD = f"ActivityRecord{{f456 u0 {PLAYER} t42}}"
BEFORE = f"  topResumedActivity={MAIN_RECORD}\n    * Hist  #0: {MAIN_RECORD}"
DURING = f"  topResumedActivity={AD_RECORD}\n    * Hist  #1: {AD_RECORD}\n    * Hist  #0: {MAIN_RECORD}"
RESTORED = f"  topResumedActivity={MAIN_RECORD}\n    * Hist  #1: {MAIN_RECORD}\n    * Hist  #0: {AD_RECORD}"


def unity_card(label="打开商店", progress="100"):
    full = "[0,0][1280,720]"

    def group(child, bounds=full, cls="android.view.View", rid="", clickable="false"):
        return fixtures._node(bounds=bounds, cls=cls, rid=rid, clickable=clickable, child=child)

    def button(text, box):
        return fixtures._node(text, bounds=box, cls="android.widget.Button", extra='focusable="true"')

    panel = group(button("privacy", "[6,666][54,714]")
                  + group(button(label, "[39,37][162,82]"), "[21,36][178,84]")
                  + fixtures._node(progress, bounds="[0,711][1280,720]", cls="android.widget.ProgressBar",
                                   clickable="false"))
    body = group(fixtures._node(bounds=full, cls="android.widget.Image"))
    page = group(group(panel + body) + group("", "[0,672][1280,720]"), rid="root", clickable="true")
    web = group(group(page, cls="android.webkit.WebView"), cls="android.webkit.WebView")
    return fixtures._window(group(web, cls="android.widget.FrameLayout", rid="android:id/content"))


def activity_views(*, hidden=False):
    button = "GFE...C.. 0,0-0,0" if hidden else "VFE...C.. 1177,30-1217,70"
    icon = "0,0-0,0" if hidden else "0,0-40,40"
    return f"""  ACTIVITY {PLAYER} 12ab
    View Hierarchy:
      DecorView@ab
        android.widget.LinearLayout{{101 V.E...... 0,0-1280,720}}
          android.view.ViewStub{{102 G.E...... 0,0-0,0 android:id/action_mode_bar_stub}}
          android.widget.FrameLayout{{103 V.E...... 0,0-1280,720 android:id/content}}
            android.widget.FrameLayout{{104 V.E...... 0,0-1280,720}}
              AppLovinAdView{{}}
                com.applovin.impl.adview.b{{105 VFED..CL. 0,0-1280,720}}
              com.applovin.impl.adview.g{{106 {button}}}
                com.applovin.impl.adview.i{{107 V.ED..... {icon}}}
"""


class AndroidAdTests(unittest.TestCase):
    def setup_task(self, directory, *, popups=1):
        task, device, clock = fixtures.AdRewardsTests().workflow(Path(directory), max_popup_starts=popups)
        device.state = "rewards"
        device.live_activity = APPLOVIN
        return task, device, clock

    def test_only_focused_game_sdk_components_are_players(self):
        component = "com.mbridge.msdk.reward.player.NewRewardActivity"
        line = f"mCurrentFocus=Window{{abc u0 {GAME}/{component}}}"
        self.assertTrue(is_player(ad_focus(line, PLAYER_ACTIVITIES)[1]))
        for output in (line.replace(GAME, "other.package"), line.replace("msdk.", "msdkother."),
                       line.replace("NewRewardActivity", "ConsentVideoActivity"),
                       line.replace("NewRewardActivity", "SdkSettingsActivity"),
                       line.replace("NewRewardActivity", "RewardInspectorActivity"),
                       line.replace("mCurrentFocus", "mFocusedApp"), line.replace(component, "my.AdSettingsActivity"),
                       line.replace(component, "com.sega.pjsekai.UnityPlayerActivity")):
            self.assertFalse(is_player(ad_focus(output, PLAYER_ACTIVITIES)[1]))

    def test_unity_web_player_without_activity_suffix_requires_the_exact_sdk_class(self):
        line = f"mCurrentFocus=Window{{abc u0 {GAME}/{UNITY_WEB}}}"
        package, player = ad_focus(line, PLAYER_ACTIVITIES)
        self.assertEqual((package, player), (GAME, "sdk:" + UNITY_WEB))
        self.assertTrue(is_player(player))
        stack = DURING.replace(PLAYER, GAME + "/" + UNITY_WEB)
        owner = task_pair(BEFORE)
        self.assertEqual(task_pair(stack, owner, player).component, GAME + "/" + UNITY_WEB)
        for altered in (".FullScreenWebViewDisplay", "org.other.FullScreenWebViewDisplay",
                        UNITY_WEB + "Dialog", UNITY_WEB.replace("adplayer", "settings")):
            self.assertFalse(is_player(ad_focus(line.replace(UNITY_WEB, altered), PLAYER_ACTIVITIES)[1]))
            self.assertIsNone(task_pair(stack.replace(UNITY_WEB, altered), owner, player))
        self.assertFalse(is_player(ad_focus(line.replace(GAME, "other.app"), PLAYER_ACTIVITIES)[1]))
        self.assertFalse(is_player(ad_focus(line.replace("mCurrentFocus", "mFocusedApp"), PLAYER_ACTIVITIES)[1]))
        with tempfile.TemporaryDirectory() as directory:
            task, device, _ = self.setup_task(directory)
            device.window = GAME + "/" + UNITY_WEB
            with self.assertRaisesRegex(RuntimeError, "不会接管"):
                task.run()
            self.assertEqual((device.screenshots, device.events), (0, []))

    def test_unity_busy_webview_rechecks_the_same_active_window_before_close(self):
        for case in ("close", "timer", "unavailable", "broken", "focus", "stop", "late", "unbuilt", "other"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                task, device, clock = self.setup_task(directory)
                if case != "other":
                    device.live_activity = "FullScreenWebViewDisplay"
                shell, tap = device.checked_shell, device.tap
                full, active, clicks = [], [], []
                close = fixtures._window(fixtures._node("Close"))

                def hierarchy():
                    full.append(clock.now)
                    if len(full) == 1:
                        return unity_card(progress="50")
                    if case == "timer" and len(full) > 3:
                        return fixtures._window(fixtures._node("5s", clickable="false"))
                    if len(full) <= 3:
                        clock.now += 4.
                        return None
                    return close

                def request(command):
                    if command == "dumpsys window":
                        return shell(command).replace(GAME + "/.FullScreenWebViewDisplay", GAME + "/" + UNITY_WEB)
                    self.assertEqual(command, "active")
                    self.assertEqual(len(full), 3)
                    self.assertGreaterEqual(clock.now, MIN_PLAYBACK)
                    active.append(clock.now)
                    if len(active) == 2:
                        if case == "unavailable":
                            return "MAAPJSK_UI_PENDING\n"
                        if case == "broken":
                            return "<hierarchy>"
                        if case == "timer":
                            return fixtures._window(fixtures._node("5s", clickable="false"))
                    if len(active) == 3:
                        if case == "focus":
                            device.window = "other.app/.OtherActivity"
                        if case == "stop":
                            task.stop_requested = lambda: True
                        if case == "late":
                            clock.now += WATCH_LIMIT
                    return close

                def send(x, y):
                    if device.state == "unknown":
                        clicks.append((len(full), len(active)))
                    tap(x, y)

                device.ad_hierarchy, device.checked_shell, device.tap = hierarchy, request, send
                with patch("project_sekai.ad_playback.active_window_command",
                           return_value=None if case == "unbuilt" else "active"):
                    if case in ("timer", "focus", "stop", "late"):
                        with self.assertRaises((TimeoutError, RuntimeError, InterruptedError)):
                            task.run()
                        self.assertFalse(clicks)
                    else:
                        report = task.run()
                        self.assertEqual(report["normal_returns"], 1)
                        self.assertEqual(report["ads"][0]["controls"][0]["method"],
                                         "active_window" if case == "close" else "uiautomator")
                        self.assertEqual(clicks, [(3, 3)] if case == "close" else
                                         [(6, 0 if case in ("unbuilt", "other") else 2)])
                self.assertEqual(device.starts, 1)
                self.assertFalse(any(event[0] == "back" for event in device.events))

    def test_active_window_reader_requires_pinned_code_and_cleans_up_each_dump(self):
        import hashlib
        with patch.object(Path, "read_bytes", side_effect=FileNotFoundError):
            self.assertIsNone(ad_android.active_window_command())
        with patch.object(Path, "read_bytes", return_value=b"invalid"):
            self.assertIsNone(ad_android.active_window_command())
            with patch.object(ad_android, "AD_WINDOW_SHA256", hashlib.sha256(b"invalid").hexdigest()):
                first, second = ad_android.active_window_command(), ad_android.active_window_command()
        self.assertNotEqual(first, second)
        self.assertRegex(first, r"umask 077; d=/data/local/tmp/maapjsk_ad_[a-f0-9]{32};")
        self.assertIn('rm -f "$d/window.dex" "$d/view.xml"; rmdir "$d"', first)
        self.assertIn("timeout 4 app_process /system/bin AdWindowDump", first)
        self.assertIn('head -c 262145 "$d/view.xml"', first)
        self.assertNotRegex(first, r"input |setprop |screencap|am start|force-stop|pm install")

    def test_unity_store_requires_completed_progress_and_the_original_full_layout(self):
        player = "sdk:" + UNITY_WEB
        xml = unity_card()
        button = read_window(xml, player).control
        self.assertEqual((button.kind, button.source, button.x, button.y), ("store", "unity_web_store", 100, 59))
        self.assertEqual(read_window(xml, player, compressed=True).status, "requires_full_tree")
        self.assertEqual(read_window(unity_card(progress="99"), player).status, "video")
        for activity in ("UnityAdsFullscreenActivity", APPLOVIN, "AdActivity"):
            self.assertIsNone(read_window(xml, activity).control)
        for bad in (unity_card("下载"), unity_card("安装"), unity_card("打开"), unity_card(progress=""),
                    xml.replace("privacy", "other"), xml.replace('focusable="true"', 'focusable="false"'),
                    xml.replace("android.widget.Image", "android.widget.TextView"),
                    xml.replace("[39,37][162,82]", "[39,437][162,482]"),
                    xml.replace("[21,36][178,84]", "[0,0][1280,720]"),
                    xml.replace('text="打开商店"', 'visible="false" text="打开商店"'),
                    xml.replace('text="打开商店" content-desc=""', 'text="打开商店" content-desc="下载"'),
                    xml.replace(GAME, "foreign.app", 1), xml.replace('resource-id="root"', 'resource-id="other"'),
                    xml.replace("</node></hierarchy>", fixtures._node("广告") + "</node></hierarchy>"),
                    fixtures._window(fixtures._node("打开商店"))):
            self.assertIsNone(read_window(bad, player).control)

    def test_unity_store_opens_once_and_return_requires_fresh_controls(self):
        for mode in ("delayed_close", "skip_then_close", "unchanged"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                task, device, clock = self.setup_task(directory)
                shell, tap = device.checked_shell, device.tap
                device.live_activity = "FullScreenWebViewDisplay"
                device.checked_shell = lambda command: shell(command).replace(
                    GAME + "/.FullScreenWebViewDisplay", GAME + "/" + UNITY_WEB)
                actions = []

                def hierarchy():
                    self.assertFalse(device.store)
                    if not actions or mode == "unchanged":
                        return unity_card()
                    if mode == "delayed_close":
                        # 实机从商店回来先出现推广页，左上角的 Close 要再等一会儿才出现。
                        buttons = [fixtures._node("安装", bounds="[639,495][1045,570]")]
                        if clock.now >= actions[0][2] + 6:
                            buttons.append(fixtures._node("Close", bounds="[21,36][60,75]", cls="android.widget.Button"))
                        return fixtures._window(*buttons)
                    if clock.now < actions[0][2] + 6:
                        return unity_card()
                    if len(actions) == 1:
                        return unity_card("跳过")
                    return fixtures._window(fixtures._node("Close"))

                def send(x, y):
                    if device.state == "unknown":
                        self.assertFalse(device.store)
                        actions.append((x, y, clock.now))
                        if len(actions) == 1:
                            device.store = True
                            return
                        if mode == "delayed_close":
                            self.assertEqual((x, y), (40, 55))
                            device.state = "rewards"
                            return
                        if mode == "skip_then_close" and len(actions) == 2:
                            return
                    tap(x, y)

                device.ad_hierarchy, device.tap = hierarchy, send
                if mode != "unchanged":
                    report = task.run()
                    self.assertEqual(report["normal_returns"], 1)
                    self.assertGreaterEqual(actions[1][2] - actions[0][2], 6.)
                else:
                    with self.assertRaises(TimeoutError):
                        task.run()
                attempt = task.report["ads"][0]
                self.assertEqual((attempt["back_requests"], attempt["store_returns"]), (1, 1))
                expected = [("store", 100, 59)]
                if mode == "delayed_close":
                    expected.append(("close", 40, 55))
                if mode == "skip_then_close":
                    expected.extend([("skip", 100, 59), ("close", 1234, 40)])
                self.assertEqual([(c["action"], *c["point"]) for c in attempt["controls"]], expected)
                self.assertEqual([(x, y) for x, y, _ in actions], [p[1:] for p in expected])
                self.assertGreaterEqual(actions[0][2], MIN_PLAYBACK)

    def test_inmobi_requires_close_icon_inside_a_single_button_and_wrapper(self):
        area = "[657,36][702,81]"
        image = fixtures._node("Close", rid="closeBtnImg", cls="android.widget.Image",
                               bounds="[669,48][690,69]", clickable="false")
        inner = fixtures._node(bounds=area, cls="android.view.View", clickable="false", child=image)
        button = fixtures._node(bounds=area, cls="android.view.View", rid="ecCloseBtn", child=inner)
        player = "InMobiAdActivity"
        xml = fixtures._window(button, portrait=True)
        control = read_window(xml, player).control
        self.assertEqual((control.kind, control.source, control.x, control.y), ("close", "inmobi_icon_close", 679, 58))
        self.assertIsNone(read_window(xml, "AdActivity").control)
        self.assertEqual(read_window(xml, player, compressed=True).status, "requires_full_tree")
        for bad in (xml.replace('"Close"', '"Mute"'), xml.replace('"Close"', '"Install"'), xml.replace('"Close"', '""'),
                    xml.replace("closeBtnImg", "download"), xml.replace("ecCloseBtn", "cta"),
                    xml.replace("[669,48][690,69]", "[659,38][719,98]"),
                    xml.replace(area, "[0,0][720,1280]", 1), xml.replace(inner, inner + inner),
                    xml.replace(image, image + image),
                    xml.replace(image, image.replace('clickable="false"', 'clickable="true"')),
                    xml.replace(image, image.replace(GAME, "other.package")),
                    xml.replace(inner, inner.replace('enabled="true"', 'enabled="false"', 1)),
                    fixtures._window(button, fixtures._node("4s", bounds="[2,8][90,40]"), portrait=True)):
            self.assertIsNone(read_window(bad, player).control)

    def test_inmobi_reuses_close_only_after_the_sheet_disappears(self):
        full, corner = "[0,0][720,1280]", "[657,36][702,81]"

        def view(box, children="", rid="", clickable="false"):
            return fixtures._node(rid=rid, bounds=box, cls="android.view.View", clickable=clickable, child=children)

        image = fixtures._node("Close", rid="closeBtnImg", cls="android.widget.Image",
                               bounds="[669,48][690,69]", clickable="false")
        button = view(corner, view(corner, image), "ecCloseBtn", "true")
        card = view(full, view(corner, button) + view(full, clickable="true"))
        cover = view(full, view("[0,255][720,1280]", clickable="true"), clickable="true")
        badge = view("[18,1206][51,1239]")
        for mode in ("covered", "landscape", "unchanged", "reverse", "unknown", "offset"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                task, device, _ = self.setup_task(directory)
                device.live_activity = "InMobiAdActivity"
                taps, original = [], device.tap

                def hierarchy():
                    visible = bool(taps) if mode == "reverse" else not taps or mode == "unchanged"
                    middle = cover if visible else ""
                    if mode == "unknown" and taps:
                        middle = view(full)
                    layout = view(full, card + middle + badge)
                    if mode in ("landscape", "offset"):
                        sheet = "[159,144][1122,720]" if mode == "landscape" else "[100,144][1063,720]"
                        layout = (layout.replace(full, "[0,0][1280,720]").replace(corner, "[1176,24][1221,69]")
                                  .replace("[669,48][690,69]", "[1188,36][1209,57]")
                                  .replace("[0,255][720,1280]", sheet).replace("[18,1206][51,1239]", "[24,639][57,672]"))
                        return fixtures._window(layout)
                    return fixtures._window(layout, portrait=True)

                def send(x, y):
                    if device.state != "unknown":
                        return original(x, y)
                    self.assertEqual((x, y), (1198, 46) if mode in ("landscape", "offset") else (679, 58))
                    taps.append((x, y))
                    if len(taps) == 2:
                        device.state = "rewards"

                device.ad_hierarchy, device.tap = hierarchy, send
                if mode in ("covered", "landscape"):
                    attempt = task.run()["ads"][0]
                    self.assertEqual([c["source"] for c in attempt["controls"]], ["inmobi_close", "inmobi_card_close"])
                    self.assertEqual(attempt["status"], "returned")
                else:
                    with self.assertRaises(TimeoutError):
                        task.run()
                    self.assertEqual(len(taps), 1)

    def test_android_native_uses_visible_sibling_and_relative_icon_not_hidden_slot(self):
        source = activity_views()
        layer = read_native_layer(source, APPLOVIN)
        self.assertEqual((layer.kind, layer.control.x, layer.control.y), ("native", 1197, 50))
        hidden = read_native_layer(activity_views(hidden=True), APPLOVIN)
        self.assertEqual((hidden.kind, hidden.control), ("web", None))
        for bad in (source + source, source.replace(GAME, "different"), source.replace("VFE...C..", "VFE......"),
                    source.replace("LinearLayout{101 V.", "LinearLayout{101 G."),
                    source.replace("ViewStub{102 G.", "ViewStub{102 V."),
                    source.replace("LinearLayout{101 V.E...... 0,0", "LinearLayout{101 V.E...... 8,8"),
                    source.replace("  android.widget.LinearLayout", "android.widget.LinearLayout"),
                    source.replace("1177,30", "1120,30"), source.replace("0,0-40,40", "3,3-43,43"),
                    source.replace("V.E...... 0,0-1280,720 android:id/content", "V.E...... 0,5-1280,725 android:id/content"),
                    source.replace("adview.i", "adview.x"), source.replace("adview.b", "adview.c"),
                    source + "              android.view.View{108 VFE...C.. 0,0-40,40}\n"):
            self.assertIsNone(read_native_layer(bad, APPLOVIN))
        self.assertIsNone(read_native_layer(source, "AdActivity"))

    def test_unsupported_carousel_accepts_isolated_overlay_only_with_system_confirmation(self):
        # 正文增加一条非文字装饰节点后，原来的双栏排版规则不成立，独立悬浮按钮仍在正文外。
        xml = fixtures._applovin_card(split=True, carousel=True)
        old = fixtures._node("Description", bounds="[636,144][1162,168]", clickable="false")
        xml = xml.replace(old, fixtures._node(bounds="[640,165][1165,185]", cls="android.view.View", clickable="false"))
        self.assertEqual(read_window(xml, APPLOVIN).status, "waiting")
        self.assertEqual(web_overlay_control(xml).source, "applovin_web_split")
        for bad in (xml.replace("[1227,18][1242,34]", "[1190,19][1200,38]"),
                    xml.replace("[0,696][24,720]", "[0,0][24,24]"),
                    xml.replace("[612,615][1260,684]", "[1203,0][1266,57]"),
                    xml.replace("[1177,69][1280,519]", "[1177,18][1280,519]"),
                    xml.replace("[588,69][1179,519]", "[603,69][1194,519]"),
                    xml.replace("[0,0][0,0]", "[1190,10][1260,58]"),
                    xml.replace("</node></hierarchy>", fixtures._node("16s", clickable="false") + "</node></hierarchy>"),
                    xml.replace('class="android.widget.Image"', 'class="android.widget.TextView"'),
                    xml.replace('resource-id="root"', 'resource-id="store"')):
            self.assertIsNone(web_overlay_control(bad))
        with tempfile.TemporaryDirectory() as directory:
            task, device, _ = self.setup_task(directory)
            probes = iter([activity_views(hidden=True)] * 2 + [""] + [activity_views(hidden=True)] * 3)
            device.ad_activity_views = Mock(side_effect=probes)
            device.ad_hierarchy = lambda: xml if not actions else fixtures._applovin_card(final=True)
            actions, original = [], device.tap

            def send(x, y):
                if device.state == "unknown":
                    actions.append((x, y, device.ad_activity_views.call_count))
                    if len(actions) == 1:
                        return
                original(x, y)

            device.tap = send
            report = task.run()
        self.assertEqual(actions, [(1234, 28, 6), (1234, 40, 6)])
        self.assertEqual([c["method"] for c in report["ads"][0]["controls"]], ["web_overlay", "uiautomator"])

    def test_pending_tree_uses_native_views_only_after_video_evidence_and_three_confirmations(self):
        for seen in (True, False):
            with self.subTest(seen=seen), tempfile.TemporaryDirectory() as directory:
                task, device, clock = self.setup_task(directory)
                device.ad_activity_views = Mock(return_value=activity_views())
                device.ad_hierarchy = lambda: (fixtures._applovin_native(video=True)
                                               if seen and clock.now < MIN_PLAYBACK else None)
                clicks, original = [], device.tap

                def send(x, y):
                    if device.state == "unknown":
                        clicks.append((x, y, device.ad_activity_views.call_count))
                        device.state = "rewards"
                        return
                    original(x, y)

                device.tap = send
                if seen:
                    ad = task.run()["ads"][0]
                    self.assertEqual(clicks, [(1197, 50, 3)])
                    self.assertEqual(ad["controls"][0]["method"], "activity_view")
                else:
                    with self.assertRaises(TimeoutError):
                        task.run()
                    self.assertEqual(clicks, [])

    def test_applovin_nested_fullscreen_link_needs_video_then_native_confirmation(self):
        full = "[0,0][1280,720]"
        link = fixtures._node(bounds=full, cls="android.view.View", child=fixtures._node(
            bounds=full, cls="android.widget.Image", clickable="false"))
        group = fixtures._node(bounds=full, cls="android.view.View", clickable="false", child=link)
        page = fixtures._node(bounds=full, cls="android.view.View", clickable="false", child=group
                              + fixtures._node(bounds=full, clickable="false"))
        anchor = fixtures._node(rid="adFrame", bounds=full)
        video = fixtures._applovin_native(video=True).replace(anchor, page)
        end = fixtures._applovin_native().replace(anchor, page)
        self.assertEqual(read_window(video, APPLOVIN).status, "native_video")
        self.assertIsNone(read_window(end, APPLOVIN, native_video_seen=True).control)
        for bad in (video.replace(link, link + link), video.replace(link, ""),
                    video.replace(link, link.replace(full, "[60,20][1280,720]")),
                    video.replace("android.widget.VideoView", "android.view.View"),
                    video.replace(group, group.replace(GAME, "other.game")),
                    video.replace(group, group.replace('enabled="true"', 'enabled="false"', 1))):
            self.assertNotEqual(read_window(bad, APPLOVIN).status, "native_video")
        for case in ("matched", "no_video", "hidden"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                task, device, clock = self.setup_task(directory)
                device.ad_hierarchy = lambda: video if clock.now < MIN_PLAYBACK and case != "no_video" else end
                device.ad_activity_views = Mock(return_value=activity_views(hidden=case == "hidden"))
                actions, original = [], device.tap

                def send(x, y):
                    if device.state == "unknown":
                        actions.append((x, y, device.ad_activity_views.call_count))
                        device.state = "rewards"
                        return
                    original(x, y)

                device.tap = send
                if case == "matched":
                    attempt = task.run()["ads"][0]
                    self.assertEqual(actions, [(1197, 50, 3)])
                    self.assertEqual(attempt["controls"][0]["method"], "activity_view")
                else:
                    with self.assertRaises(TimeoutError):
                        task.run()
                    self.assertEqual(actions, [])

    def test_compressed_fallback_cannot_use_anonymous_controls_or_outvote_countdown(self):
        for mode in ("label", "anonymous", "timer"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                task, device, clock = self.setup_task(directory)
                device.ad_hierarchy = lambda: (fixtures._window(fixtures._node("15s", clickable="false"))
                                               if mode == "timer" and clock.now < 20 else None)
                compact = fixtures._applovin_card(final=True) if mode == "anonymous" else fixtures._window(fixtures._node("Close"))
                device.ad_compact_hierarchy = Mock(return_value=compact)
                if mode == "label":
                    ad = task.run()["ads"][0]
                    self.assertEqual((ad["compact_reads"], ad["controls"][0]["method"]), (3, "compressed"))
                else:
                    with self.assertRaises(TimeoutError):
                        task.run()
                    self.assertFalse(task.report["ads"][0]["controls"])
                    if mode == "timer":
                        device.ad_compact_hierarchy.assert_not_called()

    def test_animation_gaps_do_not_replace_the_first_of_three_full_trees_with_compressed(self):
        with tempfile.TemporaryDirectory() as directory:
            task, device, clock = self.setup_task(directory)
            video = fixtures._window(fixtures._node(rid="ad_video", bounds="[0,0][1280,720]", clickable="false"))
            ready = fixtures._applovin_card(final=True)
            # 真实记录中，动画连续两次读不到树，随后只有三个有效样本就再次读不到。
            samples = iter([None, None, ready, ready, ready])
            def read():
                return video if clock.now < MIN_PLAYBACK else next(samples, None)
            device.ad_hierarchy = read
            device.ad_compact_hierarchy = Mock(side_effect=read)
            report = task.run()
            self.assertEqual(report["normal_returns"], 1)
            self.assertEqual(report["ads"][0]["ui_pending"], 2)
            self.assertEqual([c["method"] for c in report["ads"][0]["controls"]], ["uiautomator"])
            device.ad_compact_hierarchy.assert_not_called()

    def test_task_pair_checks_instance_user_order_task_and_exact_component(self):
        main = task_pair(BEFORE)
        ad = task_pair(DURING, main, APPLOVIN)
        self.assertEqual(main, Activity("a123", "0", COMPONENT, "42"))
        self.assertEqual(ad, Activity("f456", "0", PLAYER, "42"))
        self.assertEqual(task_pair(RESTORED, main, restored=ad), main)
        self.assertEqual(task_pair(BEFORE, main, restored=ad), main)
        self.assertIsNone(task_pair(RESTORED.replace("a123", "a321"), main, restored=ad))
        for bad in (DURING.replace("a123", "ff23"), DURING.replace("u0", "u1"),
                    DURING.replace("t42", "t99", 1), DURING.replace(APPLOVIN, "AnotherActivity"),
                    DURING.replace("#1", "#2"), DURING + "\n" + BEFORE, DURING.replace("t42}", "t42 f}"),
                    DURING.replace(PLAYER, "other.package/." + APPLOVIN), DURING.splitlines()[0]):
            self.assertIsNone(task_pair(bad, main, APPLOVIN))
        self.assertEqual(return_command(main), "am start --user 0 --activity-reorder-to-front --activity-single-top -n " + COMPONENT)
        with self.assertRaises(ValueError):
            return_command(Activity("a", "0", COMPONENT + " --other", "1"))

    def stalled_task(self, directory, mode):
        task, device, clock = self.setup_task(directory, popups=2 if mode == "second" else 1)
        original = device.checked_shell
        commands, samples = [], []
        device.ad_hierarchy = lambda: fixtures._window()
        if mode == "busy":
            device.ad_hierarchy = lambda: None
        elif mode == "compressed_timer":
            device.ad_hierarchy = lambda: None
            device.ad_compact_hierarchy = lambda: fixtures._window(fixtures._node("5s", clickable="false"))
        elif mode == "before":
            device.ad_hierarchy = lambda: fixtures._window(fixtures._node("Close")) if samples else fixtures._window()
        elif mode == "after":
            device.ad_hierarchy = lambda: fixtures._window(fixtures._node("Close")) if commands else fixtures._window()
        elif mode == "countdown":
            device.ad_hierarchy = lambda: fixtures._window(fixtures._node("15s", clickable="false"))
        elif mode == "ambiguous":
            device.ad_hierarchy = lambda: fixtures._window(
                fixtures._node("Close"), fixtures._node("Skip", bounds="[15,10][75,60]"))

        def stack():
            if device.state == "watch_confirm":
                return "" if mode == "no_owner" else BEFORE
            if device.state != "unknown":
                return RESTORED.replace("a123", "a777") if mode == "recreated" else RESTORED
            samples.append(clock.now)
            if mode == "changed" and len(samples) % 2 == 0:
                return DURING.replace("f456", "1bca")
            if mode == "foreign":
                return DURING.replace("a123", "2abc")
            if mode == "late":
                clock.now += 40
            if mode == "stop" and len(samples) == 2:
                task.stop_requested = lambda: True
            if mode == "dialog" and len(samples) == 2:
                device.window = GAME + "/.SystemDialog"
            return DURING

        def shell(command):
            if command == "dumpsys window":
                return original(command)
            self.assertEqual(command, return_command(task_pair(BEFORE)))
            self.assertEqual(len(samples), 2)
            self.assertEqual(device.state, "unknown")
            commands.append(clock.now)
            if mode == "lost":
                raise DeviceReadError("未收到回执")
            if mode in ("stays", "after"):
                return "Error: denied"
            if mode == "home":
                device.state = "home"
                device.swipe = lambda *args: None
            else:
                device.state = "rewards"
            return "Starting: Intent"

        device.ad_activity_stack = stack
        device.checked_shell = shell
        return task, device, commands

    def test_return_command_is_automatic_and_does_not_count_as_a_reward(self):
        for mode in ("waiting", "busy", "home"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                task, device, commands = self.stalled_task(directory, mode)
                report = task.run()
                first = next(e[2] for e in device.events if e[:2] == ("tap", WATCH_POINT))
                self.assertEqual(len(commands), 1)
                self.assertGreaterEqual(commands[0] - first, SWITCH_AFTER)
                self.assertLess(commands[0] - first, WATCH_LIMIT)
                self.assertTrue(report["activity_return"]["original_game_confirmed"])
                self.assertEqual(report["started_ads"], 1)
                self.assertEqual(report["normal_returns"], 0)
                self.assertIsNone(report["rewards_claimed"])
                self.assertIsNone(report["daily_exhausted"])
                self.assertNotIn("a123", json.dumps(report))
                self.assertNotIn("f456", json.dumps(report))
                self.assertFalse(report["ads"][0]["controls"])
                if mode == "home":
                    self.assertEqual(report["ads"][0]["status"], "home_after_switch")
                    self.assertEqual(report["recovered_returns"], 0)
                    self.assertTrue(report["home_confirmed"] and report["skipped"])
                else:
                    self.assertEqual(report["ads"][0]["status"], "returned_via_activity")
                    self.assertTrue(report["activity_return"]["rewards_confirmed"])
                    self.assertEqual(report["recovered_returns"], 1)

    def test_stalled_player_returns_to_incomplete_notice_then_checks_list_without_replaying(self):
        with tempfile.TemporaryDirectory() as directory:
            task, device, commands = self.stalled_task(directory, "busy")
            shell, tap = device.checked_shell, device.tap
            clicks = []

            def request(command):
                result = shell(command)
                if command != "dumpsys window":
                    device.state = "watch_incomplete"
                return result

            def send(x, y):
                if (x, y) == (640, 424):
                    self.assertTrue(task.report["activity_return"]["original_game_confirmed"])
                    self.assertEqual(task.report["recovered_returns"], 0)
                    self.assertEqual(device.state, "watch_incomplete")
                    clicks.append(task.clock())
                    device.state = "rewards"
                    return
                tap(x, y)

            device.checked_shell, device.tap = request, send
            report = task.run()
            attempt = report["ads"][0]
            self.assertEqual((len(commands), len(clicks), device.starts), (1, 1, 1))
            self.assertEqual((report["normal_returns"], report["recovered_returns"]), (0, 1))
            self.assertEqual((attempt["status"], attempt["game_return_state"]), ("returned_via_activity", "rewards"))
            self.assertTrue(attempt["reward_denied"])
            self.assertEqual(attempt["incomplete_notice_requests"], 1)
            self.assertIsNone(report["rewards_claimed"])
            self.assertIsNone(report["daily_exhausted"])
            self.assertFalse(attempt["controls"])
            self.assertFalse(any(event[0] == "back" for event in device.events))

    def test_return_command_rejects_incomplete_evidence_and_never_repeats_on_failure_or_second_ad(self):
        for mode in ("no_owner", "countdown", "compressed_timer", "ambiguous", "foreign", "changed", "stop", "late", "dialog",
                     "stays", "lost", "recreated", "second"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                task, device, commands = self.stalled_task(directory, mode)
                with self.assertRaises(InterruptedError if mode == "stop" else TimeoutError):
                    task.run()
                self.assertEqual(len(commands), int(mode in ("stays", "lost", "recreated", "second")))
                self.assertEqual(task.report["normal_returns"], 0)
                self.assertEqual(task.report["recovered_returns"], int(mode == "second"))
                self.assertEqual(device.starts, 2 if mode == "second" else 1)
                self.assertFalse(task.report["completed"])
                self.assertFalse(any(e[0] == "back" for e in device.events))

    def test_close_arriving_between_stack_reads_or_after_denied_switch_still_gets_three_checks(self):
        for mode in ("before", "after"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                task, device, commands = self.stalled_task(directory, mode)
                report = task.run()
                self.assertEqual(len(commands), int(mode == "after"))
                self.assertEqual([e["action"] for e in report["ads"][0]["controls"]], ["close"])
                self.assertEqual(report["ads"][0]["ui_state_counts"]["control"], 3)
                self.assertEqual(report["normal_returns"], int(mode == "before"))
                if mode == "after":
                    self.assertFalse(report["activity_return"]["shell_ok"])

    def test_web_probe_during_a_stall_only_records_capability_and_never_clicks(self):
        with tempfile.TemporaryDirectory() as directory:
            task, device, _ = self.setup_task(directory)
            device.ad_hierarchy = lambda: fixtures._window()
            device.ad_activity_views = lambda: activity_views(hidden=True)
            device.ad_webview_debug_available = Mock(return_value=False)
            with self.assertRaises(TimeoutError):
                task.run()
            device.ad_webview_debug_available.assert_called_once_with()
            self.assertIs(task.report["ads"][0]["webview_debug_available"], False)
            self.assertEqual(task.report["ads"][0]["controls"], [])
