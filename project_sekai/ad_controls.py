from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from xml.etree import ElementTree

from .uu_game_start import GAME


UNITY_WEB_DISPLAY = "com.unity3d.ads.adplayer.FullScreenWebViewDisplay"


# 仅接受完整的操作语义。倒计时、广告正文、反馈、隐私和商店按钮不能靠部分匹配成为关闭键。
_LABELS = {
    "閉じる": "close", "広告を閉じる": "close", "关闭": "close", "关闭广告": "close",
    "關閉": "close", "關閉廣告": "close", "close": "close", "closead": "close",
    "closebutton": "close", "interstitialclosebutton": "close", "dismissad": "close",
    "スキップ": "skip", "広告をスキップ": "skip", "skip": "skip", "skipad": "skip",
    "skipads": "skip", "skipvideo": "skip", "跳过": "skip", "跳过广告": "skip", "略過": "skip",
}
_IDS = {
    "ad_close": "close", "close_ad": "close", "close_button": "close", "btn_close": "close",
    "ad_skip": "skip", "skip_ad": "skip", "skip_button": "skip", "btn_skip": "skip",
}
_MBRIDGE = {
    "m-playable-skip": "skip", "m-playable-close": "close",
    "mbridge_iv_close": "close", "mbridge_windwv_close": "close",
    "mbridge_rl_playing_close": "close", "mbridge_interstitial_iv_close": "close",
}
_UNSAFE_ID = re.compile(r"install|download|privacy|feedback|report|purchase|store|gamecanvas|landing|cta|open_app")
_BOUNDS = re.compile(r"\[(\d{1,4}),(\d{1,4})\]\[(\d{1,4}),(\d{1,4})\]")
_COUNTDOWN = re.compile(
    r"(?:\d{1,3}(?:s|secs?|seconds?|秒.*)|(?:skip(?:adin|in)|あと|残り)\d{1,3}(?:s|秒.*)?|\d:[0-5]\d)")
_SCREENS = {(0, 0, 1280, 720), (0, 0, 720, 1280)}
_MARGIN = (1210, 16, 1258, 64)
_LAYOUT_CLASSES = frozenset((
    "android.view.View", "android.webkit.WebView", "android.widget.FrameLayout",
    "android.widget.LinearLayout", "android.widget.RelativeLayout", "android.widget.TextView",
    "android.widget.Button", "android.widget.Image", "android.widget.ImageView", "android.widget.VideoView",
    "android.widget.ProgressBar",
))
_LAYOUT_ROLES = frozenset((
    "android:id/content", "root", "image", "endcard", "ad_video", "adFrame", "playable", "card", "endVideo",
))


@dataclass(frozen=True)
class AdControl:
    kind: str
    x: int
    y: int
    source: str
    bounds: tuple[int, int, int, int]

    @classmethod
    def centered(cls, kind, source, bounds):
        left, top, right, bottom = bounds
        return cls(kind, (left+right)//2, (top+bottom)//2, source, bounds)

    def agrees(self, other):
        return (other is not None and self.kind == other.kind and self.source == other.source
                and all(abs(a-b) <= 3 for a, b in zip(self.bounds, other.bounds)))


@dataclass(frozen=True)
class AdWindow:
    status: str
    size: tuple[int, int] | None = None
    control: AdControl | None = None
    tiktok_layout: tuple | None = None
    timer: bool = False
    reveal: AdControl | None = None
    unmatched_layout: tuple = ()


def _text(value):
    return "".join(unicodedata.normalize("NFKC", value).casefold().split())


def _bounds(node):
    m = _BOUNDS.fullmatch(node.get("bounds", ""))
    return tuple(map(int, m.groups())) if m else None


def _visible(node):
    return (node.get("package") == GAME
            and all(node.get(key) != "false" for key in ("displayed", "visible-to-user", "visible")))


def _labels(node):
    return {_text(node.get(key, "")) for key in ("text", "content-desc")} - {""}


def _layout_sample(root):
    # 仅记录控件关系和几何，禁止把网页文案、任意类名、资源 ID、外部窗口或原始 XML 带入报告。
    if any(n.get("package") != GAME for n in root.iter("node")):
        return ()
    rows = []
    pending = [(root, -1)]
    while pending and len(rows) < 80:
        node, parent = pending.pop()
        kind, role = node.get("class"), node.get("resource-id")
        flags = "".join(key for key, present in (
            ("v", _visible(node)), ("e", node.get("enabled") == "true"), ("c", node.get("clickable") == "true"),
            ("f", node.get("focusable") == "true"), ("t", bool(node.get("text") or node.get("content-desc"))),
        ) if present)
        index = len(rows)
        rows.append((parent, kind.rsplit(".", 1)[1] if kind in _LAYOUT_CLASSES else "other",
                     role if role in _LAYOUT_ROLES else "other" if role else "", _bounds(node), flags))
        pending.extend((child, index) for child in reversed(node) if child.tag == "node")
    return tuple(rows)


def _corner(box, width):
    left, top, right, bottom = box
    return (16 <= right-left <= 224 and 16 <= bottom-top <= 100 and bottom <= 150
            and min(left, width-right) <= 120)


def _inmobi_layer(root, screen, button, box):
    # 浮层与下方的结束页共用同一个关闭键。只按按钮所在卡片的直接同级面板区分，
    # 广告正文、动画或其他节点数量的变化都不能使已点击的关闭键重新生效。
    parents = {child: parent for parent in root.iter("node") for child in parent}
    frame = parents.get(button)
    card = parents.get(frame)
    stack = parents.get(card)

    def view(node, clickable, bounds):
        return (node is not None and node.get("class") == "android.view.View" and _visible(node)
                and node.get("enabled") == "true" and node.get("clickable") == clickable and _bounds(node) == bounds)

    unknown = "inmobi_icon_close"
    if (not view(frame, "false", box) or len(frame) != 1 or not view(card, "false", screen)
            or len(card) != 2 or card[0] is not frame or not view(card[1], "true", screen)
            or not view(stack, "false", screen) or len(stack) not in (2, 3) or stack[0] is not card):
        return unknown
    badge = _bounds(stack[-1])
    if (not badge or not view(stack[-1], "false", badge) or not (0 <= badge[0] < badge[2] <= 90
            and screen[3] - 100 <= badge[1] < badge[3] <= screen[3])):
        return unknown
    if len(stack) == 2:
        return "inmobi_card_close"
    cover = stack[1]
    if view(cover, "true", screen) and len(cover) == 1:
        sheet = _bounds(cover[0])
        if sheet and view(cover[0], "true", sheet):
            # 面板从屏高的五分之一处延伸到底。竖屏铺满宽度，横屏版居中，两侧各留八分之一。
            width, height = screen[2:]
            left, top, right, bottom = sheet
            centered = (width > height and abs(left - width // 8) <= 3
                        and abs(right - (width - width // 8)) <= 3)
            if (bottom == height and top > box[3] and abs(top - height // 5) <= 3
                    and ((left, right) == (0, width) or centered)):
                return "inmobi_close"
    return unknown


def _inmobi_close(button, box, root, screen):
    # InMobi 把 Close 标在图标上，点击事件在外侧两层。只穿过同尺寸的空容器。
    if (button.get("class") != "android.view.View" or _labels(button) or len(button) != 1
            or button.get("long-clickable") == "true"):
        return None
    wrapper = button[0]
    if not _plain_view(wrapper) or _bounds(wrapper) != box or len(wrapper) != 1:
        return None
    image = wrapper[0]
    if (image.get("class") != "android.widget.Image" or image.get("resource-id") != "closeBtnImg"
            or len(image) or _labels(image) != {"close"} or any(
                not _visible(n) or n.get("enabled") != "true" or n.get("clickable") != "false"
                or n.get("long-clickable") == "true" for n in (wrapper, image))):
        return None
    inner = _bounds(image)
    if not inner or not (box[0] <= inner[0] < inner[2] <= box[2] and box[1] <= inner[1] < inner[3] <= box[3]):
        return None
    return AdControl.centered("close", _inmobi_layer(root, screen, button, box), box)


def _button(node, box, activity, labels, rid, root, screen):
    if node.get("clickable") != "true" or _UNSAFE_ID.search(rid):
        return None
    if activity == "InMobiAdActivity":
        if node.get("resource-id") == "ecCloseBtn":
            return _inmobi_close(node, box, root, screen)
        if node.get("resource-id") == "closeBtnImg":
            return None
    # 部分原生按钮的文字在唯一的子标签上。仅允许完整包在小按钮内的标签，不向上查找任意可点击祖先。
    if len(node):
        child = node[0]
        inner = _bounds(child)
        if (len(node) != 1 or len(child) or not _visible(child) or child.get("enabled") != "true"
                or child.get("clickable") != "false" or _UNSAFE_ID.search(child.get("resource-id", "").lower())
                or not inner or not (box[0] <= inner[0] < inner[2] <= box[2]
                                     and box[1] <= inner[1] < inner[3] <= box[3])):
            return None
        labels = labels | _labels(child)
    action = _IDS.get(rid)
    if activity in ("MBRewardVideoActivity", "MBCommonActivity"):
        action = _MBRIDGE.get(rid, action)
    if labels:
        kinds = {_LABELS.get(label) for label in labels}
        if len(kinds) != 1 or None in kinds or (action and action not in kinds):
            return None
        if not action:
            action = kinds.pop()
            rid = "label"
    if not action:
        return None
    return AdControl.centered(action, rid, box)


def _plain_view(node):
    return node.get("class") == "android.view.View" and not _labels(node) and not node.get("resource-id")


def _applovin_corner(outer, stage):
    # 网页把图标包在三层无文字的 View 中。只有中间一层接收点击，图标本身常常只有 15 像素。
    if len(outer) != 1 or len(outer[0]) != 1 or len(outer[0][0]) != 1:
        return None
    button, inset, icon = outer[0], outer[0][0], outer[0][0][0]
    if (not all(_plain_view(n) for n in (outer, button, inset))
            or icon.get("class") != "android.widget.Image" or len(icon) or _labels(icon)
            or icon.get("resource-id") or button.get("long-clickable") == "true"):
        return None
    box = _bounds(button)
    if not box or box != _bounds(outer):
        return None
    x, y, right, bottom = box
    left_side = stage in ("end_card", "playable")
    edge = x if left_side else 1280-right
    if not (0 <= edge <= 36 and 0 <= y <= 36):
        return None
    # 双栏页外框上沿可能被 WebView 裁去几像素。内框和图标必须仍在触摸区中央。
    clipped = stage == "split" and y == 0 and right-x > bottom-y
    if stage == "split":
        if not (58 <= right-x <= 66 and 0 <= (right-x)-(bottom-y) <= (6 if clipped else 0)):
            return None
        inner_size = (42, 48)
    elif not 42 <= right-x == bottom-y <= 60:
        return None
    else:
        inner_size = (30, 42) if left_side else (42, 60)
    inner, mark = _bounds(inset), _bounds(icon)
    if not inner or not mark or (stage == "close" and inner != box):
        return None
    # 顶部裁切时 WebView 报告的内框可高出 3 像素，图标本身按内框居中，四舍五入最多相差 1 像素。
    for (left, top, end, down), low, high, delta in ((inner, *inner_size, 3), (mark, 12, 21, 1)):
        if not (x <= left < end <= right and y <= top < down <= bottom
                and low <= end-left <= down-top <= high and down-top-(end-left) <= (delta if clipped else 0)
                and abs(left+end-x-right) <= 4
                and abs(top+down-y-bottom) <= 4):
            return None
        if clipped:
            x, y, right, bottom = inner
    return AdControl.centered("close" if stage == "close" else "advance", "applovin_web_" + stage, box)


def _applovin_privacy(privacy):
    if (len(privacy) != 1 or len(privacy[0]) != 1 or not _plain_view(privacy) or not _plain_view(privacy[0])
            or privacy[0][0].get("class") != "android.widget.Image"):
        return False
    small = _bounds(privacy)
    return (small is not None and small == _bounds(privacy[0]) == _bounds(privacy[0][0])
            and small[0] == 0 and small[3] == 720 and 18 <= small[2] == 720-small[1] <= 32)


def _applovin_preview_strip(strip, first):
    # WebView 会把轮播图的其他页也标成可点，末尾未显示的项为零面积。只接受同一横排连续铺满的预览。
    if not (3 <= len(strip) <= 12 and _plain_view(strip) and first[1] >= 66 and first[3] <= 540):
        return False
    region = _bounds(strip)
    if not region or not (region[0] == 0 and 0 < region[1] <= first[1] and region[2:] == first[2:]):
        return False
    edge = 0
    for item in strip:
        box = _bounds(item)
        if (item.get("class") != "android.widget.TextView" or len(item) or _labels(item)
                or item.get("resource-id") or not box):
            return False
        if edge == 1280:
            if box != (0, 0, 0, 0):
                return False
            continue
        left, top, right, bottom = box
        if not (edge-4 <= left <= edge and top == first[1] and bottom == first[3]
                and right == min(left+first[2], 1280)):
            return False
        edge = right
    return edge == 1280


def _applovin_split_links(page, screen, *, system_web):
    # 双栏介绍页可能留在最终弹层下方，左侧预览和右下推广仍标为可点。两处都只用于验证布局。
    if (len(page) != 1 or len(page[0]) != 2 or not _plain_view(page) or not _plain_view(page[0])
            or _bounds(page) != screen or _bounds(page[0]) != screen):
        return None
    content, footer = page[0]
    if len(footer) != 1 or _bounds(content) != screen:
        return None
    action = footer[0]
    if action.get("class") != "android.widget.TextView" or not _labels(action):
        return None
    if system_web:
        # 系统另行确认独立网页层后，正文可换行或插入装饰。可点预览和推广入口仍须逐个对应。
        links = [n for n in content.iter() if n.get("clickable") == "true"]
        if not links or not any(n.get("class") == "android.widget.TextView" and _labels(n)
                                for n in content.iter() if n.get("clickable") == "false"):
            return None
        strip = next((n for n in content.iter() if list(n) == links), None)
        if strip is None:
            return None
    else:
        if (len(content) < 4 or len(content[0]) != 2 or len(content[1]) != 1 or not len(content[1][0])
                or any(n.get("class") != "android.widget.TextView" or not _labels(n)
                       for n in (*content[0], *content[2:]))):
            return None
        strip = content[1][0]
    preview = strip[0]
    if preview.get("class") != "android.widget.TextView" or len(preview) or _labels(preview):
        return None
    left, right = _bounds(preview), _bounds(action)
    if (not left or not right or not (left[0] == 0 and 66 <= left[1] < left[3] <= 540
            and 420 <= left[2] <= 650 and left[3]-left[1] >= 300
            and left[2] <= right[0] < right[2] <= 1280 and right[2]-right[0] >= 400
            and 540 <= right[1] < right[3] <= 720)):
        return None
    if len(strip) > 1 and not _applovin_preview_strip(strip, left):
        return None
    return {*strip, action}


def _applovin_playable_link(page, screen):
    # 试玩结束页的 card 是整屏推广入口。只用它和 endVideo 证明页面身份，不向执行层交付整屏入口。
    if (page.get("resource-id") != "playable" or len(page) != 1 or len(page[0]) != 1
            or len(page[0][0]) != 1 or len(page[0][0][0]) != 1):
        return None
    inner, wrapper = page[0], page[0][0]
    card, video = wrapper[0], wrapper[0][0]
    if (card.get("resource-id") != "card" or video.get("resource-id") != "endVideo" or len(video)
            or inner.get("resource-id") or not _plain_view(wrapper)
            or not all(n.get("class") == "android.view.View" and _bounds(n) == screen
                       for n in (page, inner, wrapper, card, video))):
        return None
    return card


def _applovin_empty_footer(parents, panel, screen):
    wrapper = parents.get(panel)
    layer = parents.get(wrapper)
    if (wrapper is None or layer is None or len(wrapper) != 1 or len(layer) != 2 or layer[0] is not wrapper
            or not all(_plain_view(n) and _bounds(n) == screen for n in (wrapper, layer, panel))):
        return False
    placeholder = layer[1]
    return (placeholder.get("class") == "android.widget.TextView" and not len(placeholder)
            and _bounds(placeholder) == (0, 0, 0, 0) and not _labels(placeholder) and not placeholder.get("resource-id"))


def _applovin_intermediate(body, parents, clickable, screen, *, system_web):
    panels = [n for n in body if len(n) == 3 and _plain_view(n) and _bounds(n) == screen
              and _applovin_privacy(n[2])]
    if len(panels) != 1:
        return None
    page, outer, privacy = panels[0]
    # 原视频和后续试玩都可能在同一位置显示图标。以实际页面区分操作来源，各自只允许推进一次。
    if page.get("resource-id") == "playable":
        card = _applovin_playable_link(page, screen)
        if (card is None or not _applovin_empty_footer(parents, panels[0], screen)
                or len(outer) != 1 or clickable != {card, outer[0], privacy[0]}):
            return None
        return _applovin_corner(outer, "playable")
    links = _applovin_split_links(page, screen, system_web=system_web)
    if not links or len(outer) != 1 or clickable != links | {outer[0], privacy[0]}:
        return None
    return _applovin_corner(outer, "split")


def _applovin_web_end_card(root, screen, *, system_web):
    """只认已验证的 AppLovin 网页结构。每一层仍需独立确认，不能按先后顺序猜位置。"""
    if screen != (0, 0, 1280, 720):
        return None
    nodes = list(root.iter("node"))
    if any(not _visible(n) or n.get("enabled") != "true" for n in nodes):
        return None
    roots = [n for n in nodes if n.get("resource-id") == "root" and _bounds(n) == screen]
    if len(roots) != 1 or not any(
            n.get("class") == "android.webkit.WebView" and _bounds(n) == screen
            and roots[0] in n.iter("node") for n in nodes):
        return None
    body = list(roots[0].iter("node"))
    parents = {child: n for n in body for child in n}
    images = [n for n in body if n.get("resource-id") == "image" and n.get("class") == "android.widget.Image"]
    actions = [n for n in body if n.get("class") == "android.widget.Button"]
    clickable = {n for n in nodes if n.get("clickable") == "true"}
    endcards = [n for n in body if n.get("resource-id") == "endcard"]
    if any(n.get("resource-id", "").rsplit("/", 1)[-1].lower() == "ad_video" for n in nodes):
        return None
    if not images and not actions and not endcards:
        return _applovin_intermediate(body, parents, clickable, screen, system_web=system_web)
    if len(images) > 1 or len(actions) > 1 or len(endcards) > 1:
        return None
    background = parents.get(images[0]) if images else None
    if images and (background is None or not _plain_view(background) or len(background) != 1
                   or _bounds(background) != screen or _bounds(images[0]) != screen):
        return None
    if not actions:
        if background is None or endcards:
            return None
        return _applovin_first(parents, background, clickable, screen)
    action = actions[0]
    container = parents.get(action)
    area = _bounds(action)
    if not area or not _labels(action) or container is None or len(container) != 1 or _bounds(container) != area:
        return None
    ax, ay, ar, ab = area
    if not (400 <= ay < ab <= 720 and 180 <= ar-ax <= 720 and abs(ax+ar-1280) <= 48):
        return None
    expected = {container, action}
    if endcards:
        # 最后一层必须位于已确认的背景之上。只有背景保留，之前那一层的角标和推进键都应消失。
        panel = parents.get(endcards[0])
        stack = parents.get(panel)
        if (stack is None or len(stack) != 2 or stack[1] is not panel or _bounds(stack) != screen
                or _bounds(stack[0]) != screen or len(stack[0]) != 1):
            return None
        if background is None:
            links = _applovin_split_links(stack[0][0], screen, system_web=system_web)
            if not links:
                return None
            expected.update(links)
        elif stack[0][0] is background:
            expected.add(background)
        else:
            return None
        return _applovin_final(panel, clickable, expected, container, screen)

    if ay < 560 or background is None:
        return None
    return _applovin_first(parents, background, clickable, screen, expected)


def web_overlay_control(xml):
    """仅在系统另行确认网页层后沿用相同的遮挡、倒计时和操作区域检查。"""
    window = read_window(xml, "AppLovinFullscreenImmersiveActivity", system_web=True)
    if window.control and window.control.source.startswith("applovin_web_"):
        return window.control
    return None


def _applovin_first(parents, background, clickable, screen, promotion=None):
    card = parents.get(background)
    if card is None or _bounds(card) != screen or len(card) != 3 or card[0] is not background:
        return None
    # 一种结束页用空文字节点替换了底部推广区。缺少推广按钮时必须确认替换后的层级，不能仅凭角落图标。
    if promotion is None:
        if not _applovin_empty_footer(parents, card, screen):
            return None
        promotion = set()
    elif not promotion.isdisjoint(card.iter("node")):
        return None
    privacy, outer = card[1], card[2]
    if not _applovin_privacy(privacy) or len(outer) != 1 or clickable != promotion | {background, privacy[0], outer[0]}:
        return None
    return _applovin_corner(outer, "end_card")


def _applovin_final(panel, clickable, expected, container, screen):
    # endcard 容器会先出现，数秒后才多出右上角按钮。中心应用图标、安装和底部评价区都不能代替它。
    if _bounds(panel) != screen or len(panel) not in (3, 4):
        return None
    endcard = panel[0]
    if (endcard.get("resource-id") != "endcard" or _bounds(endcard) != screen
            or len(endcard) != 1 or _bounds(endcard[0]) != screen or len(endcard[0]) != 1):
        return None
    content = endcard[0][0]
    if (len(content) != 4 or content[3] is not container or len(content[0]) != 1
            or content[0][0].get("class") != "android.widget.Image"
            or any(n.get("class") != "android.widget.TextView" for n in content[1:3])):
        return None
    outer, privacy = panel[1], panel[-1]
    if len(outer) != 1 or len(privacy) != 1:
        return None
    badge = _bounds(privacy[0])
    if not badge or not (0 <= badge[0] < badge[2] <= 66 and 650 <= badge[1] < badge[3] <= 720):
        return None
    expected = expected | {endcard[0], content[0], outer[0], privacy[0]}
    if len(panel) == 4:
        feedback = panel[2]
        if len(feedback) != 2:
            return None
        for n in feedback:
            box = _bounds(n)
            if not box or not (240 <= box[0] < box[2] <= 1040 and 420 <= box[1] < box[3] <= 720):
                return None
            expected.add(n)
    if clickable != expected:
        return None
    return _applovin_corner(outer, "close")


def _applovin_native(root, screen, *, compressed, video_seen):
    # 原生关闭层是播放器和网页的兄弟节点。网页里的 adFrame 整屏可点，永远不能当作关闭键。
    if screen != (0, 0, 1280, 720):
        return None
    nodes = list(root.iter("node"))
    if any(not _visible(n) or n.get("enabled") != "true" for n in nodes):
        return None
    areas = [n for n in nodes if n.get("resource-id") == "android:id/content"]
    if len(areas) != 1 or len(areas[0]) != 1:
        return None
    host = areas[0][0]
    if (host.get("class") != "android.widget.FrameLayout" or len(host) not in (2, 3)
            or len(host[0]) != 1 or len(host[0][0]) != 1 or len(host[0][0][0]) != 1):
        return None
    layer = host[0]
    web, document, link = layer[0], layer[0][0], layer[0][0][0]
    if (layer.get("class") != "android.widget.RelativeLayout"
            or not all(v.get("class") == "android.webkit.WebView" for v in (web, document))
            or not all(_bounds(v) == screen for v in (areas[0], host, layer, web, document, link))):
        return None
    clickable = {n for n in nodes if n.get("clickable") == "true"}
    if link.get("class") != "android.widget.TextView" or link.get("resource-id") != "adFrame" or len(link):
        # 多层网页只提供视频播放证据，结束后必须由系统原生视图另行确认关闭键。
        if (len(host) != 3 or compressed or not _plain_view(link) or len(link) != 2
                or link[1].get("class") != "android.widget.TextView" or _bounds(link[1]) != screen
                or len(clickable) != 1):
            return None
        target = next(iter(clickable))
        if (target not in link[0].iter("node") or target.get("class") != "android.view.View"
                or _bounds(target) != screen or not any(n.get("class") == "android.widget.Image"
                                                      and _bounds(n) == screen for n in target)):
            return None
        link = target
    if len(host) == 3:
        if (clickable == {link} and _plain_view(host[1]) and _bounds(host[1]) == screen and not len(host[1])
                and host[2].get("class") == "android.widget.VideoView" and _bounds(host[2]) == screen):
            return AdWindow("native_video", screen[2:])
        return None
    button = host[1]
    if (clickable != {link, button} or len(button) != 1 or len(button[0])
            or button.get("class") != "android.widget.FrameLayout" or not _plain_view(button[0])
            or button.get("resource-id") or _labels(button) or button.get("focusable") != "true"
            or button.get("long-clickable") == "true" or button[0].get("focusable") == "true"):
        return None
    box = _bounds(button)
    if not box or box != _bounds(button[0]):
        return None
    left, top, right, bottom = box
    if not (36 <= right-left == bottom-top <= 46 and 50 <= 1280-right <= 76 and 18 <= top <= 42):
        return None
    # 没有确认本条原生视频消失时，同形状的小按钮也不能单独授权点击。
    if compressed:
        return AdWindow("requires_full_tree", screen[2:])
    if not video_seen:
        return AdWindow("unverified_native", screen[2:])
    return AdWindow("control", screen[2:], AdControl.centered("close", "applovin_native_close", box))


def _unity_store(root, screen):
    """仅处理实测的 Unity Ads 结束页。商店入口只用于触发返回后的换键，不是通用跳过键。"""
    if screen != (0, 0, 1280, 720):
        return None
    nodes = list(root.iter())
    if any(n.tag != "node" or not _visible(n) or n.get("enabled") != "true" for n in nodes):
        return None
    areas = [n for n in nodes if n.get("resource-id") == "android:id/content"]
    if len(areas) != 1 or len(areas[0]) != 1 or len(areas[0][0]) != 1 or len(areas[0][0][0]) != 1:
        return None
    web, document, page = areas[0][0], areas[0][0][0], areas[0][0][0][0]
    if (any(n.get("class") != "android.webkit.WebView" for n in (web, document))
            or page.get("resource-id") != "root" or len(page) != 2 or len(page[0]) != 2):
        return None
    panel, body = page[0]
    if (not all(_bounds(n) == screen for n in (root, areas[0], web, document, page, page[0], panel, body))
            or not _plain_view(panel) or len(panel) != 3):
        return None
    privacy, wrapper, progress = panel
    if (not _plain_view(wrapper) or len(wrapper) != 1 or progress.get("class") != "android.widget.ProgressBar"
            or _bounds(progress) != (0, 711, 1280, 720) or _labels(progress) != {"100"}):
        return None
    button = wrapper[0]
    if (any(n.get("class") != "android.widget.Button" or len(n) or n.get("focusable") != "true"
            or n.get("long-clickable") == "true" or n.get("resource-id") for n in (privacy, button))
            or _labels(privacy) != {"privacy"} or _bounds(privacy) != (6, 666, 54, 714)
            or _labels(button) != {"打开商店"} or _text(button.get("text", "")) != "打开商店"):
        return None
    # 全屏推广图、根画布和隐私按钮均不得接收输入。按钮须独立嵌在左上角小容器内。
    images = [n for n in body.iter() if n.get("class") == "android.widget.Image" and _bounds(n) == screen]
    if len(images) != 1 or {n for n in nodes if n.get("clickable") == "true"} != {page, images[0], privacy, button}:
        return None
    outer, box = _bounds(wrapper), _bounds(button)
    if not outer or not box or not (12 <= outer[0] <= box[0] <= 60 and 30 <= outer[1] <= box[1] <= 46
            and 90 <= box[2] - box[0] <= 160 and 36 <= box[3] - box[1] <= 54
            and box[2] <= outer[2] <= 220 and box[3] <= outer[3] <= 100):
        return None
    return AdControl.centered("store", "unity_web_store", box)


def read_window(xml, activity, *, compressed=False, native_video_seen=False, system_web=False):
    """只解析日服前台的短界面树，返回有限的操作语义，不保存广告文字或原始 XML。"""
    unavailable = AdWindow("unavailable")
    if (not isinstance(xml, str) or not xml or len(xml) > 262144 or "<!" in xml):
        return unavailable
    try:
        tree = ElementTree.fromstring(xml.strip())
    except (ElementTree.ParseError, ValueError, LookupError):
        return unavailable
    if (tree.tag != "hierarchy" or len(tree) != 1 or tree[0].tag != "node"
            or not _visible(tree[0]) or tree[0].get("enabled") != "true"):
        return unavailable
    screen = _bounds(tree[0])
    if screen not in _SCREENS:
        return unavailable
    width, height = screen[2:]
    buttons = []
    timer = occupied = app_video = False
    brands, videos, downloads = set(), set(), set()
    pending = [(tree[0], True)]
    # WebView 可能同时暴露全屏画布、隐私角标和真正的跳过控件。禁用的计时层仍可能遮挡可点击区。
    while pending:
        node, parent_enabled = pending.pop()
        if node.tag != "node" or not _visible(node):
            continue
        enabled = parent_enabled and node.get("enabled") == "true"
        pending.extend((child, enabled) for child in node)
        box = _bounds(node)
        if not box:
            continue
        x, y, right, bottom = box
        if not (0 <= x < right <= width and 0 <= y < bottom <= height):
            continue
        rid = node.get("resource-id", "").rsplit("/", 1)[-1].lower()
        labels = _labels(node)
        if enabled and rid == "ad_video" and box == screen:
            app_video = True
        if (activity == "sdk:" + UNITY_WEB_DISPLAY and node.get("class") == "android.widget.ProgressBar"
                and box == (0, 711, 1280, 720) and labels != {"100"}):
            app_video = True
        if enabled and _corner(box, width):
            control = _button(node, box, activity, labels, rid, tree[0], screen)
            if control and control not in buttons:
                buttons.append(control)
        if any(_COUNTDOWN.fullmatch(s) or (s.isdecimal() and ("countdown" in rid or "timer" in rid))
               for s in labels):
            timer = True
        # 轻点只适用于已确认的双栏 TikTok 结束页。位置由界面树给出，不能穿过广告主体或任意可点容器。
        if width == 1280:
            if enabled and x >= 600 and labels & {"tiktok", "tiktoklite", "抖音"}:
                brands.add(box)
            if enabled and x >= 600 and y >= 300 and labels & {
                    "今すぐダウンロード", "ダウンロード", "download", "install", "インストール", "立即下载"}:
                downloads.add(box)
            if (enabled and right <= 665 and bottom-y >= 460 and right-x >= 250
                    and node.get("class") in {"android.view.SurfaceView", "android.view.TextureView",
                                              "android.widget.VideoView", "android.webkit.WebView"}):
                videos.add(box)
            if x < _MARGIN[2] and right > _MARGIN[0] and y < _MARGIN[3] and bottom > _MARGIN[1]:
                occupied |= node.get("clickable") == "true" or bool(labels) or len(node) == 0
    size = width, height
    layout = None
    if len(brands) == len(videos) == len(downloads) == 1:
        brand, video, download = brands.pop(), videos.pop(), downloads.pop()
        if video[2] <= min(brand[0], download[0]) and brand[3] <= download[1]:
            layout = brand, video, download
    if timer:
        return AdWindow("countdown", size, tiktok_layout=layout, timer=True)
    if len(buttons) > 1:
        return AdWindow("ambiguous", size)
    if buttons:
        if compressed and buttons[0].source.startswith("inmobi_"):
            return AdWindow("requires_full_tree", size)
        return AdWindow("control", size, buttons[0])
    if activity == "sdk:" + UNITY_WEB_DISPLAY:
        if app_video:
            return AdWindow("video", size)
        control = _unity_store(tree[0], screen)
        if control:
            return AdWindow("requires_full_tree", size) if compressed else AdWindow("control", size, control)
    if activity == "AppLovinFullscreenImmersiveActivity":
        native = _applovin_native(tree[0], screen, compressed=compressed, video_seen=native_video_seen)
        if native:
            return native
        control = _applovin_web_end_card(tree[0], screen, system_web=system_web)
        if control:
            # 压缩树缺少部分父子关系，不能授权无文字控件操作。
            return AdWindow("control", size, control) if not compressed else AdWindow("requires_full_tree", size)
        if app_video:
            return AdWindow("video", size)
    reveal = AdControl.centered("reveal", "tiktok_margin", _MARGIN) if layout and not occupied else None
    supported_web = activity in ("AppLovinFullscreenImmersiveActivity", "sdk:" + UNITY_WEB_DISPLAY)
    sample = _layout_sample(tree[0]) if not compressed and supported_web else ()
    return AdWindow("waiting", size, tiktok_layout=layout, reveal=reveal, unmatched_layout=sample)
