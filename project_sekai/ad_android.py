"""广告播放器的系统窗口证据。只在本任务请求观看之后用于辅助判断。"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import gzip
import hashlib
from pathlib import Path
import re
from uuid import uuid4

from .ad_controls import AdControl, UNITY_WEB_DISPLAY
from .uu_game_start import GAME, GAME_ACTIVITIES, focused_app


APPLOVIN = "AppLovinFullscreenImmersiveActivity"
AD_WINDOW_SHA256 = "11aa4ece97715be0c44d5c6ff58fd9bc2c624549158641679f81d67919b097e7"
_GAME_COMPONENTS = frozenset((
    "com.sega.pjsekai/com.google.firebase.MessagingUnityPlayerActivity",
    "com.sega.pjsekai/com.unity3d.player.UnityPlayerActivity",
))
_TASK_ROW = re.compile(
    r"(?:topResumedActivity\s*=|mResumedActivity\s*[:=]|Hist\s+#(\d+):)\s*"
    r"ActivityRecord\{([0-9a-fA-F]+) u(\d+) ([\w.]+/[\w.$]+) t(\d+)\}")
_AD_NAMESPACES = (
    "com.applovin.adview.", "com.applovin.mediation.", "com.mbridge.msdk.",
    "com.bytedance.sdk.openadsdk.", "com.google.android.gms.ads.",
    "com.unity3d.services.ads.", "com.unity3d.ads.", "com.vungle.ads.", "com.ironsource.sdk.",
)
_AD_PAGE = re.compile(r"reward|fullscreen|interstitial|playable|adview|video|landingpage", re.I)
_NON_PLAYER = re.compile(r"privacy|consent|settings|debug|diagnostic|feedback|report|inspector", re.I)
_VIEW = re.compile(r"^( +)([\w.$]+)\{([^}]*)\}")
_RECT = re.compile(r"(?:^|\s)(-?\d+),(-?\d+)-(-?\d+),(-?\d+)(?=\s|$)")
_FLAGS = re.compile(r"(?:^|\s)([VIG][A-Z.]{8})(?=\s|$)")
_FULL = (0, 0, 1280, 720)


def active_window_command():
    """构造一次性完整树读取命令。未构建或文件不符时沿用系统 dump。"""
    try:
        dex = (Path(__file__).resolve().parents[1] / "resource/ad-window.dex").read_bytes()
    except OSError:
        return None
    if hashlib.sha256(dex).hexdigest() != AD_WINDOW_SHA256:
        return None
    # 沿用控制器的同一条 shell 通道，不安装服务。每次只接受本次命令成功生成的完整 XML。
    data = base64.b64encode(gzip.compress(dex, mtime=0)).decode("ascii")
    return (
        f'umask 077; d=/data/local/tmp/maapjsk_ad_{uuid4().hex}; mkdir "$d" || exit 1; '
        'trap \'rm -f "$d/window.dex" "$d/view.xml"; rmdir "$d"\' EXIT; '
        'export CLASSPATH=/system/framework/uiautomator.jar:"$d/window.dex"; '
        f'if echo {data} | base64 -d | gzip -d > "$d/window.dex" && chmod 400 "$d/window.dex" && '
        'timeout 4 app_process /system/bin AdWindowDump "$d/view.xml" >/dev/null 2>&1 && test -s "$d/view.xml"; '
        'then head -c 262145 "$d/view.xml"; else echo MAAPJSK_UI_PENDING; fi'
    )


def ad_focus(output, known):
    current = focused_app(output)
    package, name = current
    if package != GAME or name in known or name in GAME_ACTIVITIES:
        return current
    # 有些 SDK 在升级后更换了 Activity 名称。只接受焦点行里的完整 SDK 命名空间，不能靠 Ad 子串。
    match = re.search(r"\bmCurrentFocus=[^\r\n]*?\bcom\.sega\.pjsekai/([\w.$]+)", output)
    # 实测 Unity Ads 的全屏网页类没有 Activity 后缀。只对完整类名例外，避免接管其他网页。
    if match and match[1] == UNITY_WEB_DISPLAY:
        return GAME, "sdk:" + UNITY_WEB_DISPLAY
    if (match and match[1].startswith(_AD_NAMESPACES) and name.endswith("Activity")
            and _AD_PAGE.search(name) and not _NON_PLAYER.search(match[1])):
        return GAME, "sdk:" + match[1]
    return current


@dataclass(frozen=True)
class Activity:
    token: str
    user: str
    component: str
    task: str


def task_pair(output, owner=None, player=None, *, restored=None):
    """只接受原游戏位于栈底、至多有一个已知广告 Activity 在它上方的任务。"""
    if not isinstance(output, str) or not output or len(output) > 262144:
        return None
    resumed, history = set(), []
    for line in output.splitlines():
        if not re.search(r"topResumedActivity\s*=|mResumedActivity\s*[:=]|Hist\s+#\d+:", line):
            continue
        match = _TASK_ROW.search(line)
        if not match:
            # 不能跳过带有额外状态的栈记录，否则可能漏掉正处于销毁或切换中的页面。
            return None
        entry = Activity(*match.groups()[1:])
        if match[1] is None:
            resumed.add(entry)
        else:
            history.append((int(match[1]), entry))
    if len(resumed) != 1:
        return None
    top = resumed.pop()
    stack = [(level, item) for level, item in history if item.task == top.task]
    if (top.user != "0" or not stack or stack[0][1] != top
            or any(item.user != top.user for _, item in stack)):
        return None
    if restored is not None:
        # 调回前台后，旧广告可能已经退出，也可能留在原实例之下。不能把同名的新游戏实例视为恢复。
        return owner if top == owner and stack in ([(0, owner)], [(1, owner), (0, restored)]) else None
    main = stack[-1][1]
    if main.component not in _GAME_COMPONENTS or (owner is not None and owner != main):
        return None
    if player is None:
        return main if stack == [(0, main)] else None
    if (owner is None or stack != [(1, top), (0, main)] or main.token == top.token
            or not top.component.startswith(GAME + "/")):
        return None
    name = top.component.split("/", 1)[1]
    expected = "sdk:" + name if player.startswith("sdk:") else name.rsplit(".", 1)[-1]
    if expected != player:
        return None
    return top


def return_command(owner):
    # 只使用已验证的固定组件名，禁止把设备返回的任意字符串拼进 shell。既不强停也不清空任务栈。
    if not isinstance(owner, Activity) or owner.component not in _GAME_COMPONENTS or owner.user != "0":
        raise ValueError("未核实日服主窗口")
    return "am start --user 0 --activity-reorder-to-front --activity-single-top -n " + owner.component


@dataclass(frozen=True)
class NativeLayer:
    kind: str
    control: AdControl | None = None


def read_native_layer(output, activity):
    """按实际 Android View 树判断原生按钮或 WebView。绝不把隐藏的原生占位当成网页按钮。"""
    if activity != APPLOVIN or not isinstance(output, str) or len(output) > 524288:
        return None
    sections = re.split(r"(?m)^ *ACTIVITY +", output)
    selected = [s for s in sections[1:] if s.startswith(GAME + "/") and s.split()[0].split(".")[-1] == activity]
    if len(selected) != 1 or selected[0].count("View Hierarchy:") != 1:
        return None
    views = []
    for line in selected[0].split("View Hierarchy:", 1)[1].splitlines():
        match = _VIEW.match(line)
        if not match:
            if views and line.strip() and len(line) - len(line.lstrip()) <= 6:
                break
            continue
        fields = match[3]
        flag, rect = _FLAGS.search(fields), _RECT.search(fields)
        views.append((len(match[1]), match[2], flag[1] if flag else "",
                      tuple(map(int, rect.groups())) if rect else None, "android:id/content" in fields.split()))
        if len(views) > 64:
            return None
    roots = [i for i, view in enumerate(views) if view[4]]
    if len(roots) != 1:
        return None
    index = roots[0]
    if index not in (1, 2) or len(views) != index + 6:
        return None
    content, host, ad, web, button, icon = views[index:]
    depth = content[0]
    if (views[0][:4] != (depth - 2, "android.widget.LinearLayout", "V.E......", _FULL)
            or index == 2 and views[1][:4] != (depth, "android.view.ViewStub", "G.E......", (0, 0, 0, 0))
            or content[1:4] != ("android.widget.FrameLayout", "V.E......", _FULL)
            or host[:4] != (depth + 2, "android.widget.FrameLayout", "V.E......", _FULL)
            or ad[:4] != (depth + 4, "AppLovinAdView", "", None)
            or web[:4] != (depth + 6, "com.applovin.impl.adview.b", "VFED..CL.", _FULL)
            or button[:2] != (depth + 4, "com.applovin.impl.adview.g")
            or icon[:3] != (depth + 6, "com.applovin.impl.adview.i", "V.ED.....")):
        return None
    if button[2] == "GFE...C.." and button[3] == icon[3] == (0, 0, 0, 0):
        return NativeLayer("web")
    if button[2] != "VFE...C.." or button[3] is None:
        return None
    # View 树的边界相对父控件。仅全屏、原点未偏移的固定父链允许直接使用按钮坐标。
    left, top, right, bottom = button[3]
    size = right - left
    if not (36 <= size == bottom - top <= 46 and 50 <= 1280 - right <= 76 and 18 <= top <= 42
            and icon[3] == (0, 0, size, size)):
        return None
    return NativeLayer("native", AdControl.centered("close", "applovin_native_close", button[3]))
