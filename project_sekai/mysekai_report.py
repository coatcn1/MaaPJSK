from __future__ import annotations

from collections import Counter
from html import escape

from .chart_catalog import _write_atomic
from .diagnostics import enabled
from .mysekai_atlas import OVERHEAD
from .mysekai_footprint import PLAYER_AREA, VIEW_STRIPS, route_visibility
from .mysekai_pages import SITES


MATERIAL_NAMES = {
    "花びら": "花瓣", "ピンクメモリア": "粉色记忆素材",
    "雷光石": "雷光石", "想いの木材": "心意木材", "想いの石ころ": "心意石子",
    "設計図のきれはし": "设计图碎片", "四葉のクローバー": "四叶草", "まっさらな音色": "纯净音色",
    "流れ星のかけら": "流星碎片", "月光石": "月光石", "雪の結晶": "雪结晶", "あおぞらシーグラス": "蓝天海玻璃",
    "ふわもこわたぐも": "蓬松棉云", "セカイビッツ": "世界碎粒", "スペースコンポーネント": "太空部件",
    "シャボンバブル": "肥皂泡", "みずたま真珠": "水珠珍珠",
    "電池": "电池", "ライト": "灯", "電子基板": "电路板", "モーター": "马达", "ねじ": "螺丝",
    "最高のツルハシの先端": "顶级镐头", "最高のオノの刃": "顶级斧刃",
    "あじさいの種": "绣球花种子", "彩虹のビードロ": "彩虹玻璃",
    "釘": "钉子", "プラスチック": "塑料", "おもたい木材": "厚重木材", "かるい木材": "轻木材",
    "ふわふわコットン": "蓬松棉花", "さらさらリネン": "亚麻", "夕桐": "夕桐", "ダイヤモンド": "钻石素材",
}


def confirmed_items(events):
    counts = Counter()
    for event in events:
        if event["kind"] == "material":
            counts[event["name"]] += event["amount"]
        elif event["kind"] == "talk_finished" and event.get("memoria"):
            counts[event["memoria"]] += 1
    return dict(counts)


def patrol_progress(events, plans):
    # 从传送点接续可能再次经过旧观察点。按区域和目标坐标去重，不能累加每段的计划数或重试次数。
    order = next((e["areas"] for e in events if e["kind"] == "priority_order"), ())
    if not order or not any(e["kind"] in ("itinerary", "survey_deferred") for e in events):
        return {}
    arrived = {(e["site"], tuple(e["goal"])) for e in events
               if e["kind"] == "waypoint" and e.get("goal") and e.get("reason") == "arrived"}
    result = {}
    for site in order:
        # 雨天会调整起点。若首次进区没能定位，第一次接续时才写入完整行程。
        goals = next((e["goals"] for e in events if e["kind"] == "itinerary" and e["site"] == site
                      and (not e.get("resuming") or len(e["goals"]) == len(plans[site]))), plans[site])
        missing = [i for i, p in enumerate(goals, 1) if (site, tuple(p)) not in arrived]
        result[site] = dict(reached=len(goals)-len(missing), planned=len(goals), missing=missing)
    return result


def progress_text(progress):
    if not progress:
        return ""
    reached = sum(row["reached"] for row in progress.values())
    planned = sum(row["planned"] for row in progress.values())
    details = []
    for site, row in progress.items():
        text = f'{SITES[site].label} {row["reached"]}/{row["planned"]}'
        missing = row["missing"]
        if 0 < len(missing) <= 3:
            text += "（未到 " + "、".join(map(str, missing)) + " 号）"
        details.append(text)
    return f"野外观察点到达 {reached}/{planned}　" + "，".join(details)


def _loot(report):
    counts = confirmed_items(report["events"])
    items = [f'<span title="{escape(k)}">{escape(MATERIAL_NAMES.get(k, k))} ×{v}</span>'
             for k, v in counts.items()]
    if report.get("record_obtained"):
        items.insert(0, "<span>已确认获得唱片</span>")
    banners = [escape(e["text"]) for e in report["events"] if e["kind"] == "reward"]
    details = "".join(f"<div>{line}</div>" for line in banners)
    if not items and not details:
        return ""
    return ('<aside><b>已读到的收获</b><div class="loot">' + "".join(items) + "</div>"
            + details + "</aside>")


def _segments(events):
    routes = []
    for event in events:
        if event["kind"] == "arrived":
            routes.append((event["site"], []))
        if routes and event["site"] == routes[-1][0]:
            routes[-1][1].append(event)
    return routes


def _progress(events):
    # 观察点数只表示行走进度。没有看见的区域和未走完的路线不能计为已搜索。
    summary = []
    for e in events:
        if e["kind"] == "priority_end" and e.get("planned"):
            summary.append(f'到达 {int(e["reached"])}/{int(e["planned"])} 个观察点')
        elif e["kind"] == "location_lost" or e["kind"] == "waypoint" and e.get("reason") == "lost":
            summary.append("未能确认位置")
        elif e["kind"] == "waypoint" and e.get("reason") in ("blocked", "unreachable", "limit"):
            summary.append("部分路线未走通")
        elif e["kind"] == "low_energy_stop":
            summary.append("体力接近空，两个不同位置均未出现徒手按钮")
        elif e["kind"] == "tracking_gap":
            summary.append(f'连续定位间隔 {float(e["seconds"]):.2f} 秒，已放弃原坐标')
        elif e["kind"] == "survey_view":
            if e.get("restored"):
                summary.append("已退回原视角并重新定位")
            else:
                summary.append(f'镜头方向 {float(e["pose"][2]):.1f}°')
        elif e["kind"] == "detour" and e.get("reason") == "toolbox":
            summary.append("已规划绕过工具箱的路线")
        elif e["kind"] == "itinerary" and e.get("resuming"):
            summary.append("从传送点接续上次路线")
    return '<p class="progress">' + " · ".join(dict.fromkeys(summary)) + "</p>" if summary else ""


def _stats(events, duration):
    # 中断后可能回访同一观察点。这里只计算实际到达的不同位置，分母不使用全图面积。
    waypoints = {(e["site"], tuple(e["goal"])) for e in events
                 if e["kind"] == "waypoint" and e.get("goal") and e.get("reason") == "arrived"}
    counters = (
        ("用时", f"{duration//60} 分 {duration%60:02d} 秒"),
        ("已到观察点", len(waypoints)),
        ("完成对话", sum(e["kind"] == "talk_finished" for e in events)),
        ("不同姓名", len({name for e in events if e["kind"] == "talk_finished" for name in e.get("speakers", ())})),
        ("采集与开箱", sum(e["kind"] == "action_finished" for e in events)),
        ("读到的物品数", sum(confirmed_items(events).values())),
    )
    return '<dl>' + "".join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in counters) + '</dl>'


def _jump(event, label):
    stamp = round(event["t"], 2)
    seconds = int(stamp)
    return (f'<button class="jump" data-seek="{stamp}" type="button">'
            f'<time>{seconds//60:02d}∶{seconds%60:02d}</time>{label}</button>')


def _recoveries(events):
    labels = {
        "talk_resumed": "接续上次角色对话",
        "talk_missed": "角色交谈未打开，继续巡路",
        "garden_blocked": "庭院受阻，记下障碍位置",
        "garden_detour": "访客前方有障碍，先绕行再找人",
        "reward_resumed": "收起上次遗留的获得提示，不计入本轮收获",
        "reward_retry": "再次尝试收起获得提示",
        "scene_recheck": "行走画面被遮挡，松杆后重新检查提示和位置",
        "landing_recheck": "传送点地标不足，原地复核位置和朝向",
        "station_drop": "尝试拾取遗迹白箱附近的遗留物",
        "station_adjust": "换位置复核偏远或被遮挡的箱旁掉落",
        "tracking_memory": "定位内存不足，已松杆并切换到分块计算",
        "stick_reset": "摇杆持续偏移，在原点按下并松开后复核",
        "survey_deferred": "起点地标不足，稍后从传送点重新定位",
        "return_recovery": "等待页面超时，复核现场后尝试安全回主页",
        "navigation_input_error": "导航回执异常，重新核对画面",
        "talk_input_error": "对话回执异常，重新核对画面",
    }
    rows = []
    for event in events:
        kind = event["kind"]
        label = labels.get(kind)
        if kind == "navigation_retry":
            label = "重试" + event["action"]
        elif kind == "obstruction":
            label = "道路受阻，重新规划路线"
            if len(event.get("lanes", ())) > 1:
                label += f'（避开 {len(event["lanes"])} 段重叠道路）'
        elif kind == "approach_deferred":
            label = f'靠近{event["resource"]}时中断，保留一次复查机会'
        elif kind == "panel_recovery":
            label = f'{event["action"]}仍在，尝试{event["method"]}'
        elif kind == "itinerary" and event.get("resuming"):
            label = f'{SITES[event["site"]].label}重新定位，继续未走完的 {len(event["goals"])} 个观察点'
        elif kind == "energy_checked":
            label = f'体力复核　动画约 {event["estimate"]}%　菜单约 {event["energy_percent"]}%'
        elif kind == "dialogue" and (event.get("attempt", 0) > 1 or event.get("action") in ("翻页", "返回对话")):
            label = f'对话{event["action"]}（第 {event["attempt"]} 次）'
        elif kind == "tap" and event.get("action") == "重新交谈":
            label = "复核同一角色后重新交谈"
        if label:
            rows.append(_jump(event, escape(label)))
    if not rows:
        return ""
    return (f'<details><summary>恢复记录（{len(rows)}）</summary>'
            f'<div class="candidates">{"".join(rows)}</div></details>')


def _vision(index, scale, nodes, segments, pos):
    # 在蓝点的局部坐标中画出俯拍的地面投影。共用一个图形，让镜头随已测位置和朝向一起移动。
    left, right = [], []
    for top, bottom, x0, x1 in VIEW_STRIPS:
        left.extend(((x0, top), (x0, bottom)))
        right.extend(((x1, top), (x1, bottom)))
    x0, y0, x1, y1 = PLAYER_AREA

    def shape(vertices):
        points = [OVERHEAD.ground(*p) for p in vertices]
        return "M" + "L".join(f"{x*scale:.2f},{y*scale:.2f}" for x, y in points) + "Z"

    outline = shape(left+right[::-1]) + shape(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    definition = (f'<defs><path id="field-{index}" d="{outline}" fill-rule="evenodd" fill="#23cdea" '
                  'fill-opacity=".32" stroke="#075093" stroke-width=".85"/></defs>')
    visible = route_visibility(segments, nodes)
    gaps = []
    for point, seen in zip(nodes, visible):
        if not seen:
            x, y = pos(*point)
            gaps.append(f'<circle cx="{x}" cy="{y}" r="3.3"/>')
    reference = f'<use class="vision" href="#field-{index}"/>'
    legend = (f'<p class="vision progress">连续两帧视野内约有 {int(visible.sum())}/{len(nodes)} 个路网点。'
              '红圈标出本段可能漏看的位置。</p>')
    layer = '<g class="vision" fill="none" stroke="#cf334b" stroke-width="1.4">' + "".join(gaps) + '</g>'
    return definition+layer, reference, legend


def _card(index, site, events, terrain=None, numbers=None):
    coords = [(0, 0)] + [tuple(e["position"]) for e in events if e["kind"] == "move"]
    graph = next((e for e in reversed(events) if e["kind"] == "atlas"), {})
    nodes = graph.get("nodes", [])
    segments = [e for e in events if e["kind"] == "route"]
    coords.extend(nodes)
    itinerary = next((e["goals"] for e in events if e["kind"] == "itinerary"), ())
    waypoints = [e for e in events if e["kind"] == "waypoint" and e.get("goal")]
    if not itinerary:
        itinerary = [e["goal"] for e in waypoints]
    coords.extend(itinerary)
    fixes = [e["pose"][:2] for e in events if e["kind"] in ("position", "station_fix", "platform")]
    coords.extend(fixes)
    coords.extend(row["pose"][:2] for segment in segments for row in segment["path"])
    coords.extend(e["point"] for e in events if e["kind"] in ("observed", "sighting", "visitor", "chest_sighting")
                  and e.get("point"))
    xs, ys = zip(*coords)
    scale = min(460 / max(max(xs)-min(xs), 120), 220 / max(max(ys)-min(ys), 90))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def pos(x, y):
        return round(260 + (x-cx)*scale), round(140 + (y-cy)*scale)

    # 从野外半路开始时，起点是首次定位的位置，地图原点仅表示传送点。
    origin = next((e["pose"][:2] for e in events if e["kind"] == "position"), None)
    if origin is None:
        origin = next((row["pose"][:2] for s in segments for row in s["path"]), (0, 0))
    x, y = pos(*origin)
    lines, actions, lanes, positions, receipts = [], [], [], [], []
    sightings, observations = [], []
    for a, b in graph.get("edges", []):
        ax, ay = pos(*nodes[a])
        bx, by = pos(*nodes[b])
        lanes.append(f'M{ax},{ay}L{bx},{by}')
    roads = "".join(lanes)
    overlay = cone = legend = ""
    # 遗迹开箱使用普通视角。只对明确经过俯拍巡查的部分估算视野，不把车站和庭院算进去。
    overhead = nodes and (graph.get("overhead") or any(e["kind"] == "itinerary" for e in events))
    if overhead:
        patrol = [e for e in segments if e["t"] >= graph["t"]]
        if patrol:
            overlay, cone, legend = _vision(index, scale, nodes, patrol, pos)
    background = ""
    if terrain:
        size = round(terrain*scale)
        left, top = pos(-terrain/2, -terrain/2)
        background = (f'<image href="{site}-terrain.webp" class="terrain" opacity=".78" '
                      f'x="{left}" y="{top}" width="{size}" height="{size}"/>')
    marks = [f'<circle cx="{x}" cy="{y}" r="7" fill="#283b60"/><text x="{x+10}" y="{y+4}">起点</text>']
    tx, ty = pos(0, 0)
    if nodes and (tx-x)**2+(ty-y)**2 > 36**2:
        marks.append(f'<circle cx="{tx}" cy="{ty}" r="6" fill="#718aa3"/><text x="{tx+9}" y="{ty+4}">传送点</text>')
    stops, jumps = [], []
    for number, point in enumerate(itinerary, 1):
        if numbers:
            number = numbers.get(tuple(point), number)
        px, py = pos(*point)
        reached = next((e for e in waypoints if tuple(e["goal"]) == tuple(point)), None)
        label = f'{number} 号观察点'
        if reached:
            ok = reached["reason"] == "arrived"
            label += " · 已到达" if ok else " · 未到达"
            jumps.append(_jump(reached, label))
            color = "#11685b" if ok else "#b34328"
            stamp = f' data-t="{round(reached["t"], 2)}"'
        else:
            label += " · 未走到"
            stamp, color = "", "#647796"
        stops.append(f'<g{stamp}><title>{label}</title>'
                     f'<circle cx="{px}" cy="{py}" r="9" stroke="white" fill="{color}"/>'
                     f'<text x="{px}" y="{py+4}" text-anchor="middle" fill="white">{number}</text></g>')
    missing = False
    for e in events:
        t = round(e["t"], 2)
        if e["kind"] in ("position", "route", "platform", "station_fix"):
            track = e["path"] if e["kind"] == "route" else [e]
            for j, row in enumerate(track):
                px, py = pos(*row["pose"][:2])
                stamp = round(row.get("t", e["t"]), 2)
                if j or e["kind"] == "station_fix":
                    fast = e.get("running") and row.get("lever", track[j-1].get("lever", 135)) > 47
                    pace = ' stroke="#285dd1"' if fast else ""
                    lines.append(f'<path data-t="{stamp}"{pace} d="M{x},{y} L{px},{py}"/>')
                yaw = round(float(row["pose"][2]), 1)
                view = cone if cone and stamp >= graph["t"] else ""
                positions.append(f'<g data-pos="{stamp}" transform="translate({px} {py}) rotate({yaw})">'
                                 f'{view}<path d="M0 -14 L5 -7 L-5 -7Z"/><circle r="5"/></g>')
                x, y = px, py
        elif e["kind"] == "observed" and e.get("point"):
            px, py = pos(*e["point"])
            label = escape(e["resource"])
            sightings.append(f'<circle data-t="{t}" cx="{px}" cy="{py}" r="6" fill="#fafaff" '
                             f'stroke="#7549b9" stroke-width="2"><title>沿途看到 · {label}</title></circle>')
            observations.append(_jump(e, f'{label}　({int(e["point"][0])}, {int(e["point"][1])})'))
        elif e["kind"] in ("sighting", "visitor", "chest_sighting") and e.get("point"):
            px, py = pos(*e["point"])
            label = escape(e.get("resource", "来访角色" if e["kind"] == "visitor" else "车站白箱"))
            marks.append(f'<circle data-t="{t}" cx="{px}" cy="{py}" r="5" fill="#e79618">'
                         f'<title>{label}</title></circle>')
        elif e["kind"] == "move" and not nodes:
            if not e.get("delta"):
                missing = True
                continue
            px, py = pos(*e["position"])
            dash = 'stroke-dasharray="4 6"' if missing else ""
            lines.append(f'<path data-t="{t}" d="M{x},{y} L{px},{py}" {dash}/>')
            x, y, missing = px, py, False
        elif e["kind"] in ("action_finished", "talk_finished"):
            label = escape(e.get("action", "角色对话"))
            power = f' · 约 {int(e["energy_percent"])}%' if "energy_percent" in e else ""
            num = len(actions) + 1
            marks.append(f'<g data-t="{t}"><circle cx="{x}" cy="{y}" r="10" fill="#e25471"/>'
                         f'<text text-anchor="middle" fill="white" x="{x}" y="{y+4}">{num}</text>'
                         f'<title>{label}{power}</title></g>')
            actions.append(f'<li data-t="{t}">{_jump(e, label + power)}</li>')
        if e["kind"] in ("material", "reward") or (e["kind"] == "talk_finished" and e.get("memoria")):
            name = e.get("name") or e.get("memoria")
            label = (f'{MATERIAL_NAMES.get(name, name)} ×{int(e.get("amount", 1))}' if name else e.get("text", ""))
            receipts.append(_jump(e, escape(label)))
    summary = f'{len(segments)} 段路线' if segments or nodes else f'{sum(e["kind"] == "move" for e in events)} 步'
    running = sum(bool(e.get("running")) and any(r.get("lever", 135) > 47 for r in e["path"][1:-1] or [{}])
                  for e in segments)
    if running:
        summary += f' · 跑步 {running} 段'
    drops = "".join(f'<span>{escape(MATERIAL_NAMES.get(k, k))} ×{v}</span>' for k, v in confirmed_items(events).items())
    loot = f'<div class="loot">{drops}</div>' if drops else ""
    if receipts:
        loot += f'<details><summary>查看获得时间</summary>{"".join(receipts)}</details>'
    if observations:
        loot += (f'<details><summary>沿途看到的候选物 · {len(observations)} 条</summary>'
                 f'<div class="candidates">{"".join(observations)}</div></details>')
    if jumps:
        loot += ('<details><summary>按观察点跳转</summary>'
                 f'<div class="candidates">{"".join(jumps)}</div></details>')
    start = round(events[0]["t"], 2)
    return (f'<article><header><b>{index:02d}　{SITES[site].label}</b>'
            f'<span>{summary} · {len(actions)} 次互动</span></header>'
            f'<div class="tools"><button data-seek="{start}">从这段看</button>'
            f'<button data-zoom="1" aria-label="放大地图">＋</button>'
            f'<button data-zoom="-1" aria-label="缩小地图">－</button>'
            f'<button data-zoom="0">复位</button></div>'
            f'<svg viewBox="0 0 520 280" role="img" aria-label="{SITES[site].label}路线">'
            f'{background}<g class="roads"><path d="{roads}" opacity=".65" stroke="#dae6ea" stroke-width="9" stroke-linecap="round"/>'
            f'<path d="{roads}" stroke="#9db8c8" stroke-width="1.8"/></g>'
            f'<g stroke="#008972" stroke-width="4" stroke-linecap="round">{"".join(lines)}</g>'
            f'{overlay}{"".join(sightings)}{"".join(marks)}<g class="stops">{"".join(stops)}</g>'
            f'<g class="player" fill="#2250ae" stroke="#fff" stroke-width="1.5">'
            f'{"".join(positions)}</g></svg>{legend}{_progress(events)}<ol>{"".join(actions)}</ol>{loot}</article>')


def write_route(path, report):
    if not enabled():
        return False
    routes = _segments(report["events"])
    if not routes:
        return False
    terrain = report.get("terrain", {})
    # 接续段只保留剩余目标。用本次报告首次出现的路线编号，也兼容没有编号的历史回放。
    numbers = {}
    for event in report["events"]:
        if event["kind"] == "itinerary" and event["site"] not in numbers:
            numbers[event["site"]] = {tuple(p): i for i, p in enumerate(event["goals"], 1)}
    cards = "".join(_card(i, site, events, terrain.get(site), numbers.get(site))
                    for i, (site, events) in enumerate(routes, 1))
    duration = max(1, round(report["events"][-1]["t"], 2))
    returned = any(e["kind"] == "home" for e in report["events"])
    status = "已返回主页" if returned else "中途停止"
    if returned and report.get("skipped"):
        status += "，已跳过未确认的目标　" + escape(report.get("error", ""))
    elif returned and not report.get("completed"):
        status += "，目标未全部确认"
    energy = [e["energy_percent"] for e in report["events"] if e["kind"] == "energy"]
    if energy:
        status += f"　·　家园体力约 {energy[0]}% → {energy[-1]}%"
    weather = escape(report.get("weather") or "天气未读到")
    when = escape(report["started_at"][:16].replace("T", " "))
    progress = progress_text(report.get("patrol_progress"))
    html = _STYLE + f"""
<main><small>MySEKAI　 /　{when}　 /　{weather}</small>
<h1>今日足迹</h1>
<p>{status}</p>
{_stats(report["events"], int(report["events"][-1]["t"]))}
{f"<p>{escape(progress)}</p>" if progress else ""}
<p>灰蓝线是已走通的道路，绿线是步行，蓝线是跑步。蓝点表示当前位置，箭头指向镜头前方。紫圈是沿途看到的候选物，橙点是尝试靠近的目标。地面由本次画面拼接，空白处未观测到。位置可能受遮挡和视角影响。</p>
{_loot(report)}
{_recoveries(report["events"])}
<section><button id="play">回放</button><label for="scrub">时间轴</label><input aria-label="巡路经过秒数" type="range"
id="scrub" min="0" step="0.01" max="{duration}" value="{duration}"><output id="clock">{duration} 秒</output>
<select aria-label="回放速度" id="rate"><option>1×</option><option>4×</option><option selected>8×</option><option>24×</option></select></section>
<div class="layers"><label><input type="checkbox" id="terrain" checked> 地面</label>
<label><input type="checkbox" id="roads" checked> 道路</label>
<label><input type="checkbox" id="vision"> 俯拍视野</label>
<label><input type="checkbox" id="stops"> 观察点编号</label>点击记录可跳转，放大后可拖动地图。</div>
<p class="vision progress">浅蓝色为镜头在这一刻的估计可见范围，已避开人物和固定按钮。红圈按本段全部轨迹估算，不含树木或建筑遮挡，不能据此断定没有遗漏物品。</p>
<div class="grid">{cards}</div>
<footer>收获只统计重复读到的获得提示，可能漏记。互动记录与物品到账分别统计。体力百分比按画面中的圆环估算。</footer></main>
""" + _REPLAY
    _write_atomic(path, html.encode("utf-8"))
    return True


_STYLE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MySEKAI 今日足迹</title>
<style>
*{box-sizing:border-box}body{background:#f3f6fa;color:#233859;font:15px system-ui,sans-serif}
main{max-width:1150px;margin:auto;padding:32px 18px}small,b{font-weight:700}small{color:#057e77}
h1{font-size:38px;letter-spacing:.05em;margin:16px 0 8px}p,span,footer,time{color:#556783}
section,header{display:flex;align-items:center;justify-content:space-between;gap:14px}
section{margin:20px 0;position:sticky;top:0;background:#f3f6fa;padding:16px 0;z-index:1}
input{accent-color:#03867f}input[type=range]{flex:1;min-width:40px}output{min-width:55px;text-align:right;font-variant-numeric:tabular-nums}
select{color:#00736a;border:1px solid #b4d8d8;padding:7px 4px;border-radius:8px;background:white;font:inherit}
button{background:#006f66;color:white;border:0;padding:9px 17px;border-radius:10px;cursor:pointer;font:inherit}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,415px),1fr));gap:16px}
article{background:white;border:1px solid #dce4ee;border-radius:16px;padding:20px;min-width:0;scroll-margin:90px}
article.active{border-color:#03867f;box-shadow:0 0 0 2px #03867f22}
.layers,.tools{display:flex;gap:12px;align-items:center;flex-wrap:wrap;color:#556783;font-size:14px;margin:12px 0}
.tools{margin:16px 0 0;gap:6px}.tools button{color:#076a64;background:#eaf4f4;padding:6px 12px}
.tools button:first-child{margin-right:auto}button:hover{filter:brightness(.93)}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px}
dl div{padding:12px 16px;border:1px solid #dfebee;background:white;border-radius:12px}
dt{font-size:13px;color:#526681}dd{margin:4px 0;font-weight:700;font-size:20px}
details{margin-top:10px;color:#135e6f}summary{cursor:pointer}
.candidates{max-height:210px;overflow:auto;margin-top:8px}
.jump{color:#233859;background:#f4f8fb;text-align:left;width:100%;padding:4px 10px;margin-bottom:3px;overflow-wrap:anywhere}
.jump time{font-variant-numeric:tabular-nums;margin-left:8px}
ol{max-height:218px;overflow:auto;padding-left:30px}ol:empty{display:none}
body.no-terrain .terrain,body.no-roads .roads,body:not(.show-stops) .stops{display:none}
body:not(.show-vision) .vision{display:none}
aside{background:#e3f4f1;border-radius:16px;padding:16px 20px;line-height:1.7;overflow-wrap:anywhere}
.loot{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}.loot span{background:white;color:#096157;padding:3px 12px;border-radius:20px}
article .loot span{background:#e8f6f3;font-size:13px}
.progress{font-size:14px;margin:8px 0}
b{font-size:19px}svg{width:100%;margin:16px 0 0;border-radius:12px;background-color:#f3f9fb;
background-image:radial-gradient(#cadde4 1px,transparent 1px);background-size:16px 16px}
text{font:bold 12px system-ui}svg>text{paint-order:stroke;stroke:white;stroke-width:3px}
li{line-height:1.6}time{float:right}footer{margin-top:24px}
.player g{display:none}svg.zoomed{cursor:grab;touch-action:none;user-select:none}
svg.zoomed:active{cursor:grabbing}
@media(max-width:550px){main{padding:15px 5px}section{gap:7px}section label{display:none}article{padding:14px}header{flex-wrap:wrap}}
</style>"""

_REPLAY = """<script>
const slider = document.querySelector('#scrub');
const play = document.querySelector('#play');
const rate = document.querySelector('#rate');
const cards = Array.from(document.querySelectorAll('article'));
const steps = Array.from(document.querySelectorAll('[data-t]')).sort((a,b) => a.dataset.t - b.dataset.t);
const tracks = cards.map(card => ({
    card, start:+card.querySelector('[data-seek]').dataset.seek,
    path:Array.from(card.querySelectorAll('[data-pos]')), current:null
}));
let shown = steps.length;
let timer;
function stop() {
    clearInterval(timer);
    timer = null;
    play.textContent = '回放';
}
play.onclick = () => {
    if (timer) return stop();
    if (+slider.value >= +slider.max) slider.value = 0;
    play.textContent = '暂停';
    slider.oninput();
    timer = setInterval(() => {
        slider.value = Math.min(+slider.max, +slider.value + parseInt(rate.value, 10) / 20);
        slider.oninput();
        if (+slider.value >= +slider.max) stop();
    }, 50);
};
function findIndex(track, time) {
    let i=0, j=track.length;
    while(i < j) {
        const mid = Math.floor((i+j)/2);
        if (+track[mid].dataset.pos <= time) i = mid + 1;
        else j = mid;
    }
    return i - 1;
}
slider.oninput = () => {
    const time = +slider.value;
    document.querySelector('#clock').value = Math.floor(time/60) + '∶' + String(Math.floor(time%60)).padStart(2,'0');
    // 长路线包含数千个采样点。每帧只更新跨过的路段及每张地图的最后一个位置。
    while (shown && +steps[shown-1].dataset.t > time) steps[--shown].style.opacity = '.18';
    while (shown < steps.length && +steps[shown].dataset.t <= time) steps[shown++].style.opacity = '';
    tracks.forEach((track,i) => {
        track.card.classList.toggle('active', time >= track.start && (!tracks[i+1] || time < tracks[i+1].start));
        const point = track.path[findIndex(track.path,time)];
        if (track.current !== point) {
            if (track.current) track.current.style.display = '';
            if (point) point.style.display = 'inline';
            track.current = point;
        }
    });
};
for (const button of document.querySelectorAll('[data-seek]')) button.onclick = () => {
    stop();
    slider.value = button.dataset.seek;
    slider.oninput();
    if (button.parentElement.classList.contains('tools') && +slider.value < +slider.max) play.onclick();
};
for (const layer of ['terrain','roads']) {
    const check = document.querySelector('#' + layer);
    check.onchange = () => document.body.classList.toggle('no-' + layer, !check.checked);
}
const stops = document.querySelector('#stops');
stops.onchange = () => document.body.classList.toggle('show-stops', stops.checked);
stops.onchange();
const vision = document.querySelector('#vision');
vision.onchange = () => document.body.classList.toggle('show-vision', vision.checked);
vision.onchange();
for (const card of cards) {
    const svg = card.querySelector('svg');
    let zoom=1, x=260, y=140, origin;
    function draw() {
        x = Math.max(260/zoom, Math.min(520-260/zoom, x));
        y = Math.max(140/zoom, Math.min(280-140/zoom, y));
        svg.setAttribute('viewBox', [x-260/zoom, y-140/zoom, 520/zoom, 280/zoom].join(' '));
        svg.classList.toggle('zoomed', zoom > 1);
    }
    for (const button of card.querySelectorAll('[data-zoom]')) button.onclick = () => {
        const step = +button.dataset.zoom;
        zoom = step ? Math.min(8, Math.max(1, zoom * Math.pow(1.6, step))) : 1;
        draw();
    };
    svg.onpointerdown = event => {
        if (zoom <= 1 || !event.isPrimary) return;
        origin = {x,y,u:event.clientX,v:event.clientY,id:event.pointerId};
        svg.setPointerCapture(event.pointerId);
    };
    svg.onpointermove = event => {
        if (!origin || event.pointerId !== origin.id) return;
        const scale = 520 / svg.getBoundingClientRect().width / zoom;
        x = origin.x - (event.clientX - origin.u) * scale;
        y = origin.y - (event.clientY - origin.v) * scale;
        draw();
    };
    svg.onlostpointercapture = () => { origin = null; };
}
slider.oninput();
</script></html>
"""
