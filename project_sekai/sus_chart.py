from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
import math
import os
import re


# 擦除片段候选仅明确1启用；按进程初始化冻结，任务中修改环境不会改变既有解析合同。
ERASED_SLIDE_GUARD = os.environ.get('MAAPJSK_ERASED_SLIDE_GUARD') == '1'
# 隐藏首尾片段使用独立候选合同，默认关闭；运行中不重新读取开关。
HIDDEN_SLIDE_FRAGMENT_GUARD = os.environ.get('MAAPJSK_HIDDEN_SLIDE_FRAGMENT_GUARD') == '1'
# 两个修复候选分别冻结，便于独立验收；默认入口和既有候选保持原合同。
SUS_EASING_DIRECTION_GUARD = os.environ.get('MAAPJSK_SUS_EASING_DIRECTION_GUARD') == '1'
NONJUDGEMENT_SLIDE_GUARD = os.environ.get('MAAPJSK_NONJUDGEMENT_SLIDE_GUARD') == '1'
# 方向通道可独立构成可判滑键；候选默认关闭并按进程冻结。
STANDALONE_FLICK_GUARD = os.environ.get('MAAPJSK_STANDALONE_FLICK_GUARD') == '1'


@dataclass(frozen=True)
class Point:
    time: float
    lane: int
    width: int
    kind: int = 1
    direction: int = 0
    path_node: bool = True

    @property
    def x(self) -> float:
        return 140 + (self.lane - 2 + self.width / 2) * (1000 / 12)


@dataclass(frozen=True)
class Gesture:
    points: tuple[Point, ...]
    kind: str
    flick: int = 0
    critical: bool = False

    @property
    def start(self) -> float:
        return self.points[0].time

    @property
    def end(self) -> float:
        return self.points[-1].time


@dataclass(frozen=True)
class Chart:
    gestures: tuple[Gesture, ...]
    ticks_per_beat: int
    bpm_changes: tuple[tuple[float, float], ...]

    @property
    def first(self) -> Gesture:
        return min(self.gestures, key=lambda gesture: gesture.start)

    @property
    def duration(self) -> float:
        return max(gesture.end for gesture in self.gestures)


def _positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("SUS 节拍或 BPM 必须为有限正数")
    return number


def parse_sus(text: str) -> Chart:
    """将 SUS 节拍转换为时间；装饰轨道不参与触控。"""
    rows: list[tuple[int, str, str]] = []
    lengths: dict[int, Fraction] = {0: Fraction(4)}
    bpms: dict[str, float] = {}
    ticks = 480
    base = 0
    wave_offset = 0.0
    for raw in text.splitlines():
        line = raw.strip()
        if found := re.match(r'^#REQUEST\s+"ticks_per_beat\s+(\d+)"', line, re.I):
            ticks = int(found[1])
        elif found := re.match(r"^#MEASUREBS\s+(\d+)", line, re.I):
            base = int(found[1])
        elif found := re.match(r"^#WAVEOFFSET\s+([-+\d.eE]+)", line, re.I):
            wave_offset = float(found[1])
        elif found := re.match(r"^#BPM([0-9a-z]{2}):\s*(\S+)", line, re.I):
            bpms[found[1].upper()] = _positive(found[2])
        elif found := re.match(r"^#(\d{3})([0-9a-z]{2,3}):\s*(\S*)", line, re.I):
            measure, channel, body = int(found[1]) + base, found[2].lower(), found[3]
            if channel == "02":
                _positive(body)
                lengths[measure] = Fraction(body)
            elif body:
                if len(body) % 2 or not re.fullmatch(r"[0-9a-z]+", body, re.I):
                    raise ValueError("SUS 数据行不是合法的双字符序列")
                rows.append((measure, channel, body))
    if ticks <= 0 or not math.isfinite(wave_offset):
        raise ValueError("SUS 时间属性无效")
    starts: dict[int, Fraction] = {}
    beat = Fraction(0)
    length = Fraction(4)
    for measure in range(max((row[0] for row in rows), default=0) + 1):
        length = lengths.get(measure, length)
        starts[measure] = beat
        beat += length
    length_measures = sorted(lengths)

    def positions(measure: int, body: str):
        length = lengths[length_measures[bisect_right(length_measures, measure) - 1]]
        for index in range(len(body) // 2):
            token = body[index * 2:index * 2 + 2]
            if token != "00":
                yield starts[measure] + length * Fraction(index, len(body) // 2), token

    tempos: dict[Fraction, float] = {}
    for measure, channel, body in rows:
        if channel == "08":
            for position, token in positions(measure, body):
                if token.upper() not in bpms:
                    raise ValueError("SUS 引用了未定义的 BPM")
                tempos[position] = bpms[token.upper()]
    if Fraction(0) not in tempos:
        raise ValueError("SUS 缺少起始 BPM")
    tempo_beats = sorted(tempos)
    tempo_seconds = [0.0]
    for previous, current in zip(tempo_beats, tempo_beats[1:]):
        tempo_seconds.append(tempo_seconds[-1] + float(current - previous) * 60 / tempos[previous])

    def seconds(position: Fraction) -> float:
        index = bisect_right(tempo_beats, position) - 1
        return tempo_seconds[index] + float(position - tempo_beats[index]) * 60 / tempos[tempo_beats[index]] - wave_offset

    shorts: dict[tuple[Fraction, int], tuple[int, int]] = {}
    short_conflicts: set[tuple[Fraction, int]] = set()
    directions: dict[tuple[Fraction, int], int] = {}
    flick_directions: dict[tuple[Fraction, int], int] = {}
    easing_directions: dict[tuple[Fraction, int], int] = {}
    slide_rows: dict[str, list[tuple[Fraction, int, int, int]]] = {}
    standalone_flicks: dict[tuple[Fraction, int], tuple[int, int]] = {}
    standalone_conflicts: set[tuple[Fraction, int]] = set()
    decorative_nodes: set[tuple[Fraction, int]] = set()
    if STANDALONE_FLICK_GUARD:
        for measure, channel, body in rows:
            if len(channel) == 3 and channel[0] == "9" and 2 <= int(channel[1], 36) <= 13:
                decorative_nodes.update((position, int(channel[1], 36)) for position, _ in positions(measure, body))
    for measure, channel, body in rows:
        if channel == "08" or channel[0] == "9":
            continue
        if int(channel[1], 36) not in range(2, 14):
            continue
        if channel[0] not in {"1", "3", "5"}:
            raise ValueError(f"尚未支持的 SUS 轨道：{channel}")
        if len(channel) != (3 if channel[0] == "3" else 2):
            raise ValueError("SUS 轨道长度无效")
        lane = int(channel[1], 36)
        for position, token in positions(measure, body):
            kind, width = int(token[0], 36), int(token[1], 36)
            # 0、1、f 是技能或 fever 等系统通道；不会向演奏区域派发它们。
            if not 2 <= lane <= 13:
                continue
            if width < 1 or lane + width > 14:
                raise ValueError("SUS 音符超出十二条演奏轨道")
            if channel[0] == "1":
                if kind not in range(1, 9):
                    raise ValueError(f"未知短音符类型：{kind}")
                # 保留旧覆盖语义，但冲突来源不能被新候选当作明确隐藏标记。
                if (position, lane) in shorts and shorts[position, lane] != (kind, width):
                    short_conflicts.add((position, lane))
                shorts[position, lane] = (kind, width)
            elif channel[0] == "5":
                if kind not in range(1, 7):
                    raise ValueError("未知 flick 或缓动方向")
                directions[position, lane] = kind
                # 同一节点允许分别定义缓动与滑键，不能让后出现的缓动覆盖真实滑键。
                target = flick_directions if kind in {1, 3, 4} else easing_directions
                target[position, lane] = kind
                if STANDALONE_FLICK_GUARD and kind in {1, 3, 4}:
                    key = position, lane
                    if key in standalone_flicks and standalone_flicks[key] != (kind, width):
                        standalone_conflicts.add(key)
                    standalone_flicks[key] = kind, width
            else:
                if kind not in {1, 2, 3, 4, 5}:
                    raise ValueError("未知滑条节点类型")
                slide_rows.setdefault(channel[2], []).append((position, lane, width, kind))
    gestures: list[Gesture] = []
    consumed: set[tuple[Fraction, int]] = set()
    for nodes in slide_rows.values():
        active: list[Point] = []
        active_critical = False
        erased_fragment = False
        hidden_fragment = False
        nonjudgement_fragment = False
        active_start_beat = Fraction(0)
        for position, lane, width, kind in sorted(nodes, key=lambda item: (item[0], 0 if item[3] == 2 else 1)):
            direction = directions.get((position, lane), 0)
            if SUS_EASING_DIRECTION_GUARD:
                direction = easing_directions.get((position, lane), flick_directions.get((position, lane), 0))
            # 有短音符但没有方向的可见点只作判定；带缓动方向或没有短音符的点仍定义路径。
            path_node = kind != 3 or bool(direction) or (position, lane) not in shorts
            point = Point(seconds(position), lane, width, kind, direction, path_node)
            consumed.add((position, lane))
            if kind == 1:
                if active:
                    raise ValueError("同一滑条通道存在重叠开头")
                active = [point]
                active_critical = shorts.get((position, lane), (1, width))[0] in {2, 6}
                erased_fragment = shorts.get((position, lane)) == (8, width)
                hidden_fragment = ((position, lane) not in short_conflicts
                                   and shorts.get((position, lane)) in {(7, width), (8, width)})
                nonjudgement_fragment = (hidden_fragment and (position, lane) not in flick_directions)
                active_start_beat = position
            elif not active:
                raise ValueError("滑条节点没有对应的开头")
            else:
                active.append(point)
                if kind == 2:
                    if point.time <= active[0].time:
                        raise ValueError("滑条持续时间必须大于零")
                    half_beat_start = Fraction(active_start_beat // Fraction(1, 2), 2)
                    # 只排除首尾8擦除、无可判节点且严格位于同半拍格内部的装饰短链。
                    # 跨格长条、可见节点或可判短标记仍须完整触控，不能靠缩短时间或扩触点绕过拒绝。
                    decorative = (not NONJUDGEMENT_SLIDE_GUARD and not HIDDEN_SLIDE_FRAGMENT_GUARD
                                  and ERASED_SLIDE_GUARD and erased_fragment
                                  and shorts.get((position, lane)) == (8, width) and direction == 0
                                  and half_beat_start < active_start_beat < position < half_beat_start + Fraction(1, 2))
                    # 7/8隐藏首尾与4/5非判定节点都得到确认，且整链不经过全局半拍tick才可忽略。
                    # 首点direction仍是路径缓动元数据；只用尾点direction排除flick判定。
                    decorative |= (not NONJUDGEMENT_SLIDE_GUARD and HIDDEN_SLIDE_FRAGMENT_GUARD and hidden_fragment
                                   and (position, lane) not in short_conflicts
                                   and shorts.get((position, lane)) in {(7, width), (8, width)}
                                   and direction == 0
                                   and half_beat_start < active_start_beat < position < half_beat_start + Fraction(1, 2))
                    # 首尾各自有完整隐藏标记，且所有中继均明确无判定时，位置和宽度可变化。
                    # 自动 tick 只在首尾之间生成；首尾恰落边界允许，跨过内部边界仍保留。
                    # 显式中继3始终可判，不能因附着短标记3而当成纯装饰；旧候选不能绕过本合同。
                    decorative |= (NONJUDGEMENT_SLIDE_GUARD and nonjudgement_fragment
                                   and (position, lane) not in short_conflicts
                                   and shorts.get((position, lane)) in {(7, width), (8, width)}
                                   and (position, lane) not in flick_directions
                                   and active_start_beat < position <= half_beat_start + Fraction(1, 2))
                    if not decorative:
                        flick = flick_directions.get((position, lane), 0) if SUS_EASING_DIRECTION_GUARD else point.direction
                        gestures.append(Gesture(tuple(active), "slide", flick, active_critical))
                    active = []
                else:
                    marker = shorts.get((position, lane))
                    erased_fragment = (erased_fragment and kind in {4, 5}
                                       and (marker is None or marker in {(7, width), (8, width)}))
                    hidden_fragment = (hidden_fragment and kind in {4, 5}
                                       and (position, lane) not in short_conflicts
                                       and (marker is None or marker in {(7, width), (8, width)}))
                    # 控制点4与隐藏路径点5不计分，但附着明确可判或冲突短标记时保守保留。
                    nonjudgement_fragment = (nonjudgement_fragment
                                             and (position, lane) not in short_conflicts
                                             and (position, lane) not in flick_directions
                                             and kind in {4, 5}
                                             and (marker is None or marker in {
                                                 (3, width), (7, width), (8, width)}))
        if active:
            raise ValueError("滑条没有结束节点")
    for (position, lane), (kind, width) in shorts.items():
        if (position, lane) in consumed or kind in {4, 7, 8}:
            continue
        direction = directions.get((position, lane), 0)
        if SUS_EASING_DIRECTION_GUARD:
            direction = flick_directions.get((position, lane), 0)
        if kind == 3 and not direction:
            direction = 1
        gestures.append(Gesture((Point(seconds(position), lane, width, kind),), "trace" if kind in {5, 6} else "tap", direction, kind in {2, 6}))
    if STANDALONE_FLICK_GUARD:
        for (position, lane), (direction, width) in standalone_flicks.items():
            # 原短音与长条节点已消费其方向；不能因独立补全再派发一次 DOWN。
            if (position, lane) in shorts or (position, lane) in consumed:
                continue
            if ((position, lane) in standalone_conflicts or (position, lane) in decorative_nodes
                    or (position, lane) in easing_directions):
                # 新候选只补来源明确的独立滑键；歧义保持旧行为，不扩大整谱拒绝范围。
                continue
            gestures.append(Gesture((Point(seconds(position), lane, width, 3, direction),), "tap", direction))
    if not gestures or any(not math.isfinite(gesture.start) for gesture in gestures):
        raise ValueError("SUS 没有可演奏音符或开始时间无效")
    return Chart(tuple(sorted(gestures, key=lambda gesture: gesture.start)), ticks,
                 tuple((float(position), tempos[position]) for position in tempo_beats))


def slide_x(points: tuple[Point, ...], when: float) -> float:
    """使用节点的时间坐标反解 Bézier 参数，避免把控制点当作直线节点。"""
    # 判定点的坐标是占位值；保留实际路径节点及其缓动，不用判定点切断曲线。
    points = tuple(point for point in points if point.path_node)
    if when <= points[0].time:
        return points[0].x
    if when >= points[-1].time:
        return points[-1].x
    anchor = 0
    for index in range(1, len(points)):
        if points[index].kind == 4:
            continue
        if when > points[index].time:
            anchor = index
            continue
        segment = points[anchor:index + 1]

        def curve(progress: float) -> tuple[float, float]:
            values = [(point.time, point.x) for point in segment]
            while len(values) > 1:
                values = [((1 - progress) * a[0] + progress * b[0],
                           (1 - progress) * a[1] + progress * b[1]) for a, b in zip(values, values[1:])]
            return values[0]

        lower, upper = 0.0, 1.0
        for _ in range(20):
            middle = (lower + upper) / 2
            if curve(middle)[0] < when:
                lower = middle
            else:
                upper = middle
        progress = (lower + upper) / 2
        if len(segment) == 2:
            if segment[0].direction == 2:
                progress *= progress
            elif segment[0].direction in {5, 6}:
                progress = 1 - (1 - progress) ** 2
        return curve(progress)[1]
    raise ValueError("无法找到滑条时间段")
