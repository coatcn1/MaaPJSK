"""用随包路网检查 MySEKAI 巡查路线。只估计地面点是否落在有效视野中，不预测物品和到账。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_sekai.mysekai_atlas import TerrainAtlas
from project_sekai.mysekai_footprint import view_mask
from project_sekai.mysekai_patrol import MAPS, PATROLS, SURVEY_HEADINGS, batch_points
from project_sekai.mysekai_routes import TerrainGraph


# 默认评估每个区域的首个推荐朝向，运行时始终以转向后的实测角度为准。
HEADINGS = {site: options[0] for site, options in SURVEY_HEADINGS.items()}


def visible_nodes(samples, stops, nodes, yaw):
    inside = view_mask([(x, y, yaw) for x, y in samples], nodes)


    # 路上需相邻两次可见。停稳后另有双帧观察。
    seen = (inside[:-1] & inside[1:]).any(axis=0)
    if stops:
        seen |= inside[stops].any(axis=0)
    return seen


def inspect_route(graph, goals, yaw):
    position = (0., 0.)
    samples = [position]
    trace = [position]
    stops = []
    length = 0.
    for goal in goals:
        path = graph.path(position, goal)
        if not path or math.dist(path[-1], goal) > 160.:
            raise ValueError(f"观察点 {goal} 与实测路网不连通")
        while path:
            leg = batch_points([position, *path])
            if not leg:
                raise ValueError(f"通往 {goal} 的路段未前进")
            for point in leg:
                distance = math.dist(position, point)
                if distance > 0.:
                    steps = max(1, round(distance / 60.))
                    samples.extend(np.linspace(position, point, steps + 1)[1:])
                    length += distance
                    trace.append(point)
                position = point
            stops.append(len(samples)-1)
            # 批次终点可以是长路段内的插值点，此时下一批仍要去原端点。
            completed = len(leg) if position == path[len(leg)-1] else len(leg)-1
            path = path[completed:]
    seen = visible_nodes(samples, stops, graph.points, yaw)
    return dict(distance=round(length), stops=len(stops), visible=int(seen.sum()), nodes=len(seen),
                yaw=yaw, missed=np.flatnonzero(~seen).tolist(), path=[[round(x), round(y)] for x, y in trace])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, default=MAPS)
    parser.add_argument("--yaw", type=float, help="为各区指定同一测试角度，单位为度")
    parser.add_argument("--json", action="store_true", help="输出包含路径和未覆盖参考点的 JSON")
    args = parser.parse_args()
    rows = {}
    for site, goals in PATROLS.items():
        graph = TerrainGraph(TerrainAtlas.load(args.maps/(site+".npz"), site))
        yaw = HEADINGS[site] if args.yaw is None else args.yaw
        if not math.isfinite(yaw):
            parser.error("角度必须为有限数")
        row = rows[site] = inspect_route(graph, goals, yaw)
        if not args.json:
            print(f'{site}　{yaw:g}°　视野内 {row["visible"]}/{row["nodes"]} 个地标　'
                  f'路长 {row["distance"]}　预计停步 {row["stops"]} 次')
    if args.json:
        print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
