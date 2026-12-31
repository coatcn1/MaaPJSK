"""为 MySEKAI 的实测道路筛选可跨帧重现的地标。输入、输出均只含几何和特征描述。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_sekai.mysekai_atlas import Features, TerrainAtlas, rotation
from project_sekai.mysekai_patrol import PATROLS


def persistent_points(atlas, index, budget):
    pose, view = atlas.poses[index], atlas.features[index]
    if len(view) <= budget:
        return view
    distance = np.linalg.norm(view.points, axis=1)
    priority = np.maximum(0., 1.-distance/1300.)
    neighbours = sorted(range(len(atlas.poses)), key=lambda i: pose.distance(atlas.poses[i]))
    for i in [i for i in neighbours if 85. <= pose.distance(atlas.poses[i]) <= 610.][:4]:
        other, key = atlas.features[i], atlas.poses[i]
        if len(other) < 2:
            continue
        matches = cv2.BFMatcher().knnMatch(view.vectors, other.vectors, k=2)
        pairs = [(m.queryIdx, m.trainIdx, m.distance) for m, n in matches
                 if m.distance < n.distance*.88 and m.distance < .52]
        if not pairs:
            continue
        a, b, scores = np.asarray(pairs).T
        a, b = a.astype(int), b.astype(int)
        projection = other.points[b] @ rotation(key.yaw - pose.yaw).T + pose.local(key.x, key.y)
        stable = np.linalg.norm(projection-view.points[a], axis=1) < 23.
        priority[a[stable]] += 2.-scores[stable]
    # 保留整个视野的分布，避免所有预算都花在一片叶子或单个高对比度细节上。
    order = np.argsort(-priority, kind="stable")
    cells = np.floor(view.points/88.).astype(int)
    used = {}
    for i in order:
        cell = tuple(cells[i])
        count = used.get(cell, 0)
        priority[i] /= 1.+count*.43
        used[cell] = count+1
    keep = np.argsort(-priority, kind="stable")[:budget]
    return Features(view.points[keep], view.vectors[keep])


def compact(source, site, limit=232):
    result = TerrainAtlas(site)
    for i, pose in enumerate(source.poses):
        # 落地点需要跨不同视角和天气估计旋转，保留较密的地标。
        count = limit*2 if abs(pose.x)+abs(pose.y) < 300 else limit
        result.add(pose, persistent_points(source, i, count))
    result.edges.update(source.edges)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--site", action="append", choices=list(PATROLS))
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("请保留原始定位地图，使用不同的输出目录")
    for site in args.site or PATROLS:
        filename = site + ".npz"
        raw = TerrainAtlas.load(args.source/filename, site)
        target = args.output/filename
        # 海岸水波重复、可依赖的沙地纹理少，需要比草地更密的静态特征。
        compact(raw, site, 362 if site == "beach" else 232).save(target, compact=True)
        check = TerrainAtlas.load(target, site)
        if check.edges != raw.edges or check.poses != raw.poses:
            raise ValueError("压缩地图后道路或地标位置发生变化")
        print(site, len(check.poses), target.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
