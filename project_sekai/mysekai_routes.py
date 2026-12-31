from __future__ import annotations

import heapq
import math


def foot(point, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    width = dx*dx + dy*dy
    fraction = ((point[0]-a[0])*dx + (point[1]-a[1])*dy) / width if width else 0.
    t = min(1., max(0., fraction))
    return (a[0]+t*dx, a[1]+t*dy), t


def simplify(path, radius=72.):
    """合并已通过的直线路段。每个中间点都必须靠近新线段，且不能在弯道上反向抄近路。"""
    if len(path) < 3:
        return path
    result = [path[0]]
    at = 0
    while at < len(path)-1:
        last = at+1
        for i in range(at+2, len(path)):
            if math.dist(path[at], path[i]) > 1650.:
                break
            previous = 0.
            for point in path[at+1:i]:
                nearest, projection = foot(point, path[at], path[i])
                if math.dist(point, nearest) > radius or projection < previous-.025:
                    break
                previous = projection
            else:
                last = i
                continue
            break
        result.append(path[last])
        at = last
    return result


def retreat_point(history):
    # 直路合并后路线可能只剩终点。受阻时从刚走过的轨迹沿原路后退，
    # 只使用当前连续直段，拒绝跨越刚经过的弯道或定位缺口。
    if len(history) < 2:
        return None
    end = history[-1]
    trace = [end]
    choices = []
    for point in reversed(history[:-1]):
        distance = math.dist(point, end)
        if distance > 365. or math.dist(point, trace[-1]) > 185.:
            break
        trace.append(point)
        if distance < 160.:
            continue
        if len(simplify(trace, radius=40.)) != 2:
            break
        choices.append(point)
    return min(choices, key=lambda p: abs(math.dist(p, end)-275.), default=None)


def short_retreat(history, detour):
    # 刚离开路口就被挡住时，不够常规退距。只有新路的第一段确实沿来路退出，
    # 且刚走过的整段都在这条短直路上，才允许退至本段起点，不沿推测方向延长。
    if len(history) < 3 or not 80. <= math.dist(history[0], history[-1]) < 160.:
        return None
    end = history[-1]
    first = next((p for p in detour if math.dist(end, p) >= 112.), None)
    if first is None or math.dist(end, first) > 365.:
        return None
    if any(math.dist(a, b) > 100. for a, b in zip(history, history[1:])):
        return None
    previous = 0.
    for point in reversed(history):
        nearest, t = foot(point, end, first)
        distance = math.dist(nearest, end)
        if t >= 1. or math.dist(nearest, point) > 40. or distance < previous-20.:
            return None
        previous = max(previous, distance)
    return history[0]


class GardenObstacles:
    """庭院家具可移动，只保留本次连续定位期间确实挡过路的位置。"""

    def __init__(self):
        self.centers = []

    def remember(self, here, goal):
        distance = math.dist(here, goal)
        if distance < 48.:
            return
        # 人物被挡住时停在家具边缘，障碍中心在前方，人物脚下必须仍可后退。
        center = tuple(a + (b-a)*118./distance for a, b in zip(here, goal))
        if not any(math.dist(p, center) < 95. for p in self.centers):
            self.centers.append(center)
            self.centers = self.centers[-8:]

    def next_point(self, here, goal):
        if not self.centers:
            return goal
        if any(math.dist(p, goal) < 140. for p in self.centers):
            return None

        def clear(a, b):
            for center in self.centers:
                # 同一组家具的碰撞区可能重合，允许从区内向外退出，不允许穿过圆心。
                radius = min(167., math.dist(center, a)-.5)
                if math.dist(foot(center, a, b)[0], center) < radius:
                    return False
            return True

        if clear(here, goal):
            return goal
        # 只连接相邻的短路段。每次实际走一步再按新位置重算，避免累计偏差把人拉回原障碍。
        nodes = [here, goal]
        for x, y in self.centers:
            if math.dist(foot((x, y), here, goal)[0], (x, y)) > 530.:
                continue
            for i in range(8):
                a = i*math.pi/4
                point = (x+282.*math.cos(a), y+282.*math.sin(a))
                if (math.dist(here, point) > 157. and math.dist(goal, point) > 129.
                        and all(math.dist(p, point) > 188. for p in self.centers)):
                    nodes.append(point)
        costs = {0: 0.}
        queue = [(0., 0, 0)]
        while queue:
            cost, at, first = heapq.heappop(queue)
            if cost > costs[at] or cost > math.dist(here, goal)+1050.:
                continue
            if at == 1:
                return nodes[first]
            for i, p in enumerate(nodes[1:], 1):
                candidate = cost + math.dist(nodes[at], p) + 55.
                if candidate < costs.get(i, math.inf) and clear(nodes[at], p):
                    costs[i] = candidate
                    heapq.heappush(queue, (candidate, i, first or i))
        return None


class TerrainGraph:
    """仅在已走通的图上寻路。无可达路径时返回空，不把画面中可见的陆地当成连通证明。"""

    def __init__(self, atlas):
        self.points = [(p.x, p.y) for p in atlas.poses]
        self.roads = sorted(atlas.edges)
        self.adjacency = [{} for _ in self.points]
        self.bends = set()
        self.congested = set()
        for a, b in self.roads:
            self.connect(a, b)
        # 不同实测行程可以在相同落脚点接合，禁止跨越未走过的河道或高差。
        for i, pt in enumerate(self.points):
            for j in range(i):
                if math.dist(pt, self.points[j]) < 86.:
                    self.connect(i, j)
        if atlas.site == "meadow":
            self._meadow_bend()

    def _meadow_bend(self):
        # 原野南侧两条测绘线都会擦过树根。只在路口和原来的两条边均吻合时，
        # 加入多次连续走通的内弯。弯道点只供寻路，不充当地标或新的观察点。
        anchors = [(-996, 1943), (-1515, 1582), (-1150, 1840), (-1332, 1717), (-1213, 1823), (-1419, 1675)]
        start, end, a, b, c, d = (self.nearest_node(p, tolerance=5.) for p in anchors)
        if None in (start, end, a, b, c, d):
            return
        if any(tuple(sorted(edge)) not in self.roads for edge in ((start, a), (a, b), (b, end), (c, d))):
            return
        # 仅连接实走顺序上的相邻点，不能按距离把弯道中段重新接到树下。
        previous = start
        for point in ((-1131., 1776.), (-1208., 1690.), (-1348., 1620.)):
            node = len(self.points)
            self.bends.add(node)
            self.points.append(point)
            self.adjacency.append({})
            self.connect(previous, node)
            self.roads.append((previous, node))
            previous = node
        self.connect(previous, end)
        self.roads.append((end, previous))
        self.congested.update(((a, b), (b, a), (c, d), (d, c)))

    def connect(self, a, b):
        cost = math.dist(self.points[a], self.points[b])
        self.adjacency[a][b] = self.adjacency[b][a] = cost

    def picture(self):
        return dict(nodes=[[round(x), round(y)] for x, y in self.points],
                    edges=[list(pair) for pair in self.roads])

    def nearest_node(self, goal, tolerance=160.):
        node = min(range(len(self.points)), key=lambda i: math.dist(goal, self.points[i]), default=None)
        if node is not None and math.dist(self.points[node], goal) <= tolerance:
            return node
        return None

    def nearest_lane(self, point):
        result = None
        for a, b in self.roads:
            projected, _ = foot(point, self.points[a], self.points[b])
            distance = math.dist(point, projected)
            if result is None or distance < result[0]:
                result = distance, projected, a, b
        return result

    def _plan(self, position, goal, forbidden):
        destination = self.nearest_node(goal)
        near = self.nearest_lane(position)
        if destination is None or near is None or near[0] > 320.:
            return None
        _, joint, a, b = near
        distances, parents, queue = {}, {}, []
        # 人物可能还站在刚判为受阻的边上。此时从最近的端点退回，不能把另一端当成免费起点。
        seeds = {a, b}
        if (a, b) in forbidden or (b, a) in forbidden:
            seeds = {min((a, b), key=lambda i: math.dist(position, self.points[i]))}
        for i in seeds:
            distances[i] = math.dist(self.points[i], joint)
            parents[i] = None
            heapq.heappush(queue, (distances[i], i))
        while queue:
            cost, node = heapq.heappop(queue)
            if cost > distances[node]:
                continue
            if node == destination:
                chain = []
                while node is not None:
                    chain.append(node)
                    node = parents[node]
                return near, chain[::-1]
            for j, distance in self.adjacency[node].items():
                if (node, j) in forbidden or (j, node) in forbidden:
                    continue
                # 树根附近增加约一个短路段的寻路代价。内弯确实受阻时仍保留原路，实际路程不加价。
                alternative = cost + distance + (160. if (node, j) in self.congested else 0.)
                if alternative < distances.get(j, math.inf):
                    parents[j] = node
                    distances[j] = alternative
                    heapq.heappush(queue, (alternative, j))
        return None

    def approach_nodes(self, position, goal, *, forbidden=()):
        # 从终点逆序返回实际寻路经过的节点和路程，不能用附近未连通的地标代替。
        result = self._plan(position, goal, forbidden)
        if result:
            _, chain = result
            distance = 0.
            for i in range(len(chain)-1, 0, -1):
                a, b = chain[i], chain[i-1]
                distance += self.adjacency[a][b]
                yield distance, self.points[b]

    def path(self, position, goal, *, forbidden=()):
        result = self._plan(position, goal, forbidden)
        if not result:
            return []
        near, chain = result
        # 障碍旁的两条实测小径可能仅隔一个身位，不能把绕行的拐点再次合并到封闭路上。
        tight = forbidden or not self.bends.isdisjoint(chain)
        return simplify([position, near[1]] + [self.points[i] for i in chain], radius=20. if tight else 72.)[1:]

    def avoid_boxes(self, position, goal, path, boxes, *, forbidden=()):
        """对已确认挡路的工具箱，寻找一条同样实测通过、绕行代价有限的道路。"""
        def near_path(center, waypoints):
            return min((math.dist(center, foot(center, a, b)[0])
                        for a, b in zip([position]+waypoints, waypoints)), default=math.inf)

        obstacles = [p for p in boxes if min(math.dist(p, position), math.dist(p, goal)) > 120.]
        if not any(near_path(p, path) < 113. for p in obstacles):
            return path
        # 箱子比一个节点宽，同处可能叠有几次实测轨迹。以箱子为中心暂时封闭相邻的所有边。
        closed = set(forbidden)
        for i, adjacent in enumerate(self.adjacency):
            for j in adjacent:
                if i < j and any(math.dist(p, foot(p, self.points[i], self.points[j])[0]) < 123.
                                 for p in obstacles):
                    closed.add((i, j))
        detour = self.path(position, goal, forbidden=closed)
        if not detour or any(near_path(p, detour) < 107. for p in obstacles):
            return path

        def distance(waypoints):
            return sum(math.dist(a, b) for a, b in zip([position]+waypoints, waypoints))

        return detour if distance(detour) < distance(path)+1260. else path

    def blocked_edge(self, position, goal, *, forbidden=()):
        result = self._plan(position, goal, forbidden)
        if not result:
            return None
        near, chain = result
        # 路口处离角色最近的常常是身后那条路。按出发方向找前方第一条未通过的路段。
        if math.dist(position, self.points[chain[0]]) > 85.:
            return tuple(sorted(near[2:]))
        for a, b in zip(chain, chain[1:]):
            if math.dist(position, self.points[b]) > 85.:
                return tuple(sorted((a, b)))
        return None

    def blocked_lanes(self, position, edge, heading):
        # 不同次测绘可能沿同一路径留下多条边。只合并同方向且穿过碰撞前方
        # 同一小段的实测道路，保留交叉路、身后回路和相邻但不同的通道。
        if heading is None:
            return {edge}
        dx, dy = heading
        ahead = [(position[0]+d*dx, position[1]+d*dy) for d in (75., 145.)]

        def overlaps(pair):
            a, b = (self.points[i] for i in pair)
            length = math.dist(a, b)
            along = abs((b[0]-a[0])*dx + (b[1]-a[1])*dy)
            if length < 86. or along < .94*length:
                return False
            for point in ahead:
                nearest, t = foot(point, a, b)
                if not 0. < t < 1. or math.dist(point, nearest) > 40.:
                    return False
            return True

        if not overlaps(edge):
            return {edge}
        return {edge} | {tuple(sorted(pair)) for pair in self.roads if overlaps(pair)}
