from __future__ import annotations

import math

from .mysekai_atlas import (NORMAL, OVERHEAD, Pose, TerrainAtlas, TerrainCamera,
                             edge_translation, register, track_translation)
from .mysekai_motion import MapMemoryError
from .mysekai_pages import PageWaitTimeout, field_hud
from .mysekai_vision import dash_state


def long_stretch(position, goals, *, running):
    # 在原野往返同一段直路，跑步松杆后仍可能走出约 250 个地面单位。
    # 距离短或绕行幅度大的路段不全速跑。已在跑步时不用为每个观察点反复切换。
    direct = math.dist(position, goals[-1])
    if direct < (470. if running else 1070.):
        return False
    length = sum(math.dist(a, b) for a, b in zip([position, *goals], goals))
    return length <= direct*1.13


def dash_lever(distance, *, straight, precise, final, sparse=False):
    # 同一直路实测，跑步键打开时推幅 47 的速度与正常步行相近，25 可降至约一半。
    # 到急转弯前先收杆，让角色沿已走过的小路转向，避免按跑步速度切过桥头或树根。
    if precise and distance < 175.:
        return 25
    # 浅海可能只剩岸边一块石头。转弯后距终点只剩几步时也不再突然加速，
    # 缩短两帧间位移，避免最后一处可识别的岸边地标滑出画面。
    if not straight or sparse or distance < (410. if final else 390.):
        return 47
    return 135


class TerrainTracker:
    """以落地匹配确定位置和朝向，用相邻帧跟踪，沿途重新匹配底图消除累计偏移。"""

    def __init__(self, atlas, camera=None):
        self.atlas = atlas
        self.camera = camera or TerrainCamera(OVERHEAD)
        self.station_zoom = (atlas.site == "ruins" and self.camera.projection != OVERHEAD
                             and .92 <= self.camera.projection.sy/NORMAL.sy <= 1.08)
        self.pose = None
        self.last = None
        self.last_frame = None
        self.since_fix = 0.
        self.flow_steps = 0
        self.unit = 1.
        self.support = 0
        self.source = None

    def anchor(self, frame, *, landing=True):
        view = self.camera.extract(frame)
        fix = self.atlas.locate(view, landing=landing, station_zoom=self.station_zoom,
                                extra_headings=landing and self.camera.projection == OVERHEAD)
        if not fix:
            return None
        self.pose = fix.pose
        self.last = view
        self.last_frame = frame
        self.unit = fix.scale
        self.since_fix = 0.
        self.flow_steps = 0
        self.support = fix.support
        self.source = "map"
        return self.pose

    def follow(self, frame, max_shift, direction):
        # 只在沿已测路段行走时省去连续建图，最多连续五帧，保留原先的底图校正距离。
        if (self.pose is not None and self.last_frame is not None and self.camera.projection == OVERHEAD
                and self.since_fix < 545. and self.flow_steps < 5):
            flow = self.camera.ground_flow(self.last_frame, frame, max_shift/self.unit, direction)
            if flow is not None:
                dx, dy = flow.pose.x*self.unit, flow.pose.y*self.unit
                distance = math.hypot(dx, dy)
                if self.since_fix + distance < 650.:
                    self.flow_steps += 1
                    self.since_fix += distance
                    self.pose = Pose(*self.pose.world(dx, dy), self.pose.yaw)
                    self.last_frame = frame
                    self.support, self.source = flow.support, "flow"
                    return self.pose
        return self.update(frame, max_shift, direction=direction)

    def update(self, frame, max_shift, *, settle=False, direction=None):
        if self.pose is None or self.last is None:
            return None
        moving = not settle and direction is not None
        if self.flow_steps:
            # 光流没有生成描述子。撤回到完整配准时必须从最后确认的画面重建，不能重算这段位移。
            self.last = self.camera.extract(self.last_frame, moving=moving)
            self.flow_steps = 0
        view = self.camera.extract(frame, moving=moving)
        roof = self.station_zoom and math.hypot(self.pose.x-1610., self.pose.y-1210.) < 720.
        overhead = self.camera.projection == OVERHEAD
        found = register(self.last, view, heading=0., max_shift=max_shift/self.unit, minimum=11,
                         direction=direction if overhead else None,
                         max_scale_error=.27 if roof else .077)
        if found and roof and not .63 <= found.scale*self.unit <= 1.055:
            found = None
        if found and direction and found.support < 45:
            u, v = found.pose.x, found.pose.y
            along = u*direction[0]+v*direction[1]
            lateral = u*direction[1]-v*direction[0]
            if along < -47 or abs(lateral) > max(82., .78*along):
                found = None
        if found is None:
            found = track_translation(self.last, view, max_shift, direction)
        detail = False
        if (found is None and settle and direction and overhead and self.since_fix < 1500.):
            # 只有本次移动已松杆时才计算额外的双向匹配，不延迟行走中的截图和急停。
            found = edge_translation(self.last_frame, frame, max_shift, direction)
            if found and self.since_fix >= 1000. and (found.support < 55 or found.span < 360.):
                found = None
            detail = found is not None
        if found:
            distance = math.hypot(found.pose.x, found.pose.y) * self.unit
            hint = Pose(*self.pose.world(found.pose.x*self.unit, found.pose.y*self.unit), self.pose.yaw)
        else:
            distance = 0.
            hint = self.pose
        if settle or not found or self.since_fix + distance > 650. or roof:
            fix = self.atlas.locate(view, prior=hint, limit=4 if settle else 2, station_zoom=roof)
            # 树冠下只露出少量地标。若相邻帧有充分证据表明人物已停稳，不能被弱匹配拉到另一条路上。
            still = (settle and found and not roof and distance < 20. and found.support >= 65)
            if still and fix and fix.support < 40 and hint.distance(fix.pose) > 35.:
                fix = None
            if (fix and self.pose.distance(fix.pose) < max_shift+12
                    and (not found or hint.distance(fix.pose) < 90.)):
                self.pose, self.last = fix.pose, view
                self.last_frame = frame
                self.support, self.source = fix.support, "map"
                if roof:
                    self.unit = fix.scale
                self.since_fix = 0.
                return self.pose
        if not found or (roof and abs(found.scale-1.) > .077):
            self.support, self.source = 0, None
            return None
        self.last, self.pose, self.last_frame = view, hint, frame
        self.support, self.source = found.support, "edge" if detail else "tracking"
        self.since_fix += distance
        return self.pose


class GardenTracker(TerrainTracker):
    """用本次庭院的视野建立临时地图。家具、站位和访客每次都可能不同，不跨次载入。"""

    def __init__(self):
        super().__init__(TerrainAtlas("garden"), TerrainCamera(NORMAL))

    def anchor(self, frame, *, landing=True):
        view = self.camera.extract(frame)
        if len(view) < 45:
            return None
        if self.pose is None:
            self.pose = Pose(0., 0., 0.)
            self.support = len(view)
        else:
            # 对话、转头后可能已换朝向，不能继续按原先的摇杆方向走。
            change = register(self.last, view, max_shift=155., minimum=24)
            if not change:
                return None
            self.pose = self.pose.compose(change.pose)
            self.support = change.support
        self.last, self.source = view, "garden"
        self.atlas.add(self.pose, view)
        self.since_fix = 0.
        return self.pose

    def update(self, frame, max_shift, *, settle=False, direction=None):
        pose = super().update(frame, max_shift, settle=settle, direction=direction)
        if pose and settle and all(pose.distance(p) > 188. for p in self.atlas.poses):
            self.atlas.add(pose, self.last)
        return pose


class FieldNavigator:
    """固定目标的连续摇杆控制。只在定位有效且画面正常时保持接触，停步后才允许交互。"""

    def __init__(self, task, atlas, *, camera=None, observe=None):
        if task.site == "garden" and atlas is None:
            self.tracker = GardenTracker()
        elif atlas is None or task.site != atlas.site or task.site == "garden":
            raise ValueError("当前场景与野外地图不符")
        else:
            self.tracker = TerrainTracker(atlas, camera)
        self.task = task
        self.observe = observe
        self.speed = 305.
        self.dash_speed = 580.
        self.allow_dash = False
        self.temporary_dash = False
        self.last_stop = None
        self.last_path = ()
        self.blocked_heading = None

    @property
    def pose(self):
        return self.tracker.pose

    def locate(self, *, landing=True):
        task = self.task
        deadline = min(task.deadline, task.clock() + 6.)
        _, frame = task.wait(task.on_site, "家园定位", timeout=6, dismiss_panels=True, receipts=True)
        pose = self.tracker.anchor(frame, landing=landing)
        if (pose is None and landing and self.tracker.camera.projection == OVERHEAD
                and task.site != "garden" and deadline-task.clock() >= 1.):
            # 传送后角色与水纹可能短暂挡住地标。原地再看一对新帧，不给关闭弹窗、
            # 转镜头或传送追加次数，也不拿上一次成功的坐标代替这次定位。
            task.event("landing_recheck")
            task.log("传送点地标暂时不足，原地重新确认位置和朝向")
            task.pause(.25)
            remaining = deadline-task.clock()
            if remaining > 0.:
                try:
                    _, frame = task.wait(task.on_site, "复核传送点", timeout=remaining)
                except PageWaitTimeout:
                    # 可选复查没等到场景时，交回原有的换区重定位流程。用户停止与总超时仍优先。
                    task.check()
                else:
                    pose = self.tracker.anchor(frame, landing=True)
        if pose is None:
            task.event("location_lost", landing=landing)
            return None
        task.event("position", pose=pose.data(), support=self.tracker.support, scale=round(self.tracker.unit, 3))
        self._terrain(frame, pose)
        if self.observe:
            self.observe(frame, pose, self.tracker.source, self.tracker.support)
        return pose

    def _terrain(self, frame, pose):
        footprint = getattr(self.task, "footprint", None)
        if footprint is not None:
            footprint.observe(self.task.site, frame, pose, self.tracker.camera, self.tracker.unit)

    def _record(self, frame, pose, route):
        row = dict(pose=pose.data(), source=self.tracker.source, support=self.tracker.support,
                   t=round(self.task.clock()-self.task.started, 2))
        route.append(row)
        self._terrain(frame, pose)
        if self.observe:
            self.observe(frame, pose, self.tracker.source, self.tracker.support)

    def _pace(self, wanted, frame):
        task = self.task
        before = dash_state(frame)
        # 用户自己打开的跑步不由巡路接管。两帧不一致时不能切换，也不能凭单帧清除恢复责任。
        if before is None or dash_state(task.previous_frame) is not before:
            if self.temporary_dash:
                raise RuntimeError("无法确认跑步按钮状态，已停止移动")
            return False, frame
        if before is False:
            self.temporary_dash = False
        if before is wanted or not wanted and not self.temporary_dash:
            return before, frame
        task.foreground()
        fresh = task.sample()
        if fresh is None or not task.on_site(fresh) or dash_state(fresh) is not before:
            raise RuntimeError("野外场景或跑步按钮发生变化，未切换步速")
        task.check()
        task.device.tap(952, 629)
        task.pause(.12)
        _, result = task.wait(lambda f: task.on_site(f) and dash_state(f) is wanted, "跑步按钮切换", timeout=4)
        self.temporary_dash = wanted
        task.event("pace", running=wanted)
        return wanted, result

    def walk_again(self):
        if self.temporary_dash:
            _, frame = self.task.wait(self.task.on_site, "恢复步行", timeout=4)
            self._pace(False, frame)

    def travel(self, points, *, radius=84, seconds=9., observe_target=None, picking_up=False):
        task, tracker = self.task, self.tracker
        self.last_path = ()
        self.blocked_heading = None
        if not points or self.pose is None or task.site != tracker.atlas.site:
            raise RuntimeError("未定位或没有可用路径，拒绝推摇杆")
        if not 0.1 <= seconds <= 10. or not 30 <= radius <= 210:
            raise ValueError("行走时长或到达半径越界")
        goals = [(float(x), float(y)) for x, y in points]
        if not all(math.isfinite(x+y) and abs(x)+abs(y) < 60000 for x, y in goals):
            raise ValueError("行走目标位置无效")
        _, frame = task.wait(task.on_site, "地图路线起点", timeout=6, dismiss_panels=True, receipts=True)
        running = False
        straight = False
        if task.site != "garden" and tracker.camera.projection == OVERHEAD:
            cruising = self.allow_dash and observe_target is not None and radius >= 84. and not picking_up
            straight = cruising and long_stretch((self.pose.x, self.pose.y), goals, running=self.temporary_dash)
            wanted = cruising and (self.temporary_dash or straight)
            running, frame = self._pace(wanted, frame)
        if not tracker.update(frame, 115., settle=True):
            self.last_stop = "lost"
            task.event("location_lost", landing=False, pose=self.pose.data())
            return self.last_stop
        route = []
        # 徒手采集和拾取最后几步要对准很小的物体。只对俯拍、单目标且不再扫描新目标的微调生效。
        precise = (radius <= 45 and len(goals) == 1 and observe_target is None
                   and tracker.camera.projection == OVERHEAD and task.site != "garden")
        self._record(frame, self.pose, route)
        previous_pose = self.pose
        current = 0
        while current < len(goals) and math.hypot(*self.pose.local(*goals[current])) < radius:
            current += 1
        if current >= len(goals):
            self.last_stop = "arrived"
            return self.last_stop
        task.foreground()
        task.check()
        began = last_good = last_advance = last_fg = task.clock()
        deadline = min(task.deadline, began + seconds)
        reason = "segment"
        direction = None
        lever = 0
        released = False
        low_memory = False
        gap = None
        # 花田存在相隔约一屏的重复草纹。全速跑步时若一秒没有新位置，即便在旧位置附近
        # 找到局部匹配，也可能已经越过整块草地。超出可追踪距离时只松杆，交给传送点重新定位。
        monitor = task.site != "garden" and tracker.camera.projection == OVERHEAD
        interval = .58 if running else .85
        try:
            task.device.joystick_down()
            task.pause(.055)
            while task.clock() < deadline:
                task.check()
                if monitor and direction is not None and task.clock()-last_good > interval:
                    gap, reason = task.clock()-last_good, "lost"
                    break
                dx, dy = self.pose.local(*goals[current])
                length = math.hypot(dx, dy)
                # 松开到人物停稳有惯性和采样延迟。先预判刹车位置，是否到达由松手后的定位决定。
                final = current == len(goals)-1
                threshold = radius if final else 112
                if running and last_good-began >= .10:
                    speed = self.dash_speed if lever == 135 else lever*7.
                    brake = speed * (.35 if precise else .44 if final else .33)
                    threshold = max(threshold, min(284., brake if last_good-began > .27 else speed*.2))
                elif precise and last_good-began >= .10:
                    # 近身时等到第二个移动样本常会跨过物品。普通步速下首帧先估计短步，
                    # 走起来后按实测速率和约两帧的惯性预留刹车距离，到达与否只认松杆后的配准。
                    threshold = 62. if last_good-began <= .27 else min(125., max(98., self.speed*.34))
                elif last_good-began > .27:
                    threshold = max(threshold, self.speed * (.45 if final else .4))
                if length <= threshold:
                    current += 1
                    if current == len(goals):
                        reason = "arrived"
                        break
                    continue
                heading = (dx/length, dy/length)
                amplitude = 135
                if running:
                    sparse = tracker.since_fix > 790. and tracker.support < 80
                    amplitude = dash_lever(length, straight=straight, precise=precise, final=final, sparse=sparse)
                if direction is None or math.dist(direction, heading) > .092 or lever != amplitude:
                    if task.clock() >= deadline:
                        break
                    if monitor and direction is None:
                        last_good = max(last_good, task.clock()-.055)
                    task.device.joystick_move(round(amplitude*heading[0]), round(amplitude*heading[1]))
                    lever = amplitude
                    direction = heading
                # 识别地面和素材也占用采样间隔。只补不足的部分，避免越过短暂可见的目标。
                task.pause(max(.018, .105-(task.clock()-last_good)))
                frame = task.sample()
                if frame is None or not field_hud(frame):
                    reason = "scene"
                    break
                now = task.clock()
                if now - last_fg >= .95:
                    task.foreground()
                    last_fg = task.clock()
                dt = now-last_good
                if monitor and task.clock()-last_good > interval:
                    gap, reason = task.clock()-last_good, "lost"
                    break
                limit = min(470., 72.+dt*(775. if running else 490.))
                try:
                    if (observe_target is not None and radius >= 84. and task.site != "garden"
                            and tracker.camera.projection == OVERHEAD and length > 270.):
                        pose = tracker.follow(frame, limit, direction)
                    else:
                        pose = tracker.update(frame, limit, direction=direction)
                except MapMemoryError:
                    # 不持杆重试，沿用丢定位后的时距上限和停步复核，不能直接续走旧方向。
                    low_memory, reason = True, "lost"
                    break
                if pose is None:
                    if dt > .30:
                        reason = "lost"
                        break
                    continue
                last_good = now
                self._record(frame, pose, route)
                # 离线复核只重放当时发出的摇杆方向，不能从下一张截图的真实位置反推方向。
                route[-1]["joystick"] = [round(lever*direction[0]), round(lever*direction[1])]
                route[-1]["interval"] = round(dt, 3)
                if running:
                    route[-1]["lever"] = lever
                if observe_target and observe_target(frame, pose):
                    reason = "target"
                    break
                distance = previous_pose.distance(pose)
                if distance >= 36:
                    duration = now - last_advance
                    if .12 <= duration <= .6:
                        if running and lever == 135:
                            self.dash_speed = .75*self.dash_speed + .25*min(715., max(420., distance/duration))
                        elif not running:
                            self.speed = .75*self.speed + .25*min(440., max(145., distance/duration))
                    previous_pose, last_advance = pose, now
                if now-last_advance > .82:
                    reason = "blocked"
                    break
        finally:
            # 停止、截止、截图失败、前台变化和摇杆回执异常都要先抬起，未确认抬起时不再导航。
            task.device.joystick_up()
            released = True
        released_at = task.clock()
        elapsed = released_at-began
        task.check()
        if low_memory:
            task.event("tracking_memory", released=released)
            task.log("家园地标提取内存不足，已松杆，改用分块定位复核")
        if reason == "scene":
            # 行走中的一帧可能只拍到横幅淡入或空白转场。它只触发松杆，不能用来
            # 判定获得了物品或决定关闭哪个面板，后续输入一律由松杆后的新帧决定。
            task.event("scene_recheck", released=released, pose=self.pose.data(), deferred=True)
            task.log("家园行走画面被遮挡，已松开摇杆，重新检查提示和位置")
        if monitor and gap is None and direction is not None and released_at-last_good > interval:
            gap, reason = released_at-last_good, "lost"
        if gap is not None:
            task.event("tracking_gap", seconds=round(gap, 2), running=running)
            # 即使不能沿用刚才的位置，也要复核游戏侧已结束移动，再交回传送恢复。
            task.wait(task.on_site, "定位中断后的松杆", timeout=7, receipts=True,
                      dismiss_panels=True, verify_stick=True)
        else:
            task.pause(.17)
            start = len(task.report["events"]) if reason == "scene" else None
            _, frame = task.wait(task.on_site, "松开摇杆", timeout=7, receipts=True,
                                 dismiss_panels=True, verify_stick=True)
            settled = tracker.update(frame, 390. if running else 310., settle=True, direction=direction)
            # 遮挡或丢定位后，只靠相邻帧的平移不足以证明位置。未重新对上地图或
            # 双向地面特征前，不把这张图写入足迹，也不向沿途观察者发布新坐标。
            needs_fix = reason in ("lost", "scene")
            if settled is None or (needs_fix and tracker.source not in ("map", "edge")):
                reason = "lost"
            else:
                self._record(frame, settled, route)
                if needs_fix:
                    # 提示自行消失或关闭面板不算获得物品，只认松杆后双帧确认的提示。
                    received = start is not None and any(
                        e["kind"] == "reward" for e in task.report["events"][start:])
                    reason = "receipt" if received else "recovered"
                elif reason == "arrived" and math.hypot(*settled.local(*goals[-1])) > radius:
                    reason = "overshoot"
        self.last_stop = reason
        self.last_path = tuple(tuple(row["pose"][:2]) for row in route)
        if reason == "blocked" and direction is not None:
            # 弯道终点可能在另一侧，障碍只取松杆前实际推过的方向。
            self.blocked_heading = self.pose.vector(*direction)
        task.event("route", path=route, goal=list(goals[-1]), waypoints=goals, reached=current,
                   seconds=round(elapsed, 2), released=released, reason=reason, running=running)
        return reason
