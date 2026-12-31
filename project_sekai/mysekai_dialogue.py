"""自宅对话的跳过、逐句翻页与失效恢复。"""
from __future__ import annotations

from collections import Counter

import cv2

from .mysekai_pages import dialogue_text


def talk_input(task, point, action):
    # 点击回执丢失时，菜单可能已经打开。下一步必须重新看画面，不能直接重复上次的输入。
    task.check()
    try:
        if point is None:
            task.device.checked_back()
        else:
            task.device.tap(*point)
    except InterruptedError:
        raise
    except (RuntimeError, OSError) as error:
        task.check()
        task.log(f"家园{action}回执异常，重新确认当前页面（{error}）")
        task.event("talk_input_error", action=action, error=str(error))


class GardenDialogue:
    def __init__(self, task):
        self.task = task
        self.attempts = Counter()
        self.speakers = []
        self.verified = False
        self.paging = False
        self.last_body = None
        self.same_line = 0
        self.deadline = min(task.deadline, task.clock() + 76.)

    def state(self, frame):
        if self.task.pages.garden(frame):
            return "garden"
        return self.task.pages.talk_page(frame)

    def next_action(self, page, frame):
        # 所有上限属于这一段对话。页面切换、回执异常或退回上一层都不能重置重试次数。
        tries = self.attempts
        if page == "confirm":
            if tries["确认跳过"] < 2 and not self.paging:
                return "确认跳过", (760, 424)
            self.paging = True
            if not tries["取消跳过"]:
                return "取消跳过", (520, 424)
        elif page in ("skip", "close"):
            if page == "skip" and tries["选择跳过"] < 2 and not self.paging:
                return "选择跳过", (1154, 149)
            self.paging = True
            # 这里的 ESC 可能没有反应，优先用已经确认过的右上角叉。
            if tries["收起对话菜单"] < 2:
                return "收起对话菜单", (1253, 27)
        elif page == "line":
            if not self.paging and not tries["选择跳过"] and tries["打开对话菜单"] < 2:
                return "打开对话菜单", (1232, 48)
            self.paging = True
            body = dialogue_text(frame)
            same = (self.last_body is not None
                    and cv2.countNonZero(cv2.absdiff(self.last_body, body)) < max(55, cv2.countNonZero(body) * .15))
            self.same_line = self.same_line + 1 if same else 0
            self.last_body = body
            if self.same_line < 2 and tries["翻页"] < 25:
                return "翻页", (1080, 616) if not same else (640, 594)
        # 只对完整复核的对话页面尝试一次返回，不在庭院、转场或未知弹窗发送 ESC。
        if page in ("confirm", "skip", "close", "line") and not tries["返回对话"]:
            return "返回对话", None
        return None

    def finish(self, retry_open):
        task = self.task
        garden_since = None
        while task.clock() < self.deadline:
            page, frame = task.wait(self.state, "人物对白、跳过菜单或庭院",
                                    timeout=self.deadline-task.clock(), dismiss_panels=True)
            if page == "garden":
                if self.verified:
                    return self.speakers
                # 交谈键可能恰好失效。先给镜头切换留出时间，再用当前定位标和按钮重试一次。
                if garden_since is None:
                    garden_since = task.clock()
                if task.clock() - garden_since < 1.4:
                    task.pause(.2)
                    continue
                if not self.attempts["重新交谈"] and retry_open():
                    self.attempts["重新交谈"] += 1
                    garden_since = None
                    continue
                task.event("talk_missed", action="未进入角色对话，继续寻人")
                task.log("对话未打开，已确认仍在庭院，继续寻找其他角色")
                return None

            self.verified = True
            speaker = task.pages.speaker(frame)
            if speaker and speaker not in self.speakers and task.pages.speaker(task.previous_frame) == speaker:
                self.speakers.append(speaker)
            result = self.next_action(page, frame)
            if result is None:
                # 最后一次请求可能仍在处理。继续接纳庭院或确实推进的新台词，不再反复点原页。
                task.pause(.5)
                continue
            action, point = result
            self.attempts[action] += 1
            task.check()
            if task.clock() >= self.deadline:
                break
            talk_input(task, point, action)
            task.event("dialogue", action=action, page=page, speaker=speaker, attempt=self.attempts[action])
            if self.attempts[action] > 1 or self.paging or point is None:
                task.log(f"家园对话复查后尝试{action}（第 {self.attempts[action]} 次）")
            task.pause(.62 if page == "line" or page == "confirm" else .38)
        raise TimeoutError("家园单次对话超过等待上限")
