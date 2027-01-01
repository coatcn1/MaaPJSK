from __future__ import annotations

from datetime import datetime
import json
import hashlib
from pathlib import Path
import re
import time
import unicodedata
from uuid import uuid4

import cv2
import numpy as np

from .ad_android import ad_focus, task_pair
from .ad_playback import AdPlayback, PLAYER_ACTIVITIES, STORE, is_player
from .device import DeviceReadError, navigation_read, navigation_request
from .diagnostics import write_json as _write_json, make_directory
from .login_popup import (date_update_ok, dialog_bounds, menu_back_visible, new_data_notice,
                          reward_popup, same_content)
from .navigator import ENTRY_RESTART_AFTER
from .ocr import LineOcr
from .song_identity import read_image, write_image
from .title_screen import title_screen_visible
from .uu_game_start import GAME, GAME_ACTIVITIES, focused_app


REWARD_POINT = (249, 328)
WATCH_POINT = (760, 542)
REWARD_NOTICE_POINT = (1100, 535)
MAX_AD_STARTS = 7


def loading_spinner(frame):
    crop = cv2.cvtColor(frame[618:710, 1185:1269], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(crop, (0, 0, 235), (179, 50, 255))
    circles = 0
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, width, height = cv2.boundingRect(contour)
        radius = np.hypot(x + width / 2 - 39, y + height / 2 - 44)
        if 3 <= width <= 12 and 3 <= height <= 12 and 16 <= radius <= 36:
            circles += 1
    return circles >= 4


class AdRewardPages:
    def __init__(self, config_path: Path, ocr_root: Path, *, navigator=None):
        self.config_path = Path(config_path).resolve()
        config = json.loads(self.config_path.read_text(encoding="utf-8-sig"))
        if config.get("screen") != [1280, 720] or not .8 <= config.get("threshold", 0) < 1:
            raise ValueError("广告模板环境或门槛无效，请重新采样本机页面")
        self.threshold = config["threshold"]
        self.anchors = {}
        for name, spec in config["anchors"].items():
            path = self.config_path.parent / spec["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != spec.get('sha256'):
                raise ValueError(f"广告模板哈希不符，请重新生成：{name}")
            self.anchors[name] = (read_image(path), tuple(spec["box"]))
        required = {"ad_home", "ad_map", "ad_street", "ad_cm", "ad_rewards", "ad_watch_question", "ad_watch_start"}
        required |= {"ad_map_return", "ad_world_map"}
        if not required <= self.anchors.keys():
            raise ValueError("广告模板不完整，请先生成本机广告任务模板")
        self.ocr = LineOcr(ocr_root)
        self.navigator = navigator

    def matches(self, frame, name):
        anchor = self.anchors.get(name)
        # 旧采样配置可以缺少新增的可选问题；缺失不能提供观看确认依据。
        if anchor is None:
            return False
        template, (x1, y1, x2, y2) = anchor
        crop = frame[y1:y2, x1:x2]
        if crop.shape != template.shape:
            return False
        score = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)[0, 0]
        return bool(np.isfinite(score) and score >= self.threshold)

    def text_is(self, frame, box, expected, *, minimum=.8):
        reading = self.ocr.read(frame, box)
        return reading.confidence >= minimum and re.sub(r"\s+", "", reading.text) == expected

    def incomplete_notice(self, frame, bounds):
        # 与返回标题提示共用标准单按钮框，但首行横跨整个弹窗，第二行只有「した。」。
        if (abs(bounds[0] - 248) > 5 or abs(bounds[1] - 472) > 5
                or not all(name in self.navigator.templates
                           and self.navigator.match(frame, name)[0] < self.navigator.threshold
                           for name in ("life_hud", "playing"))):
            return False
        return (self.text_is(frame, (294, 306, 986, 337),
                             "CM視聴を完了できなかったため、報酬を受け取ることができませんで", minimum=.9)
                and self.text_is(frame, (600, 335, 680, 365), "した。", minimum=.9)
                and date_update_ok(frame, self.ocr) and not title_screen_visible(frame, self.navigator))

    def bonus_received(self, frame):
        # 体力到账只显示一行窄横幅。上下边缘、暗色遮罩和原 CM 按钮都要存在，不接管回复询问或道具确认。
        if not self.matches(frame, "ad_rewards"):
            return False
        red = frame[:, :100, 2]
        if (np.median(red[301:304]) - np.median(red[312:315]) < 40
                or np.median(red[420:423]) - np.median(red[404:407]) < 40):
            return False
        sides = np.hstack((frame[314:407:4, :250:4], frame[314:407:4, -250::4]))
        if np.mean((sides[:, :, 0].astype(np.int16) - sides[:, :, 2] >= 16) & (sides.max(axis=2) < 180)) < .8:
            return False
        line = self.ocr.read(frame, (452, 337, 828, 384))
        text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", line.text))
        # 日文字模中的浊点与半浊点偶尔混淆，容差只给这两个音节，数量与已完成的动词必须完全一致。
        return line.confidence >= .9 and re.fullmatch(r"ライ[ブプ][ボポ]ーナスを5回復しました[。.]?", text) is not None

    def unique_target(self, frame, name, viewport):
        template, _ = self.anchors[name]
        x1, y1, x2, y2 = viewport
        result = cv2.matchTemplate(frame[y1:y2, x1:x2], template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(result)
        if score < self.threshold:
            return None
        height, width = template.shape[:2]
        # 地图与街道视口都会移动；仅接受有限区域内唯一完整标记，不沿用截图坐标。
        result[max(0, y - height):y + height, max(0, x - width):x + width] = -1
        if cv2.minMaxLoc(result)[1] >= self.threshold:
            return None
        box = (x1 + x - 2, y1 + y - 3, x1 + x + width + 2, y1 + y + height + 3)
        return [x1 + x + width // 2, y1 + y + height // 2], box

    def cm_target(self, frame):
        template, _ = self.anchors['ad_cm']
        matches = []
        height, width = template.shape[:2]
        for scale in (1., .9):
            # 只接受已验证的两个手机核心尺寸，其余页面、唯一性和 0.9 门槛均不改变。
            sized = template if scale == 1. else cv2.resize(
                template, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
            sh, sw = sized.shape[:2]
            result = cv2.matchTemplate(frame[100:290], sized, cv2.TM_CCOEFF_NORMED)
            while True:
                _, score, _, (x, y) = cv2.minMaxLoc(result)
                if not np.isfinite(score) or score < self.threshold:
                    break
                matches.append((float(score), [x + sw // 2, 100 + y + sh // 2],
                                (x - 2, 100 + y - 3, x + sw + 2, 100 + y + sh + 3)))
                result[max(0, y - sh):y + sh, max(0, x - sw):x + sw] = -1
        if not matches:
            return None
        matches.sort(reverse=True, key=lambda item: item[0])
        best = matches[0]
        # 同一手机可在两个尺度命中；只合并近邻同位置，其他明确对象仍拒绝。
        if any(max(abs(center[index] - best[1][index]) for index in range(2)) > 8
               for _, center, _ in matches[1:]):
            return None
        return best[1], best[2]

    def observe(self, frame):
        if frame.shape != (720, 1280, 3):
            raise RuntimeError("广告任务截图尺寸不符合本机基准")
        if loading_spinner(frame):
            return {'state': 'unknown', 'reason': '加载转圈尚未结束'}
        if (self.matches(frame, "ad_watch_question") or self.matches(frame, "ad_watch_bonus_question")) \
                and self.matches(frame, "ad_watch_start"):
            return {"state": "watch_confirm"}
        navigator = getattr(self, 'navigator', None)
        # 多件奖励会遮住左上按钮的右缘，单件奖励仍可完整命中。用按钮亮度区分可操作列表和横幅下的列表。
        if np.median(frame[145:157, 141:170]) >= 235:
            clear = np.median(frame[312:344, 139:358]) >= 190
            if clear and self.matches(frame, "ad_rewards"):
                return {"state": "rewards"}
            if (not clear and navigator is not None and menu_back_visible(frame)
                    and self.text_is(frame, (186, 308, 295, 344), "CM視聴")):
                popup = reward_popup(frame, self.ocr, managed=True)
                if (((popup is not None and popup.kind == "reward") or self.bonus_received(frame))
                        and not title_screen_visible(frame, navigator)
                        and all(name in navigator.templates and navigator.match(frame, name)[0] < navigator.threshold
                                for name in ("life_hud", "playing"))):
                    return {"state": "reward_notice"}
                return {"state": "unknown"}
        # 仅在游戏主窗口内复用登录弹窗校验。观看确认、播放器控件和普通 OK 不走此分支。
        if navigator is not None and (bounds := dialog_bounds(frame)):
            if new_data_notice(frame, navigator, self.ocr):
                if date_update_ok(frame, self.ocr) and not title_screen_visible(frame, navigator):
                    return {"state": "new_data"}
            elif self.incomplete_notice(frame, bounds):
                return {"state": "watch_incomplete"}
        hud_absent = (navigator is not None and not any(
            name in navigator.templates and navigator.match(frame, name)[0] >= navigator.threshold
            for name in ('life_hud', 'playing')))
        if hud_absent and self.matches(frame, "ad_map_return"):
            world = self.unique_target(frame, 'ad_world_map', (1050, 535, 1280, 720))
            if world is not None and self.text_is(frame, world[1], "現実世界へ"):
                return {"state": "world_map", "target": [world[0][0], world[0][1] - 35]}
            target = self.unique_target(frame, "ad_map", (50, 90, 1200, 575))
            if target is not None and self.text_is(frame, target[1], "スクランブル交差点"):
                return {"state": "map", "target": target[0]}
        home_ready = (navigator is not None and navigator.match(frame, 'home')[0] >= navigator.threshold
                      and not any(name in navigator.templates and navigator.match(frame, name)[0] >= navigator.threshold
                                  for name in ('life_hud', 'playing')))
        if home_ready and self.matches(frame, "ad_home"):
            target = self.cm_target(frame)
            if target is not None:
                center = target[0]
                if self.text_is(frame, (center[0] - 27, center[1] + 17, center[0] + 30, center[1] + 42), "CM"):
                    return {"state": "street_cm", "target": center}
            if self.matches(frame, "ad_street"):
                return {"state": "street"}
            return {"state": "home"}
        return {"state": "unknown"}


class AdRewards:
    def __init__(self, device, pages, report_root, *, stop_requested=None, log_message=None,
                 clock=None, sleeper=None, game_login=None):
        self.device, self.pages = device, pages
        self.report_root = Path(report_root)
        self.stop_requested = stop_requested or (lambda: False)
        self.log = log_message or (lambda message: print(message, flush=True))
        self.clock, self.sleeper = clock or time.monotonic, sleeper or time.sleep
        self.game_login = game_login
        self.ad_owner = None

    def check_stop(self):
        if self.stop_requested():
            raise InterruptedError("用户已停止广告奖励任务")

    def pause(self, seconds):
        deadline = self.clock() + seconds
        while self.clock() < deadline:
            self.check_stop()
            self.sleeper(max(0., min(.1, deadline - self.clock())))
        self.check_stop()

    def persist(self):
        _write_json(self.directory / "report.json", self.report)

    def observe(self):
        self.check_stop()
        frame = navigation_read(self.device.screenshot, check_stop=self.check_stop, retry_log=self.log,
                                pause=self.pause)
        self.check_stop()
        state = self.pages.observe(frame)
        self.last_frame = frame
        return state, frame

    def wait_state(self, expected, timeout=20):
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            state, frame = self.observe()
            if state["state"] in expected:
                return state, frame
            self.pause(.25)
        raise TimeoutError("广告导航未确认目标页面：" + "、".join(sorted(expected)))

    def tap_state(self, expected, point, reason):
        state, _ = self.observe()
        if state["state"] not in expected:
            raise RuntimeError(f"{reason}前页面已改变，拒绝使用旧帧输入")
        self.check_stop()
        self.report["navigation"].append({"request": reason, "point": list(point)})
        self.persist()
        self.check_stop()
        if point == (42, 42) and not self.report.get("started_ads"):
            navigation_request(lambda: self.device.tap(*point), self.log)
        else:
            self.device.tap(*point)

    def switch_world_map(self):
        deadline = self.clock() + 20.
        requests, last_request = 0, float('-inf')
        stable_since, stable_target = None, None
        while self.clock() < deadline:
            state, _ = self.observe()
            if state['state'] == 'map':
                return state
            if state['state'] != 'world_map' or not state.get('target'):
                # 转场和未知页不追加点击；重新明确世界地图后再等待控件稳定。
                stable_since, stable_target = None, None
                self.pause(.25)
                continue
            if stable_target != state['target']:
                stable_since, stable_target = self.clock(), state['target']
            if (requests < 3 and self.clock() - stable_since >= .4
                    and self.clock() - last_request >= 1.):
                fresh, _ = self.observe()
                if fresh['state'] != 'world_map' or fresh.get('target') != stable_target:
                    stable_since, stable_target = None, None
                    continue
                if self.clock() >= deadline:
                    break
                self.check_stop()
                requests += 1
                last_request = self.clock()
                request = {'request': '从世界地图返回现实世界', 'point': fresh['target'],
                           'world_map_request': requests, 'requested_at': last_request}
                self.report['navigation'].append(request)
                self.persist()
                try:
                    self.device.tap(*fresh['target'])
                except InterruptedError:
                    raise
                except Exception as error:
                    self.check_stop()
                    # 回执失败也占用本次入口的请求预算；是否切换仍由下一张实际地图证明。
                    request['ack_error'] = f'{type(error).__name__}: {error}'
                    self.persist()
                last_request = self.clock()
            self.pause(.25)
        raise TimeoutError("世界地图三次请求或 20 秒期限内未确认实际城市地图")

    def open_home_map(self):
        # 仅重试主页左上角的地图入口。观看请求发出后，原有广告恢复期限和重启预算不变。
        pages = {"home", "street", "street_cm"}
        self.tap_state(pages, (42, 42), "打开主页地图")
        if self.report.get("started_ads"):
            return self.wait_state({"map", "world_map"})[0]
        deadline, last_request = self.clock() + 20., self.clock()
        requests = 1
        while self.clock() < deadline:
            state, _ = self.observe()
            if state["state"] in {"map", "world_map"}:
                return state
            if state["state"] in pages and self.clock() - last_request >= 1.:
                if (requests >= ENTRY_RESTART_AFTER and self.game_login is not None
                        and not self.report.get("map_restart_checked")):
                    self.report["map_restart_checked"] = True
                    if self.game_login.navigator.restart_stalled_entry("home"):
                        self.report["map_restarted"] = True
                        deadline = self.clock() + 20.
                else:
                    self.tap_state(pages, (42, 42), "打开主页地图")
                    requests += 1
                last_request = self.clock()
            self.pause(.25)
        raise TimeoutError("广告导航未确认主页地图")

    def navigate(self):
        entry = {"home", "street", "street_cm", "rewards", "reward_notice", "watch_incomplete"}
        if self.game_login is not None and "game_update" not in self.report:
            entry.add("new_data")
        state, frame = self.wait_state(entry)
        if state["state"] in ("reward_notice", "watch_incomplete"):
            # 重新启动时只收起游戏已有的提示，不给新任务增加观看、未获奖或返回计数。
            state = {"state": self.clear_reward_notice(self.report, self.clock() + 8., state["state"])}
            frame = self.last_frame
        if state["state"] == "new_data":
            # 任务重开时可能仍停在上次的游戏提示，不继承上次的广告或计数。
            self._login_after_update(None, self.clock() + 6.)
            state, frame = self.wait_state({"home"})
        if state['state'] == 'rewards':
            return state, frame
        state = self.open_home_map()
        if state["state"] == "world_map":
            self.switch_world_map()
        current, _ = self.observe()
        if current["state"] != "map" or not current.get("target"):
            raise RuntimeError("点击前地图标签位置未确认，拒绝沿用旧位置")
        self.report["navigation"].append({"request": "前往スクランブル交差点", "point": current['target']})
        self.persist()
        self.check_stop()
        navigation_request(lambda: self.device.tap(*current["target"]), self.log)
        deadline, retry_at = self.clock() + 20., self.clock() + 1.
        previous = None
        while self.clock() < deadline:
            state, _ = self.observe()
            if state["state"] in {"home", "street", "street_cm"}:
                break
            target = state.get("target") if state["state"] == "map" else None
            if target and previous == target and retry_at <= self.clock() < deadline:
                self._check_street(deadline)
                self.log("仍在城市地图，重新点击已确认的街道标签")
                navigation_request(lambda: self.device.tap(*target), self.log)
                retry_at, target = self.clock() + 1., None
            previous = target
            self.pause(.25)
        else:
            raise TimeoutError("20 秒内未确认进入街道，未点击广告")
        self.pause(1.)
        return self.open_street_cm()

    def _check_street(self, deadline):
        self.check_stop()
        if not self._game_window():
            self.last_frame = None
            raise RuntimeError("寻找手机 CM 时游戏已离开前台")
        if self.clock() >= deadline:
            raise TimeoutError("未在期限内确认手机 CM，停止街道操作")

    def open_street_cm(self, *, resume_deadline=None):
        # 游戏收起到账提示后可能直接回街道。沿用同一套手机定位和三次滑动预算，不在主页点奖励位。
        deadline = self.clock() + 20.
        if resume_deadline is not None:
            deadline = min(deadline, resume_deadline)
        swipes = 0
        previous = home_since = None
        while True:
            self._check_street(deadline)
            current, frame = self.observe()
            self._check_street(deadline)
            state = current["state"]
            if resume_deadline is not None and state == "rewards":
                return current, frame
            clear = state in {"home", "street", "street_cm"} and not dialog_bounds(frame)
            target = current.get("target") if state == "street_cm" and clear else None
            # 与手机模板的近邻合并范围一致，允许图标轻微浮动，触摸始终采用最新一次的位置。
            if target and previous and all(abs(a - b) <= 8 for a, b in zip(target, previous)):
                self.report["navigation"].append({"request": "打开 CM 奖励页", "point": target})
                self.persist()
                self._check_street(deadline)
                navigation_request(lambda: self.device.tap(*target), self.log)
                break
            previous = target
            if not clear or state == "street_cm":
                home_since = None
            elif swipes < 3:
                self.report["navigation"].append({"request": "向左滑到街道最右", "swipe": [1050, 520, 250, 520]})
                self.persist()
                self._check_street(deadline)
                self.device.swipe(1050, 520, 250, 520, 450)
                swipes += 1
                self.pause(1.)
                continue
            else:
                # 找不到入口不能证明次数已用完。只有持续看见可安全交接的主页，才能放行后续任务。
                if home_since is None:
                    home_since = self.clock()
                elif self.clock() - home_since >= 1.5:
                    return {"state": "cm_unavailable"}, frame
            self.pause(.25)
        self.pause(.3)
        # 手机入口不是观看按钮。仅在两帧仍有同一手机时重试，重进还必须看到实际列表。
        deadline = min(deadline, self.clock() + 8.)
        previous, retry_at = None, self.clock() + .7
        spinner_since = None
        while True:
            self._check_street(deadline)
            current, frame = self.observe()
            self._check_street(deadline)
            state = current["state"]
            if state == "rewards":
                return current, frame
            if loading_spinner(frame):
                if spinner_since is None:
                    spinner_since = self.clock()
                elif self.clock() - spinner_since >= 2. and resume_deadline is None:
                    raise TimeoutError("CM 入口加载转圈未结束，停止固定位置输入")
                previous = None
                self.pause(.1)
                continue
            spinner_since = None
            if resume_deadline is None and state not in {"street_cm", "street", "home"}:
                return {"state": "reward_entry"}, frame
            target = current.get("target") if state == "street_cm" and not dialog_bounds(frame) else None
            if (target and previous and self.clock() >= retry_at
                    and all(abs(a - b) <= 8 for a, b in zip(target, previous))):
                self.report["navigation"].append({"request": "重新打开 CM 奖励页", "point": target})
                self.persist()
                self._check_street(deadline)
                navigation_request(lambda: self.device.tap(*target), self.log)
                target, retry_at = None, self.clock() + 1.
            previous = target
            self.pause(.25)

    def observe_game_return(self, still_in_game):
        self.check_stop()
        self.last_frame = None
        frame = self.device.screenshot()
        if not still_in_game():
            return None
        state = self.pages.observe(frame)["state"]
        if not still_in_game():
            return None
        self.last_frame = frame
        return state

    def record_return(self, attempt, state):
        attempt.update(status="returned", returned_at=self.clock(), returned_after_restart=False)
        if self.report.get("activity_return", {}).get("index") == attempt["index"]:
            attempt["status"] = "returned_via_activity"
            self.report["activity_return"]["rewards_confirmed"] = True
            self.report["recovered_returns"] += 1
        else:
            self.report["normal_returns"] += 1
        write_image(self.directory / f"ad-{attempt['index']:02d}-returned.png", self.last_frame)
        self.persist()
        return state

    def _game_window(self):
        self.check_stop()
        package, activity = focused_app(self.device.checked_shell("dumpsys window"))
        return package == GAME and activity in GAME_ACTIVITIES

    def clear_reward_notice(self, record, deadline, notice):
        # 未完成提示的 OK 与到账横幅的空白处不能混用。回执丢失也不能再次点 OK。
        incomplete = notice == "watch_incomplete"
        key = "incomplete_notice_requests" if incomplete else "reward_notice_requests"
        point = (640, 424) if incomplete else REWARD_NOTICE_POINT
        limit = 1 if incomplete else 2
        previous = self.last_frame
        last_home = None
        deadline = min(deadline, self.clock() + 8.)
        self.log("正在复核游戏的 CM 观看未完成提示" if incomplete else "已回到游戏，正在复核 CM 列表上的奖励到账提示")
        while self.clock() < deadline:
            self.pause(min(.35, deadline - self.clock()))
            if not self._game_window():
                raise RuntimeError("收起奖励提示前游戏已离开前台")
            if self.clock() >= deadline:
                break
            state = self.observe_game_return(self._game_window)
            if self.clock() >= deadline:
                break
            if state in ("rewards", "new_data"):
                return state
            if state in ("home", "street", "street_cm") and record.get("reward_notice_requests"):
                if state == last_home and self.clock() < deadline:
                    return state
                previous, last_home = None, state
                continue
            last_home = None
            if state not in ("unknown", notice):
                raise RuntimeError("广告奖励提示已切换到其他页面，停止点击")
            current = self.last_frame if state == notice else None
            if (previous is None or current is None or record.get(key, 0) >= limit
                    or not same_content(previous[288:438, 320:960], current[288:438, 320:960])):
                previous = current
                continue
            if not self._game_window() or self.clock() >= deadline:
                break
            self.check_stop()
            record[key] = record.get(key, 0) + 1
            if incomplete and record.get("start_requested"):
                record["reward_denied"] = True
            try:
                self.device.tap(*point)
            except InterruptedError:
                raise
            except (OSError, RuntimeError) as error:
                self.check_stop()
                self.log(f"收起广告奖励提示的回执异常，重新确认游戏页面（{error}）")
            self.persist()
            if incomplete:
                which = f"第 {record['index']} 次" if record.get("start_requested") else "上次"
                self.log(f"游戏提示{which} CM 观看未完成，未获得奖励。正在确认列表，不补发观看请求")
            previous = None
            self.pause(min(1., deadline - self.clock()))
        if incomplete:
            raise TimeoutError("CM 观看未完成，未确认提示已收起并返回列表，停止后续观看请求")
        raise TimeoutError("未确认广告奖励提示已收起，停止后续观看请求")

    def _login_after_update(self, attempt, deadline):
        if (self.game_login is None or "game_update" in self.report
                or self.report.get("startup_login", {}).get("new_data_requests")):
            raise RuntimeError("本次广告任务不能再次确认新数据提示")
        event = {"after_ad": attempt["index"] if attempt else None, "ok_requests": 0}
        self.report["game_update"] = event
        self.persist()
        self.log("游戏提示有新数据，复核后返回标题并重新登录")

        in_game = self._game_window
        self.pause(.3)
        if not in_game() or self.observe_game_return(in_game) != "new_data":
            raise RuntimeError("游戏新数据提示已变化，未点 OK")
        self.check_stop()
        if self.clock() >= deadline:
            raise TimeoutError("复核游戏新数据提示时已超时，未点 OK")
        event["ok_requests"] = 1
        self.device.tap(640, 424)
        self.persist()

        # 原广告已离开前台。只有双帧标题可以开始共用登录，登录不接管其他窗口，也不重启游戏。
        login_deadline = self.clock() + 60.
        titles = 0
        while self.clock() < login_deadline:
            if not in_game():
                raise RuntimeError("等待标题时游戏已离开前台，停止重登")
            frame = self.device.screenshot()
            if not in_game():
                raise RuntimeError("确认标题时前台变化，停止重登")
            titles = titles + 1 if title_screen_visible(frame, self.pages.navigator) else 0
            if titles >= 2 and self.clock() < login_deadline:
                break
            self.pause(.35)
        else:
            raise TimeoutError("新数据提示后未确认游戏标题")
        login = self.game_login.run(wait_for_home=True, after_data_update=True)
        if not login.get("completed") or login.get("phase") != "home_confirmed" or not in_game():
            raise RuntimeError("新数据提示后未确认登录主页")
        event["home_confirmed"] = True
        self.persist()

    def recover_game_update(self, attempt, deadline):
        if not attempt.get("start_requested") or attempt.get("status") != "playing":
            raise RuntimeError("未确认本次播放器，不能接续游戏更新")
        self._login_after_update(attempt, deadline)
        self.log("已重新登录，返回手机 CM，保留本条观看请求")
        state, _ = self.navigate()
        if state["state"] == "cm_unavailable":
            attempt["status"] = "home_after_login"
            return state
        if state["state"] != "rewards":
            state, _ = self.wait_state({"rewards"}, timeout=8.)
        self.check_stop()
        attempt.update(status="returned_via_login", returned_at=self.clock(), returned_after_restart=False)
        self.report["recovered_returns"] = self.report.get("recovered_returns", 0) + 1
        self.report["game_update"]["rewards_confirmed"] = True
        self.persist()
        return state

    def _remember_game(self, attempt):
        # 仅在本次观看确认页记录实例。超时遗留、手动打开的广告不能借用其他条目的任务栈。
        self.ad_owner = None
        if "activity_return" in self.report or not hasattr(self.device, "ad_activity_stack"):
            return
        self.check_stop()
        try:
            if self._game_window():
                self.ad_owner = task_pair(self.device.ad_activity_stack())
        except InterruptedError:
            raise
        except (DeviceReadError, OSError):
            self.check_stop()
        attempt["game_instance_confirmed"] = self.ad_owner is not None
        if self.ad_owner is None:
            self.log("未确认原游戏页面的实例，本条只处理正常广告控件")

    def start_ad(self, state):
        attempt = {'index': len(self.report['ads']) + 1, 'status': 'opening_confirmation',
                   'fixed_click_requests': 0, 'start_requested': False, 'back_requests': 0}
        self.report["ads"].append(attempt)
        for _ in range(3):
            if state['state'] not in {'rewards', 'reward_entry'}:
                state, _ = self.wait_state({'rewards', 'watch_confirm'}, timeout=2.)
            if state['state'] != 'watch_confirm':
                self.check_stop()
                attempt['fixed_click_requests'] += 1
                self.persist()
                self.device.tap(*REWARD_POINT)
            deadline = self.clock() + 2.
            while self.clock() < deadline:
                state, _ = self.observe()
                if state['state'] == 'watch_confirm':
                    self._remember_game(attempt)
                    self.tap_state({'watch_confirm'}, WATCH_POINT, '视聴開始')
                    attempt.update(start_requested=True, status='waiting_ad')
                    self.report['started_ads'] += 1
                    self.persist()
                    return attempt
                self.pause(.1)
            if state['state'] != 'rewards':
                # 首次 CM 上下文只允许首次固定点击；无弹窗且页面未知时结束，不追加未知页输入。
                break
        attempt['status'] = 'no_confirmation'
        self.persist()
        return None

    def watch(self, attempt):
        player = AdPlayback(self, attempt)
        state = player.watch()
        if state["state"] == "new_data":
            # 交出播放器读重试循环后再处理游戏弹窗，避免重登失败重放 OK 或重发本条观看请求。
            return self.recover_game_update(attempt, player.deadline)
        if state["state"] in {"reward_home", "switch_home"}:
            switched = state["state"] == "switch_home"
            self.log("已确认回到街道，重新检查手机 CM 入口")
            state, _ = self.open_street_cm(resume_deadline=player.deadline)
            if state["state"] == "rewards":
                attempt["game_return_state"] = "rewards"
                return self.record_return(attempt, state)
            attempt["status"] = "home_after_switch" if switched else "home_after_notice"
        return state

    def check_entry(self):
        # 手动打开、上次遗留的广告及商店不能交给共用登录截图处理。
        package, activity = navigation_read(
            lambda: ad_focus(self.device.checked_shell("dumpsys window"), PLAYER_ACTIVITIES),
            check_stop=self.check_stop, retry_log=self.log, pause=self.pause)
        if package == STORE or (package == GAME and is_player(activity)):
            raise RuntimeError("当前已有广告或商店页面，本次任务不会接管，请先回到游戏")

    def run(self):
        self.directory = self.report_root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
        make_directory(self.directory, parents=True)
        self.report = {"schema_version": 3, "task": "ad_rewards", "completed": False,
                       "started_at": datetime.now().astimezone().isoformat(), "navigation": [],
                       "ads": [], "started_ads": 0, "normal_returns": 0, "recovered_returns": 0, "restart_requests": 0,
                       "consecutive_restarts": 0, "completed_ads": None, "rewards_claimed": None,
                       "daily_exhausted": None}
        self.last_frame = None
        try:
            self.persist()
            self.check_stop()
            self.check_entry()
            if self.game_login is not None:
                self.report['startup_login'] = self.game_login.run()
            self.device.preflight()
            state, _ = self.navigate()
            while state["state"] != "cm_unavailable" and self.report['started_ads'] < MAX_AD_STARTS:
                attempt = self.start_ad(state)
                if attempt is None:
                    self.report['finish_reason'] = 'fixed_position_no_confirmation'
                    self.report['error'] = '固定位置未弹出观看确认，结束本次点击循环'
                    self.log('固定位置未弹出观看确认，结束本次点击循环')
                    break
                state = self.watch(attempt)
            else:
                if state["state"] == "cm_unavailable":
                    self.check_stop()
                    self.report.update(finish_reason="cm_unavailable", skipped=True, home_confirmed=True)
                    self.log(f"本次已请求观看 {self.report['started_ads']} 次，街道主页未找到可用的手机 CM，"
                             "跳过剩余广告，继续后续任务。未确认当天剩余次数")
                else:
                    self.report['finish_reason'] = 'start_request_limit'
                    self.report['completed'] = True
                    denied = sum(bool(ad.get("reward_denied")) for ad in self.report["ads"])
                    detail = f"其中 {denied} 次游戏明确提示未获得奖励，" if denied else ""
                    self.log(f'本次已请求开始 {self.report["started_ads"]} 次，{detail}结束本次点击循环，领取数量未确认')
            self.check_stop()
            return self.report
        except Exception as error:
            self.report.update(completed=False, error=f"{type(error).__name__}: {error}", cancelled=self.stop_requested())
            if self.last_frame is not None and not self.stop_requested():
                write_image(self.directory / "failure.png", self.last_frame)
            raise
        finally:
            self.report["finished_at"] = datetime.now().astimezone().isoformat()
            self.persist()
