from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from project_sekai.device import DeviceReadError
from project_sekai.game_login import GameLogin
from project_sekai.mysekai import MySekai
from project_sekai.mysekai_atlas import Pose
from project_sekai.mysekai_pages import MySekaiPages
from project_sekai.mysekai_report import _stats
from project_sekai.mysekai_visitors import VisitorPatrol, appearance, same_look, seen_look
from project_sekai.ocr import Reading


LABELS = {
    (1120, 65): "オート", (1120, 131): "スキップ",
    (465, 317): "ストーリーをスキップしますか？", (448, 405): "キャンセル", (701, 406): "スキップ",
    (168, 495): "一歌",
}


def scene(page):
    # 只合成识别所需的控件与字块。正文和名字分开，便于单独扰动或去除。
    image = np.full((720, 1280, 3), 136, np.uint8)
    if page == "garden":
        image[0, 0] = 201
        return image
    dim = page == "confirm"
    border = (179, 161, 161) if dim else (215, 203, 203)
    image[469:473, 206:1074] = border
    image[674:677, 206:1074] = border
    image[513:518, 180:204] = image[503:529, 209:234] = (102, 68, 68)
    image[548:562, 182:635] = (118, 85, 85)
    note = (180, 170, 104) if dim else (210, 226, 123)
    image[617:645, 1107:1116] = image[617:623, 1107:1135] = note
    if page == "line":
        cv2.circle(image, (1232, 48), 26, (255, 255, 255), -1)
        image[208:230, 1218:1246] = 255
        image[213:226, 1224:1240] = 80
        return image
    white = (200, 197, 197) if dim else 255
    image[17:37, 1243:1263] = white
    image[21:33, 1243:1263] = 80
    image[17:37, 1252:1254] = white
    for top in (54, 123):
        image[top:top+52, 1062:1237] = white
        image[top+20:top+30, 1087:1177] = 82
    if dim:
        image[248:472, 251:1029] = (239, 233, 233)
        image[398:450, 414:626] = 255
        image[398:450, 654:866] = (219, 237, 119)
    return image


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.labels = LABELS.copy()
        self.ocr = Mock()
        self.ocr.read.side_effect = lambda frame, box: Reading(self.labels.get(box[:2], ""), .99)
        self.pages = MySekaiPages(None, self.ocr)
        self.frames = {kind: scene(kind) for kind in ("line", "skip", "confirm", "garden")}
        self.now = 0.
        self.stopped = False
        self.stage = "line"
        self.device = Mock()
        self.device.checked_shell.return_value = "mCurrentFocus=Window{a u0 com.sega.pjsekai/.UnityPlayerActivity}"
        self.device.screenshot.side_effect = lambda: self.frames[self.stage].copy()
        self.device.tap.side_effect = self.advance_page
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        login = GameLogin(self.device, None, self.tmp.name, stop_requested=lambda: self.stopped,
                          clock=lambda: self.now, sleeper=self.sleep, ocr=self.ocr, log_message=Mock())
        login.run = Mock(return_value={"completed": True})
        self.task = task = MySekai(login, self.tmp.name)
        task.started, task.deadline, task.site = 0., 90., "garden"
        task.directory = Path(self.tmp.name)
        task.report = {"mode": "daily", "events": []}
        task.pages = self.pages
        task.pages.garden = lambda f: f[0, 0, 0] == 201
        task.pages.check_safe = lambda f: True
        task.pages.home = lambda f: False
        task.on_site = task.pages.garden
        task.pages.material = Mock(return_value=None)

    def sleep(self, seconds):
        self.now += seconds

    def advance_page(self, x, y):
        expected, nxt = {"line": ((1232, 48), "skip"), "skip": ((1154, 149), "confirm"),
                         "confirm": ((760, 424), "garden")}[self.stage]
        self.assertEqual((x, y), expected)
        self.stage = nxt

    def test_skip_needs_dialogue_speaker_body_note_and_positive_controls(self):
        for kind in ("line", "skip", "confirm"):
            image = self.frames[kind]
            self.assertEqual(self.pages.talk_page(image), kind)
            for top, bottom, left, right in ((494, 535, 168, 473), (537, 646, 163, 1088),
                                             (604, 658, 1089, 1150), (674, 678, 200, 1074)):
                with self.subTest(page=kind, row=top):
                    changed = image.copy()
                    changed[top:bottom, left:right] = 0
                    self.assertIsNone(self.pages.talk_page(changed))
        self.assertEqual(self.pages.dialogue(self.frames["line"]), "一歌")
        self.assertLess(self.ocr.read.call_args.args[1][2], 270)
        self.labels[168, 495] = "一歌🎶"
        self.assertIsNone(self.pages.speaker(self.frames["line"]))

    def test_note_stays_separate_from_flowers_behind_translucent_dialogue(self):
        for kind in ("line", "skip", "confirm"):
            with self.subTest(page=kind):
                frame = self.frames[kind]
                petals = (155, 161, 161) if kind == "confirm" else (168, 184, 160)
                # 背景接到音符下沿，原颜色范围会把两个物体合并成一个过大的连通域。
                frame[635:655, 1091:1107] = frame[645:655, 1107:1147] = petals
                self.assertEqual(self.pages.talk_page(frame), kind)
                absent = frame.copy()
                absent[617:645, 1107:1135] = petals
                self.assertIsNone(self.pages.talk_page(absent))
        self.stage = "confirm"
        self.task.enter()
        self.assertEqual(self.stage, "garden")
        self.device.tap.assert_called_once_with(760, 424)
        self.device.checked_back.assert_not_called()
        self.assertEqual(self.task.report["dialogues"], [["一歌"]])

    def test_neutral_patch_with_note_dimensions_does_not_allow_skip(self):
        frame = self.frames["confirm"]
        frame[617:645, 1107:1116] = frame[617:623, 1107:1135] = (155, 161, 161)
        self.assertIsNone(self.pages.talk_page(frame))
        self.stage = "confirm"
        self.task.deadline = 2.
        with self.assertRaises(TimeoutError):
            VisitorPatrol(self.task).finish_talk()
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()

    def test_confirm_does_not_accept_other_modals_or_disabled_buttons(self):
        frame = self.frames["confirm"]
        for key, text in [((465, 317), "スタミナを回復しますか？"), ((448, 405), "購入"), ((701, 406), "OK")]:
            with self.subTest(text=text), patch.dict(self.labels, {key: text}):
                self.assertIsNone(self.pages.talk_page(frame))
        for top, bottom, left, right in ((395, 452, 652, 870), (0, 234, 1010, 1280), (248, 472, 251, 1029)):
            changed = frame.copy()
            changed[top:bottom, left:right] = 0
            self.assertIsNone(self.pages.talk_page(changed))
        self.stage = "confirm"
        self.labels[701, 406] = "購入"
        self.task.deadline = 2.
        with self.assertRaises(TimeoutError):
            VisitorPatrol(self.task).finish_talk()
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()

    def test_full_entry_recovers_line_menu_or_confirm_then_continues_daily(self):
        actions = [call(1232, 48), call(1154, 149), call(760, 424)]
        for i, page in enumerate(("line", "skip", "confirm")):
            with self.subTest(page=page), patch.object(VisitorPatrol, "seek", return_value=False):
                self.stage = page
                self.device.tap.reset_mock()
                self.task.menu_energy = Mock(return_value=0)
                self.task.leave = Mock()
                result = self.task.run("daily")
                self.assertTrue(result["completed"])
                self.assertEqual(result["dialogues"], [["一歌"]])
                self.assertEqual(self.device.tap.call_args_list, actions[i:])
                self.device.checked_back.assert_not_called()
                self.task.menu_energy.assert_called_once()
                self.task.leave.assert_called_once()
                self.assertFalse(result["confirmed_items"])

    def test_low_name_confidence_cannot_block_dialogue_or_invent_a_name_or_reward(self):
        def read(image, box):
            if box[:2] == (168, 495):
                return Reading("一歌", .58)
            return Reading(LABELS.get(box[:2], ""), .99)
        self.ocr.read.side_effect = read
        self.assertEqual(VisitorPatrol(self.task).finish_talk(), [])
        self.assertEqual(self.task.report["dialogues"], [[]])
        event = self.task.report["events"][-1]
        self.assertEqual(event["kind"], "talk_finished")
        self.assertIsNone(event["memoria"])
        self.assertTrue(event["skip_requested"])
        self.assertEqual(self.stage, "garden")

    def test_resumed_dialogue_remembers_the_visitor_after_first_location_fix(self):
        self.stage = "confirm"
        self.task.deadline = 250.
        pin = (756, 215)
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=pin) as active, \
                patch("project_sekai.mysekai_visitors.FieldNavigator") as field:
            field.return_value.pose = Pose(0., 0., 0.)
            self.task.enter()
            patrol = self.task.visitors
            active.return_value = (756, 218)
            self.assertFalse(patrol.seek(max_steps=0))
            self.assertFalse(patrol.talked)
            self.assertTrue(patrol.just_met(pin, patrol.nav.pose))
            self.assertEqual(len(patrol.seen), 1)
            patrol.nav.pose = Pose(370., 0., 0.)
            active.return_value = (650, 270)
            self.assertFalse(patrol.start_talk([self.task.previous_frame, self.task.last_frame]))
        self.device.tap.assert_called_once_with(760, 424)

    def test_new_target_after_dialogue_is_not_marked_as_seen(self):
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=(756, 215)) as active:
            patrol = VisitorPatrol(self.task)
            patrol.finish_talk()
            patrol.nav = Mock(pose=Pose(0., 0., 0.))
            active.return_value = (475, 280)
            patrol.remember_returned()
            self.assertIsNone(patrol.last_contact)
            self.assertEqual(patrol.seen, [])
            self.assertIsNotNone(patrol.candidate(self.task.previous_frame, self.task.last_frame))

    def test_resumed_visitor_walks_out_from_behind_furniture_before_first_move(self):
        patrol = VisitorPatrol(self.task)
        patrol.talked = True
        patrol.returned_pin = (472, 346)
        self.task.deadline = 300.
        self.stage = "garden"
        patio = self.frames["garden"]
        self.task.previous_frame, self.task.last_frame = patio.copy(), patio
        frames = [patio.copy() for _ in range(4)]
        pins = {id(f): p for f, p in zip(frames, [(481, 340), (497, 335), (515, 334), None])}
        lid = np.array([105., 134., 109., 100., 132., 126.])
        hair = np.array([171., 107., 125., 118., 113., 125.])
        self.device.screenshot.side_effect = frames
        with patch("project_sekai.mysekai_visitors.FieldNavigator") as field, \
                patch("project_sekai.mysekai_visitors.active_visitor",
                      side_effect=lambda f: pins.get(id(f), (472, 342))), \
                patch("project_sekai.mysekai_visitors.appearance",
                      side_effect=lambda f, p: hair if p[0] >= 497 else lid), \
                patch("project_sekai.mysekai_visitors.visitors", return_value=[]):
            field.return_value.pose = Pose(0., 0., 0.)
            self.assertFalse(patrol.seek(max_steps=1))
        self.assertEqual(len(patrol.completed_contacts), 1)
        self.assertEqual(patrol.completed_contacts[0][1], 0.)
        self.assertEqual(patrol.last_contact[1], (515, 334))
        self.now = 5.2
        self.assertFalse(patrol.available((-85., 51.)))
        self.assertTrue(patrol.available((6., 169.)))
        patrol.last_contact = None
        self.now = 9.44
        self.assertTrue(patrol.just_met((607, 307), Pose(-61., 31., 0.)))
        self.now = 12.01
        self.assertFalse(patrol.just_met((607, 307), Pose(-61., 31., 0.)))
        self.assertTrue(patrol.seen_before(np.array([162., 108., 121., 225., 141., 124.]), patio))
        self.assertFalse(patrol.seen_before(np.array([229., 129., 128., 218., 145., 124.]), patio))
        self.device.tap.assert_not_called()

    def test_resumed_tracking_stops_at_a_gap_a_jump_or_a_different_guest(self):
        start, other = (472, 342), (500, 338)
        first = np.array([105., 134., 109., 100., 132., 126.])
        second = np.array([171., 107., 125., 118., 113., 125.])
        for pins, looks in [([None, other, other], []), ([(510, 340), other, other], []),
                            ([(497, 341), (528, 340), (528, 340)], [first]),
                            ([start, other], [first, second])]:
            with self.subTest(pins=pins):
                patrol = VisitorPatrol(self.task)
                patrol.last_contact = Pose(0., 0., 0.), start
                patrol.completed_contacts = [((-156., 93.), 0.)]
                with patch("project_sekai.mysekai_visitors.active_visitor", side_effect=pins), \
                        patch("project_sekai.mysekai_visitors.appearance", side_effect=looks):
                    patrol.follow_resumed([self.frames["garden"]] * len(pins))
                self.assertEqual(patrol.last_contact[1], start)
                self.assertEqual(patrol.completed_contacts, [((-156., 93.), 0.)])
                self.assertFalse(patrol.seen)
        self.device.tap.assert_not_called()

    def test_only_two_matching_slices_above_a_flat_obstruction_can_suppress_a_repeat(self):
        pin = (490, 330)
        x, y = pin
        h = round((54+.165*y)/.835)

        def covered(color, *, left=False, both=False, textured=False):
            lab = np.full((720, 1280, 3), (196, 100, 179), np.uint8)
            lab[100:240, 50:880] = (25, 128, 128)
            lab[y+round(.11*h):y+h, x-40:x+40] = (164, 135, 94)
            if textured:
                lab[y+round(.32*h):y+round(.72*h):2, x-40:x+40] = (230, 128, 130)
            cap = lab[y+round(.03*h):y+round(.11*h)]
            if left or both:
                cap[:, x-28:x-6] = color
            if not left or both:
                cap[:, x+6:x+28] = color
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        old = np.array([224., 128., 129., 169., 117., 138.])
        hair = (237, 129, 130)
        first, second = covered(hair), covered((235, 129, 130))
        patrol = VisitorPatrol(self.task)
        patrol.seen.append(old)
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=pin):
            # 仅看到过、没有完成对话的角色不能因为这一小片颜色被排除。
            self.assertIsNotNone(patrol.candidate(first, second))
            patrol.requested = (689, 288), old
            patrol.last_contact = Pose(552., -143., 0.), (689, 288)
            with patch("project_sekai.mysekai_visitors.GardenDialogue") as dialogue:
                dialogue.return_value.finish.return_value = ["志歩"]
                dialogue.return_value.attempts = {"确认跳过": 1}
                self.task.previous_frame = self.task.last_frame = self.frames["garden"]
                self.assertEqual(patrol.finish_talk(), ["志歩"])
            self.assertIsNone(patrol.candidate(first, second))
            self.assertFalse(patrol.start_talk([first, second]))
            for changed in (covered(hair, left=True), covered(hair, both=True),
                            covered(hair, textured=True), covered((237, 125, 146)), covered((255, 128, 128))):
                self.assertIsNotNone(patrol.candidate(changed, second))
                self.assertIsNotNone(patrol.candidate(first, changed))
            self.assertEqual(len(patrol.seen), 1)
            self.assertEqual(self.task.report["dialogues"], [["志歩"]])
        self.device.tap.assert_not_called()

    def test_completed_contact_is_remembered_across_a_short_detour_but_expires(self):
        patrol = VisitorPatrol(self.task)
        pin = (637, 291)
        patrol.last_contact = Pose(1440., 114., 40.), pin
        patrol.requested = pin, np.zeros(6)
        self.assertEqual(patrol.finish_talk(), ["一歌"])
        self.assertEqual(len(patrol.completed_contacts), 1)
        # 实测先走回前一个角色旁边，折返时定位标偏了近一百像素，地面位置仅差约六个单位。
        self.assertFalse(patrol.just_met((680, 269), Pose(1193., 80., 40.)))
        self.assertIsNone(patrol.last_contact)
        self.now += 6.
        self.assertTrue(patrol.just_met((734, 269), Pose(1337., 90., 40.)))
        self.assertFalse(patrol.available((1441., 97.)))
        self.assertTrue(patrol.available((1450., 223.)))
        self.now += 7.
        self.assertFalse(patrol.just_met((734, 269), Pose(1337., 90., 40.)))
        self.assertFalse(patrol.available((1441., 97.)))
        self.now += 8.
        self.assertTrue(patrol.available((1441., 97.)))

    def test_neighbour_chosen_after_camera_returns_is_not_recorded_as_previous_guest(self):
        patrol = VisitorPatrol(self.task)
        pin = (637, 291)
        first = Pose(1440., 114., 40.)
        patrol.nav = Mock(pose=Pose(1443., 193., 40.))
        patrol.last_contact = first, pin
        patio = self.frames["garden"]
        self.task.previous_frame, self.task.last_frame = patio.copy(), patio
        neighbour = (664, 302)
        patrol.returned_pin = neighbour
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=neighbour):
            patrol.remember_returned()
            self.assertFalse(patrol.seen)
            self.assertFalse(patrol.completed_contacts)
            self.assertEqual(patrol.last_contact, (first, pin))
            self.assertIsNotNone(patrol.candidate(self.task.previous_frame, patio))
        self.device.tap.assert_not_called()

    def test_chromatic_hair_tolerates_a_turn_without_relaxing_retry_or_matching_a_light_hat(self):
        front = np.array([168., 105., 126., 95., 133., 126.])
        back = np.array([173., 108., 122., 234., 135., 124.])
        self.assertTrue(seen_look(front, back))
        self.assertTrue(seen_look(back, front))
        self.assertFalse(same_look(front, back))
        off_hue = back.copy()
        off_hue[2] = 118.
        self.assertFalse(seen_look(front, off_hue))
        front[1:3], back[1:3] = (126., 129.), (129., 125.)
        self.assertFalse(seen_look(front, back))

    def test_dim_scene_keeps_a_second_guest_with_different_relative_brightness(self):
        light = np.array([112., 132., 114., 97., 135., 116.])
        dark = np.array([82., 135., 109., 45., 126., 117.])
        turned = np.array([107., 138., 108., 77., 130., 123.])
        # 同一对原始颜色在暗光中接近，现场对比度仅参与去重，从不当作补点依据。
        self.assertTrue(same_look(light, dark))
        self.assertFalse(seen_look(light, dark, contrast=.48))
        self.assertFalse(seen_look(dark, light, contrast=.48))
        self.assertTrue(seen_look(light, turned, contrast=.48))
        patrol = VisitorPatrol(self.task)
        patrol.seen.append(light)
        dim = np.full((720, 1280, 3), 70, np.uint8)
        dim[:, 640:] = 130
        self.assertFalse(patrol.seen_before(dark, dim))
        self.assertTrue(patrol.seen_before(turned, dim))
        self.device.tap.assert_not_called()

    def test_visible_gray_guest_is_not_merged_with_both_views_of_earlier_guest(self):
        hat = np.array([235., 134., 124., 239., 127., 142.])
        blonde = np.array([240., 126., 138., 239., 134., 125.])
        gray = np.array([220., 129., 129., 168., 122., 122.])
        patrol = VisitorPatrol(self.task)
        patrol.seen.extend([hat, blonde])
        self.assertTrue(all(same_look(look, gray) for look in patrol.seen))
        frame = np.full((720, 1280, 3), 68, np.uint8)
        frame[:, 640:] = 166
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=(578, 332)), \
                patch("project_sekai.mysekai_visitors.appearance", return_value=gray):
            self.assertIsNotNone(patrol.candidate(frame, frame))
            patrol.seen.append(gray)
            self.assertIsNone(patrol.candidate(frame, frame))
        self.device.tap.assert_not_called()

    def test_clipped_hair_with_conflicting_shirt_colors_is_not_enough_for_a_match(self):
        gray = np.array([255., 127., 130., 250., 128., 130.])
        yellow = np.array([255., 128., 128., 250., 117., 174.])
        self.assertFalse(seen_look(gray, yellow))
        self.assertFalse(seen_look(yellow, gray))
        self.assertTrue(seen_look(gray, gray.copy()))
        # 一侧衣服明显变暗时，不能把玩家的影子或帽檐当成另一个人的衣服。
        yellow[3] = 143.
        self.assertTrue(seen_look(gray, yellow))

    def test_shirt_disagreement_preserves_a_separate_visitor_in_low_or_clipped_light(self):
        examples = [
            (.48, [103, 133, 112, 76, 128, 119], [112, 131, 117, 98, 134, 126]),
            (.63, [220, 121, 129, 189, 117, 134], [231, 119, 136, 213, 125, 143]),
            (.96, [255, 127, 132, 219, 113, 152], [255, 127, 132, 251, 118, 160]),
        ]
        patrol = VisitorPatrol(self.task)
        for contrast, first, second in examples:
            before, now = np.array(first, float), np.array(second, float)
            patrol.seen = [before]
            frame = self.frames["garden"]
            with self.subTest(contrast=contrast), \
                    patch("project_sekai.mysekai_visitors._garden_contrast", return_value=contrast):
                self.assertTrue(patrol.seen_before(now, frame, pin=(654, 335)))
                self.assertFalse(patrol.seen_before(now, frame, pin=(491, 335)))
                self.assertTrue(patrol.seen_before(before, frame, pin=(491, 335)))
                # 只有明暗变化，或只有色相变化，不能单独视为另一个人。
                for part in (slice(3, 4), slice(4, 6)):
                    changed = now.copy()
                    changed[part] = before[part]
                    self.assertTrue(patrol.seen_before(changed, frame, pin=(491, 335)))
        self.device.tap.assert_not_called()

    def test_torso_occlusion_only_vetoes_a_repeat_and_cannot_authorize_retry(self):
        original = np.array([227., 129., 129., 167., 121., 121.])
        occluded = np.array([232., 129., 128., 147., 184., 130.])
        different = np.array([244., 126., 144., 217., 137., 155.])
        self.assertFalse(same_look(original, occluded))
        self.assertTrue(seen_look(original, occluded))
        self.assertFalse(seen_look(original, different))
        patrol = VisitorPatrol(self.task)
        patrol.seen.append(original)
        pin = (658, 266)
        patrol.requested = pin, original
        frame = self.frames["garden"]
        self.task.previous_frame = self.task.last_frame = frame
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=pin), \
                patch("project_sekai.mysekai_visitors.appearance", return_value=occluded), \
                patch("project_sekai.mysekai_visitors.talk_button", return_value=(1058, 535)):
            self.assertFalse(patrol.retry_open())
            self.assertFalse(patrol.watch(frame, Pose(0., 0., 0.)))
            self.assertIsNone(patrol.candidate(frame, frame))
        self.device.tap.assert_not_called()

    def test_repeated_speaker_is_counted_once_without_discarding_any_conversation(self):
        patrol = VisitorPatrol(self.task)
        for name in ("一歌", "一歌", "穂波"):
            self.labels[168, 495] = name
            self.stage = "line"
            patrol.finish_talk()
        report = self.task.report
        self.assertEqual(report["dialogues"], [["一歌"], ["一歌"], ["穂波"]])
        self.assertEqual(report["dialogue_speakers"], ["一歌", "穂波"])
        self.assertIn("<dt>不同姓名</dt><dd>2</dd>", _stats(report["events"], 18))

    def test_miku_ocr_variant_only_normalizes_the_complete_name(self):
        self.labels[168, 495] = "三ク"
        self.assertEqual(VisitorPatrol(self.task).finish_talk(), ["ミク"])
        self.labels[168, 495] = "三クル"
        self.assertEqual(self.pages.speaker(self.frames["line"]), "三クル")

    def test_dithered_hair_only_suppresses_repeats_when_visible_in_both_frames(self):
        def occluded(cover, hair):
            frame = np.full((720, 1280, 3), cover, np.uint8)
            if hair:
                frame[281:309:3, 603:644:3] = hair
            return appearance(frame, (623, 270))

        original = occluded((242, 248, 239), (153, 110, 91))
        hat = occluded((218, 169, 226), (156, 111, 92))
        other = occluded((218, 169, 226), (96, 133, 157))
        hidden = occluded((218, 169, 226), None)
        self.assertFalse(same_look(original, hat))
        self.assertTrue(seen_look(original, hat))
        self.assertFalse(seen_look(original, other))
        self.assertFalse(seen_look(original, hidden))

    def test_light_hair_at_hat_edge_needs_both_colours_and_never_allows_another_tap(self):
        # 用定位标下实测的两侧颜色构造简图。玩家左右换位时，仍按来访者一侧和玩家一侧比较。
        def sample(x, head, clothes, outside, inside):
            y = 299
            h = round((54 + .165*y) / .835)
            lab = np.full((720, 1280, 3), (125, 128, 128), np.uint8)
            lab[y:y+h, x-h:x+h] = head
            lab[y+round(.6*h):y+h, x-h:x+h] = clothes
            left, right = (outside, inside) if x < 640 else (inside, outside)
            half, width = round(.2*h), round(.14*h)
            strip = lab[y+round(.12*h):y+round(.32*h), x-half:x+half]
            strip[:, :width], strip[:, -width:] = left, right
            return appearance(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), (x, y))

        original = sample(599, (240, 126, 136), (213, 137, 138), (244, 124, 136), (238, 132, 125))
        later = (232, 137, 124), (173, 125, 144)
        for x in (619, 661):
            covered = sample(x, *later, (236, 133, 131), (225, 141, 123))
            self.assertFalse(same_look(original, covered))
            self.assertTrue(seen_look(original, covered))
            self.assertTrue(seen_look(covered, original))
            self.assertFalse(seen_look(original, sample(x, *later, (225, 141, 123), (225, 141, 123))))
            self.assertFalse(seen_look(original, sample(x, *later, (225, 159, 142), (225, 141, 123))))
        self.assertFalse(seen_look(original, sample(640, *later, (236, 133, 131), (225, 141, 123))))
        patrol = VisitorPatrol(self.task)
        patrol.seen.append(original)
        pin = (661, 299)
        patrol.requested = pin, original
        frame = self.frames["garden"]
        self.task.previous_frame = self.task.last_frame = frame
        with patch("project_sekai.mysekai_visitors.active_visitor", return_value=pin), \
                patch("project_sekai.mysekai_visitors.appearance", return_value=covered), \
                patch("project_sekai.mysekai_visitors.talk_button", return_value=(1058, 535)):
            self.assertFalse(patrol.retry_open())
            self.assertIsNone(patrol.candidate(frame, frame))
            self.device.tap.assert_not_called()

    def test_receipt_failure_after_success_observes_new_state_instead_of_repeating(self):
        def fail_receipt(x, y):
            self.advance_page(x, y)
            if x == 1154:
                raise RuntimeError("回执未送达")
        self.device.tap.side_effect = fail_receipt
        self.assertEqual(VisitorPatrol(self.task).finish_talk(), ["一歌"])
        self.assertEqual(self.device.tap.call_count, 3)
        self.assertEqual(sum(e["kind"] == "talk_input_error" for e in self.task.report["events"]), 1)

    def test_missing_skip_label_closes_verified_menu_then_turns_page(self):
        self.labels[1120, 131] = ""
        def tap(x, y):
            if (x, y) == (1253, 27):
                self.stage = "line"
            elif (x, y) == (1080, 616):
                self.stage = "garden"
            else:
                self.advance_page(x, y)
        self.device.tap.side_effect = tap
        self.assertEqual(VisitorPatrol(self.task).finish_talk(), ["一歌"])
        self.assertEqual(self.device.tap.call_args_list, [call(1232, 48), call(1253, 27), call(1080, 616)])

    def test_unchanged_line_falls_back_to_alternate_tap_and_one_back(self):
        self.device.tap.side_effect = None
        self.device.checked_back.side_effect = lambda: setattr(self, "stage", "garden")
        self.assertEqual(VisitorPatrol(self.task).finish_talk(), ["一歌"])
        self.assertEqual(self.device.tap.call_args_list,
                         [call(1232, 48), call(1232, 48), call(1080, 616), call(640, 594)])
        self.device.checked_back.assert_called_once()

    def test_lost_visitor_is_not_counted_and_search_continues(self):
        self.stage = "garden"
        with patch.object(VisitorPatrol, "seek", side_effect=[True, False]) as seek:
            self.task.find_visitors()
        self.assertEqual(seek.call_count, 2)
        self.assertEqual(self.task.report["dialogues"], [])
        self.assertEqual(self.task.report["events"][-1]["kind"], "talk_missed")
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()

    def test_closed_dialogue_button_retries_only_for_same_target_and_only_once(self):
        self.stage = "garden"
        self.device.tap.side_effect = None
        for pin in ((630, 200), (830, 200), None):
            self.device.tap.reset_mock()
            patrol = VisitorPatrol(self.task)
            patrol.requested = (630, 200), np.zeros(6)
            with patch("project_sekai.mysekai_visitors.active_visitor", return_value=pin), \
                    patch("project_sekai.mysekai_visitors.appearance", return_value=np.zeros(6)), \
                    patch("project_sekai.mysekai_visitors.talk_button", return_value=(1058, 535)):
                self.assertIsNone(patrol.finish_talk())
            self.assertEqual(self.device.tap.call_count, int(pin == (630, 200)))
        self.assertNotIn("dialogues", self.task.report)

    def test_failed_read_invalidates_previous_observation_and_uses_new_frames(self):
        frame = self.frames["line"]
        self.device.screenshot.side_effect = [frame, DeviceReadError("失败"), frame, frame]
        self.assertEqual(self.task.wait(self.pages.talk_page, "对白")[0], "line")
        self.assertEqual(self.device.screenshot.call_count, 4)

    def test_stable_leftover_panels_try_back_once_then_the_verified_close_button(self):
        for kind, point in (("map", (42, 42)), ("menu", (1253, 26))):
            with self.subTest(kind=kind):
                self.device.reset_mock()
                self.stage = "panel"
                self.frames["panel"] = np.full_like(self.frames["line"], 135)
                self.pages.return_panel = Mock(return_value=(kind, "garden", point))
                self.device.tap.side_effect = lambda x, y: setattr(self, "stage", "garden")
                self.task.enter()
                self.device.checked_back.assert_called_once()
                self.device.tap.assert_called_once_with(*point)
                self.assertEqual(self.stage, "garden")

    def test_explicit_map_operation_and_transient_overlay_never_receive_escape(self):
        self.pages.return_panel = Mock(return_value=("map", "garden", (42, 42)))
        self.task.wait(Mock(side_effect=[False, False, True, True]), "地图定位")
        self.pages.return_panel.assert_not_called()
        self.task.wait(Mock(side_effect=[False, True, True]), "庭院", dismiss_panels=True)
        self.device.checked_back.assert_not_called()
        self.device.tap.assert_not_called()

    def test_nonadvancing_menu_and_confirm_are_bounded(self):
        self.stage = "confirm"
        self.device.tap.side_effect = None
        self.task.deadline = 10.
        with self.assertRaises(TimeoutError):
            VisitorPatrol(self.task).finish_talk()
        self.assertEqual(self.device.tap.call_args_list, [call(760, 424), call(760, 424), call(520, 424)])
        self.device.checked_back.assert_called_once()
        self.assertNotIn("dialogues", self.task.report)

    def test_changed_foreground_stop_or_persistent_loader_sends_no_input(self):
        self.stage = "confirm"
        self.device.checked_shell.return_value = "mCurrentFocus=Window{a u0 com.other.app/.MainActivity}"
        with self.assertRaisesRegex(RuntimeError, "前台"):
            VisitorPatrol(self.task).finish_talk()
        self.stopped = True
        with self.assertRaises(InterruptedError):
            VisitorPatrol(self.task).finish_talk()
        self.stopped = False
        self.pages.check_safe = lambda f: False
        self.task.deadline = self.now+2.
        with self.assertRaises(TimeoutError):
            VisitorPatrol(self.task).finish_talk()
        self.device.tap.assert_not_called()
        self.device.checked_back.assert_not_called()
