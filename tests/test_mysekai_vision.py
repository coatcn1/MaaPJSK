from pathlib import Path
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from project_sekai.mysekai_harvest import stable_targets, projected
from project_sekai.mysekai_chest import station_target, blueprint_boxes
from project_sekai.mysekai_resources import barrels, field_order, tone_rings
from project_sekai.mysekai_drops import chest_glows, drops
from project_sekai.mysekai_motion import GroundTracker, Motion, PatrolPath
from project_sekai.mysekai_pages import MySekaiPages, SITES, field_hud
from project_sekai.mysekai_vision import Target, beams, energy, hand_button, held_joystick
from project_sekai.mysekai_visitors import active_visitor, idle_visitors, speech, talk_button, visitors
from project_sekai.ocr import LineOcr, Reading


ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / ".local/mysekai-probe"


def weather_variants(frame):
    # 只改变场景，不把横贯全屏的人工接缝混入测试。界面叠层与天气分开处理。
    yield "原图", frame
    for name, gain, bias in [
        ("偏暖", (.65, .85, 1.08), (2, 4, 12)),
        ("暗光", (.52, .43, .41), (10, 0, 0)),
        ("过曝", (1.1, 1.2, 1.35), (10, 21, 12)),
        ("低对比", (.58, .61, .53), (88, 86, 86)),
    ]:
        changed = np.clip(frame * gain + bias, 0, 255).astype(np.uint8)
        changed[:79, :285] = frame[:79, :285]
        changed[:, 1175:] = frame[:, 1175:]
        changed[450:, 890:] = frame[450:, 890:]
        yield name, changed


class ReceiptTests(unittest.TestCase):
    def test_empty_pink_bolt_requires_a_known_position_and_three_empty_rings(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        bolt = np.array([(-1, -10), (6, -7), (1, -2), (5, 0), (-5, 8), (-2, 1), (-7, -1)])
        menu = (1112, 109)
        for center in (menu, (734, 327), (460, 307)):
            cv2.fillPoly(frame, [bolt + center], (135, 85, 255))
            self.assertIsNone(energy(frame, center))
            cv2.circle(frame, center, 31, (102, 68, 68), 16)
        self.assertEqual(energy(frame, menu), 0.)
        self.assertEqual(energy(frame), 0.)
        self.assertIsNone(energy(frame, (460, 307)))
        damaged = frame.copy()
        damaged[70:83, 1085:1140] = 0
        self.assertIsNone(energy(damaged, menu))
        frame[92:127, 1098:1126] = 0
        self.assertIsNone(energy(frame, menu))

    def test_memoria_kana_need_an_independent_reading_of_the_name(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[205:219, 238:245] = frame[205:219, 259:264] = (125, 68, 250)
        ocr = Mock()
        pages = MySekaiPages(None, ocr)
        for raw, expected in (("プルーグリーンメモリア", "ブルーグリーンメモリア"),
                              ("プルーケリーンメモリア", "ブルーグリーンメモリア"),
                              ("スカイプルーメモリア", "スカイブルーメモリア"),
                              ("ポピーレツドメモリア", "ポピーレッドメモリア"),
                              ("バツションイエローメモリア", "パッションイエローメモリア"),
                              ("バッションイエローメモリア", "パッションイエローメモリア"),
                              ("パツションイエローメモリア", "パッションイエローメモリア")):
            for label, score, valid in ((expected, .96, True), (expected, .94, False), ("ピンクメモリア", .99, False)):
                with self.subTest(raw=raw, label=label, score=score):
                    ocr.read.side_effect = [Reading(raw+"×1", .91), Reading(label, score)]
                    self.assertEqual(pages._material_row(frame, 191), (expected, 1) if valid else None)
                    self.assertLess(ocr.read.call_args.args[1][2], 238)

    def test_thin_cyan_sliver_disagrees_with_pink_bolt_and_survives_white_bolt(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        menu = (1112, 109)
        bolt = np.array([(-1, -10), (6, -7), (1, -2), (5, 0), (-5, 8), (-2, 1), (-7, -1)])
        cv2.circle(frame, menu, 31, (102, 68, 68), 16)
        frame[71:86, 1109:1112] = (255, 237, 102)
        cv2.fillPoly(frame, [bolt + menu], (135, 85, 255))
        self.assertIsNone(energy(frame, menu))
        cv2.fillPoly(frame, [bolt + menu], (255, 255, 255))
        self.assertGreater(energy(frame, menu), 0.)
        self.assertLess(energy(frame, menu), .03)
        cv2.circle(frame, menu, 31, (102, 68, 68), 16)
        self.assertIsNone(energy(frame, menu))

    def test_stick_requires_fixed_outer_rim_and_an_independent_inner_circle(self):
        frame = np.full((720, 1280, 3), 107, np.uint8)
        white = (255, 255, 255)
        cv2.circle(frame, (260, 500), 79, white, 2)
        self.assertIsNone(held_joystick(frame))
        for point in ((260, 412), (260, 500), (340, 502), (269, 475)):
            held = cv2.circle(frame.copy(), point, 38, white, 2)
            self.assertEqual(held_joystick(held), point)
            self.assertIsNone(held_joystick(np.roll(held, 30, axis=1)))
        self.assertIsNone(held_joystick(np.full_like(frame, 255)))

    def test_flashing_station_drop_with_a_detached_outer_ring(self):
        image = np.full((720, 1280, 3), 97, np.uint8)
        cv2.ellipse(image, (718, 605), (66, 45), 0, 0, 360, (241, 112, 231), -1)
        cv2.ellipse(image, (718, 616), (38, 25), 0, 0, 360, (255, 185, 255), -1)
        cv2.ellipse(image, (718, 606), (64, 43), 0, 216, 324, (255, 165, 245), 3)
        self.assertFalse(list(chest_glows(image)))
        cv2.ellipse(image, (718, 598), (68, 51), 0, 216, 324, (255, 165, 245), 3)
        point, = chest_glows(image)
        self.assertAlmostEqual(point.x, 718, delta=6)
        self.assertAlmostEqual(point.y, 620, delta=8)
        self.assertFalse(list(chest_glows(image, adjust_only=True)))
        far = np.roll(image, 149, axis=1)
        self.assertFalse(list(chest_glows(far)))
        hint, = chest_glows(far, adjust_only=True)
        self.assertEqual(hint.x, point.x+149)

    def test_occluded_chest_drop_needs_bright_core_and_two_upper_arcs(self):
        image = np.full((720, 1280, 3), 97, np.uint8)
        cv2.ellipse(image, (820, 570), (69, 52), 0, 0, 360, (241, 112, 231), -1)
        cv2.ellipse(image, (820, 580), (36, 24), 0, 0, 360, (255, 185, 255), -1)
        cv2.ellipse(image, (820, 569), (66, 48), 0, 199, 340, (255, 165, 245), 3)
        image[596:, 810:] = (106, 121, 90)
        self.assertEqual(list(chest_glows(image)), [])
        cv2.ellipse(image, (820, 579), (66, 48), 0, 199, 340, (255, 165, 245), 3)
        point, = chest_glows(image)
        self.assertAlmostEqual(point.x, 820, delta=12)
        self.assertAlmostEqual(point.y, 580, delta=14)
        nearby = drops(image, broad=True)
        self.assertEqual(len(nearby), 1)
        self.assertLess(np.hypot(nearby[0].x - point.x, nearby[0].y - point.y), 26)
        self.assertNotIn(point, drops(image))
        image[556:605, 783:858] = (242, 107, 238)
        self.assertEqual(list(chest_glows(image)), [])

    def test_duplicate_receipt_keeps_the_full_sentence_without_reading_extra_background(self):
        frame = np.full((720, 1280, 3), 166, np.uint8)
        frame[264:457] = 62
        cv2.circle(frame, (48, 48), 17, (255, 255, 255), 3)
        frame[208:230, 1218:1246] = 255
        frame[213:226, 1224:1240] = 65
        ocr = Mock()
        pages = MySekaiPages(None, ocr)
        for item in ("設計図", "レコード"):
            message = f"{item}を獲得しましたが、すでに所持していたため「余った{item}」として獲得しました。"

            def read(_, box):
                x1, y1, x2, y2 = box
                if x1 > 182 or x2 < 1086 or y1 > 405 or y2 < 430:
                    return Reading(message[1:-2], .99)
                return Reading(message + ("。" if x2 > 1100 else ""), .99)

            ocr.read.side_effect = read
            self.assertEqual(pages.reward_banner(frame), message)
        ocr.read.side_effect = None
        for text, confidence in ((message + "。", .99), (message, .87), (message.replace("余ったレコード", "余った設計図"), .99),
                                 (message[:-3] + "すか？", .99), ("「鍵」を使用しますか？", .99)):
            with self.subTest(text=text, confidence=confidence):
                ocr.read.return_value = Reading(text, confidence)
                self.assertIsNone(pages.reward_banner(frame))
        ocr.read.return_value = Reading(message, .99)
        for a, b, x, y in ((18, 78, 18, 78), (197, 242, 1208, 1257),
                           (260, 270, 0, 1280), (450, 460, 0, 1280)):
            changed = frame.copy()
            changed[a:b, x:y] = 0
            self.assertIsNone(pages.reward_banner(changed))

    def test_material_spelling_corrections_require_an_independent_full_label(self):
        frame = np.full((720, 1280, 3), 110, np.uint8)
        frame[205:219, 238:245] = frame[205:219, 259:264] = (125, 68, 250)
        ocr = Mock()
        pages = MySekaiPages(None, ocr)
        for raw, expected in (("彩虹のピードロ", "彩虹のビードロ"), ("彩虹のビードロ・", "彩虹のビードロ"),
                              ("わわコットン", "ふわふわコットン"), ("ふわふわコットン・", "ふわふわコットン")):
            for label, confidence, valid in ((expected, .96, True), (expected, .94, False), ("別の品", .99, False)):
                with self.subTest(raw=raw, label=label, confidence=confidence):
                    ocr.read.side_effect = [Reading(raw+"×2", .97), Reading(label, confidence)]
                    self.assertEqual(pages._material_row(frame, 191), (expected, 2) if valid else None)
                    self.assertLess(ocr.read.call_args.args[1][2], 238)
        ocr.read.side_effect = [Reading("別のピードロ×2", .97)]
        self.assertEqual(pages._material_row(frame, 191), ("別のピードロ", 2))

    def test_long_blueprint_label_uses_centered_text_not_trailing_background(self):
        frame = np.full((720, 1280, 3), 166, np.uint8)
        frame[235:485] = 62
        cv2.circle(frame, (48, 48), 17, (255, 255, 255), 3)
        frame[208:230, 1218:1246] = 255
        frame[213:226, 1224:1240] = 65
        frame[438:457, 355:924] = 255
        message = "「あわいろアクアドロップの鏡台の設計図」を獲得しました。"
        ocr = Mock()
        ocr.read.side_effect = lambda _, box: Reading(message if box == (345, 430, 934, 465) else message+"。", .99)
        pages = MySekaiPages(None, ocr)
        self.assertEqual(pages.reward_banner(frame), message)
        for text in ("「設計図」を購入しますか？", "「設計図」を獲得しましたか？", "「設計図」を獲得しました。。"):
            with self.subTest(text=text):
                ocr.read.side_effect = None
                ocr.read.return_value = Reading(text, .99)
                self.assertIsNone(pages.reward_banner(frame))
        ocr.read.return_value = Reading(message, .99)
        for a, b, x, y in ((18, 78, 18, 78), (197, 242, 1208, 1257), (230, 241, 0, 1280)):
            changed = frame.copy()
            changed[a:b, x:y] = 0
            self.assertIsNone(pages.reward_banner(changed))


class MotionTests(unittest.TestCase):
    def test_motion_uses_background_not_the_stationary_avatar(self):
        rng = np.random.default_rng(3)
        field = np.full((720, 1280, 3), (160, 124, 69), np.uint8)
        for x, y, r, c in rng.integers([80, 80, 3, 15], [1170, 640, 16, 245], (600, 4)):
            cv2.circle(field, (int(x), int(y)), int(r), (int(c),) * 3, -1)
        moved = cv2.warpAffine(field, np.float32([[1, 0, -102], [0, 1, 65]]), (1280, 720))
        avatar = rng.integers(0, 255, (190, 200, 3), np.uint8)
        field[250:440, 540:740] = moved[250:440, 540:740] = avatar
        tracker = GroundTracker()
        for (name, first), (_, second) in zip(weather_variants(field), weather_variants(moved)):
            with self.subTest(name=name):
                motion = tracker.estimate(tracker.features(first), tracker.features(second))
                self.assertIsNotNone(motion)
                self.assertAlmostEqual(motion.dx, 102, delta=4)
                self.assertAlmostEqual(motion.dy, -65, delta=4)
                point = projected(Target(760, 288, .91), motion)
                self.assertAlmostEqual(point.x, 658, delta=4)
                self.assertAlmostEqual(point.y, 353, delta=4)

    def test_no_movement_estimate_on_blank_or_ambiguous_frame(self):
        tracker = GroundTracker()
        blank = tracker.features(np.full((720, 1280, 3), 255, np.uint8))
        self.assertIsNone(tracker.estimate(blank, blank))
        self.assertIsNone(projected(Target(499, 290, .9), None))

    def test_ground_shift_requires_distributed_texture_and_projects_the_ground(self):
        tracker = GroundTracker()
        rng = np.random.default_rng(83)
        texture = rng.integers(60, 108, (840, 1000, 3), np.uint8)
        texture = cv2.GaussianBlur(texture, (5, 5), .9)
        y, x = np.mgrid[:720, :1280].astype(np.float32)
        scale = 1 + .0013 * (y-417)

        def field(dx, dy):
            return cv2.remap(texture, 500+((x-640)/scale+dx)*.5, 635+((y-417)/scale+dy)*.5,
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        first, after = field(0, 0), field(204, -86)
        motion = tracker.ground_shift(first, after)
        self.assertTrue(motion.ground)
        self.assertAlmostEqual(motion.dx, 204, delta=3)
        self.assertAlmostEqual(motion.dy, -86, delta=3)
        px, py = motion.project(640, 417)
        self.assertAlmostEqual(px, 410, delta=4)
        self.assertAlmostEqual(py, 514, delta=4)
        self.assertIsNone(tracker.ground_shift(first*0, after))
        self.assertIsNone(tracker.ground_shift(first, cv2.flip(first, -1)))

    def test_short_steps_have_limits_and_blockage_changes_direction(self):
        path = PatrolPath()
        self.assertEqual(path.explore((1, 0))[1], 0)
        path.observe(Motion(0, 0, 35), 110, 0, 920)
        self.assertLessEqual(path.explore((1, 0))[0], 0)
        self.assertEqual(path.stuck, 1)
        path.observe(None, 110, 0, 920)
        self.assertEqual(path.lost, 1)
        path.observe(Motion(110, 0, 35), 110, 0, 620)
        self.assertEqual((path.lost, path.stuck), (0, 0))
        self.assertLessEqual(path.approach(Target(40, 666, .8))[2], 1300)
        with self.assertRaises(ValueError):
            path.steer(0, 0)

    def test_water_can_use_one_compatible_landmark_but_not_ambiguity_or_reverse(self):
        point = Target(486, 115, .91)
        moved = Target(534, 161, .91)
        swipe = (-46, -127, 1200)
        shift = GroundTracker.landmark_shift(point, [moved], swipe)
        self.assertEqual(projected(point, shift), moved)
        self.assertIsNone(GroundTracker.landmark_shift(point, [moved, Target(532, 169, .9)], swipe))
        self.assertIsNone(GroundTracker.landmark_shift(point, [moved], (46, 127, 1200)))
        self.assertIsNone(GroundTracker.landmark_shift(point, [moved], (-46, -127, 200)))
        self.assertIsNone(GroundTracker.landmark_shift(point, [point], swipe))
        dx, dy, _ = PatrolPath().follow_resource(Target(608, 191, .9))
        self.assertGreater(dx, 0)
        self.assertLess(dy, 0)

    def test_rejected_object_follows_camera_motion(self):
        path = PatrolPath()
        path.skip(Target(330, 487, .9))
        path.observe(Motion(-130, 50, 20), -100, 50, 840)
        self.assertFalse(path.allowed(Target(460, 437, .9)))
        self.assertTrue(path.allowed(Target(774, 335, .9)))


class VisionTests(unittest.TestCase):
    def test_map_fade_rejects_border_fragments_before_ocr_and_accepts_later_here(self):
        frame = np.full((720, 1280, 3), 60, np.uint8)
        labels = {(158, 34): "天気予報", (560, 635): "マイホーム", (395, 346): "願いの砂浜",
                  (468, 112): "HERE!"}

        def read(image, box):
            x, y, right, bottom = box
            self.assertTrue(0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0])
            return Reading(labels.get(box[:2], ""), .98)

        pages = MySekaiPages(None, Mock())
        pages.ocr.read.side_effect = read
        for x, y in ((175, 1), (0, 395), (1184, 399)):
            frame[y:y+30, x:x+96] = (131, 112, 248)
            frame[y+4:y+26, x+10:x+86] = 255
        self.assertIsNone(pages.current_site(frame))
        self.assertEqual(pages.ocr.read.call_count, 2)
        frame[116:146, 472:568] = (131, 112, 248)
        frame[120:142, 482:558] = 255
        self.assertEqual(pages.current_site(frame), "beach")

    def test_map_needs_location_and_legible_name(self):
        frame = np.full((720, 1280, 3), 60, np.uint8)
        labels = {(158, 34): "天気予報", (560, 635): "マイホーム", (68, 620): "忘れ去られた場所",
                  (180, 398): "HERE!"}
        frame[402:434, 184:272] = (130, 110, 250)
        frame[406:429, 192:258] = 255
        ocr = Mock()
        ocr.read.side_effect = lambda f, box: Reading(labels.get(box[:2], ""), .96)
        pages = MySekaiPages(None, ocr)
        self.assertEqual(pages.current_site(frame), "ruins")
        self.assertEqual(pages.destination(frame, "ruins"), SITES["ruins"].target)
        self.assertIsNone(pages.destination(frame, "flowers"))
        labels[180, 398] = "HELP"
        self.assertIsNone(pages.current_site(frame))
        labels[180, 398] = "HERE!"
        labels[68, 620] = "祝祭の庭園"
        self.assertIsNone(pages.current_site(frame))
        self.assertIsNone(pages.destination(frame, "ruins"))

    def test_blank_menu_and_playing_are_not_fields(self):
        nav = Mock(threshold=.85)
        nav.match.return_value = 1., (0, 0)
        pages = MySekaiPages(nav, None)
        for brightness in (0, 255):
            frame = np.full((720, 1280, 3), brightness, np.uint8)
            self.assertFalse(field_hud(frame))
            self.assertFalse(pages.check_safe(frame))
            self.assertEqual(beams(frame), [])
            self.assertIsNone(energy(frame))
            self.assertIsNone(hand_button(frame))
        with self.assertRaisesRegex(RuntimeError, "演奏"):
            pages.check_safe(np.full((720, 1280, 3), 119, np.uint8))
        self.assertFalse(field_hud(frame[:400]))

    def test_fleeting_sparkles_are_not_stable_targets(self):
        first, second = [Target(510, 297, .87)], [Target(511, 296, .86), Target(307, 449, .93)]
        self.assertEqual(stable_targets(first, second, lambda f: f), second[:1])
        self.assertEqual(stable_targets([], second, lambda f: f), [])

    def test_weather_changes_priority_without_disabling_any_site(self):
        sites = set(SITES) - {"garden"}
        for weather, first in (("流星群", "flowers"), ("水中", "flowers"), ("雷", "flowers"),
                               ("晴れ", "ruins"), ("夕焼け", "ruins"), ("曇り", "beach"), ("雨", "meadow"),
                               ("雨の夜", "meadow"), (None, "beach")):
            order = field_order(weather)
            self.assertEqual(set(order), sites)
            self.assertEqual(order[0], first)

    def test_weather_icon_noise_does_not_create_a_new_forecast(self):
        pages = MySekaiPages(None, Mock())
        for text, expected in (("🌈虹", "虹"), ("の虹", "虹"), ("😊夕焼け", "夕焼け"),
                               ("の夕焼け", "夕焼け"), ("雨の夜", "雨の夜"), ("の虹色", "の虹色")):
            pages.ocr.read.return_value = Reading(text, .95)
            self.assertEqual(pages.weather(None), expected)

    def test_weak_single_character_weather_needs_both_header_lines(self):
        for second, third, expected in [
            (Reading("雨", .99), Reading("RAIN", .99), "雨"),
            (Reading("雨", .99), Reading("RAINBOW", .99), None),
            (Reading("雨", .93), Reading("RAIN", .99), None),
        ]:
            pages = MySekaiPages(None, Mock())
            pages.ocr.read.side_effect = [Reading("雨", .64), second, third]
            self.assertEqual(pages.weather(None), expected)

    def test_evening_icon_needs_an_independent_english_reading_when_uncertain(self):
        for label, expected in (("EVENING", "夕焼け"), ("EVENINO", None), ("RAIN", None)):
            pages = MySekaiPages(None, Mock())
            pages.ocr.read.side_effect = [Reading("😊夕焼け", .82), Reading("夕焼け", .96), Reading(label, .97)]
            self.assertEqual(pages.weather(None), expected)

    def test_empty_ring_requires_cyan_ellipse_and_clear_interior(self):
        blank = np.zeros((720, 1280, 3), np.uint8)
        self.assertFalse(tone_rings(blank))
        cv2.ellipse(blank, (388, 292), (92, 44), 0, 0, 360, (255, 213, 122), 4)
        self.assertEqual(len(tone_rings(blank)), 1)
        cv2.circle(blank, (388, 292), 17, (255, 255, 255), -1)
        self.assertFalse(tone_rings(blank))


class LocalMySekaiTests(unittest.TestCase):
    def image(self, name):
        path = PROBE / (name + ".png")
        if not path.is_file():
            self.skipTest("没有本机 MySEKAI 截图")
        return cv2.imread(str(path))

    def test_actual_site_labels_and_position(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        for name, site in [("06_map", "garden"), ("ruinsmap_after", "ruins"), ("flower_map_after", "flowers"),
                           ("plains_map_after", "meadow"), ("beach_map_after", "beach")]:
            with self.subTest(name=name):
                frame = self.image(name)
                self.assertEqual(pages.current_site(frame), site)
                self.assertEqual(pages.map_back(frame, site), (42, 42))
                self.assertIsNone(pages.map_back(frame, "unknown"))
                for key, destination in SITES.items():
                    self.assertEqual(pages.destination(frame, key), destination.target)
        self.assertIsNone(pages.current_site(self.image("weather_after")))

    def test_rain_header_and_meteor_shower_are_distinct(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        self.assertEqual(pages.weather(self.image("rainSurveyA/weather")), "雨")
        self.assertEqual(pages.weather(self.image("weather_before")), "流星群")

    def test_barrel_in_shallows_and_red_toolbox_are_distinct(self):
        for name, x, y in [("meteorC/beach-08", 274, 161), ("meteorD/beach-16", 546, 416)]:
            a, b = self.image(name+"a"), self.image(name+"b")
            seen = stable_targets(a, b, barrels)
            self.assertEqual(len(seen), 1)
            self.assertAlmostEqual(seen[0].x, x, delta=6)
            self.assertAlmostEqual(seen[0].y, y, delta=6)
        for name in ("meteorB/beach-05b", "meteorC/beach-05b", "meteorC/beach-16b"):
            self.assertFalse(barrels(self.image(name)))
        for name in ("meteorA/flowers-09b", "meteorB/beach-01b", "meteorB/beach-06b"):
            self.assertFalse(beams(self.image(name)))
        self.assertTrue(beams(self.image("meteorC/beach-08b"), threshold=.54))

    def test_paper_plane_box_closed_and_opened(self):
        for name in ("purple1_1", "ruins_repeat_stable_after", "step1_0"):
            self.assertEqual(len(blueprint_boxes(self.image(name))), 1)
        for name in ("meteorA/ruins-00b", "map_return_after", "drop_dismiss2_after", "white2_1"):
            self.assertFalse(blueprint_boxes(self.image(name)))

    def test_actual_beams_and_motion_under_simulated_weather(self):
        first, second = self.image("step6_1"), self.image("step7_1")
        tracker = GroundTracker()
        for (name, frame), (_, after) in zip(weather_variants(first), weather_variants(second)):
            with self.subTest(name=name):
                self.assertTrue(field_hud(frame))
                targets = beams(frame)
                for x, y in [(421, 234), (775, 151), (581, 128), (80, 531)]:
                    self.assertTrue(any(abs(t.x-x) <= 8 and abs(t.y-y) <= 8 for t in targets))
                motion = tracker.estimate(tracker.features(frame), tracker.features(after))
                self.assertAlmostEqual(motion.dx, -136, delta=7)
                self.assertAlmostEqual(motion.dy, -93, delta=7)

    def test_actual_hud_hand_stars_and_energy(self):
        for name in ("step9_1", "gather_before", "gather_1_2"):
            self.assertEqual(hand_button(self.image(name)), (1063, 540))
        frame = self.image("step9_1")
        frame[550:571, 1027:1064] = 0
        self.assertIsNone(hand_button(frame))
        for name in ("06_map", "05_mysekai", "step1_0", "gather_late"):
            self.assertIsNone(hand_button(self.image(name)))
            self.assertIsNone(energy(self.image(name)))
        self.assertGreater(energy(self.image("gather_1_2")), .98)
        self.assertAlmostEqual(energy(self.image("gather_2")), .95, delta=.02)

    def test_low_texture_beach_ground_moves_on_all_three_steps(self):
        tracker = GroundTracker()
        frames = [self.image(f"meteorA/beach-{i:02d}b") for i in range(4)]
        for a, b in zip(frames, frames[1:]):
            motion = tracker.ground_shift(a, b)
            self.assertGreaterEqual(motion.inliers, 10)
            self.assertAlmostEqual(motion.dx, 249, delta=10)
            self.assertAlmostEqual(motion.dy, -86, delta=5)

    def test_menu_needs_home_tile_and_lightning(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        frame = self.image("home_menu_after")
        self.assertAlmostEqual(energy(frame, (1112, 109)), .95, delta=.02)
        self.assertEqual(pages.exit_home(frame), (1177, 621))
        self.assertEqual(pages.close_menu(frame), (1253, 26))
        self.assertEqual(pages.return_panel(frame, None), ("menu", None, (1253, 26)))
        self.assertEqual(pages.return_panel(self.image("06_map"), "garden"), ("map", "garden", (42, 42)))
        self.assertIsNone(pages.return_panel(self.image("plains_map_after"), "garden"))
        self.assertIsNone(pages.return_panel(self.image("dropwalk_1"), "garden"))
        self.assertFalse(field_hud(frame))
        frame[618:669, 1170:1245] = 255
        self.assertIsNone(pages.exit_home(frame))
        self.assertIsNone(pages.exit_home(self.image("06_map")))

    def test_reward_banners_are_statements_not_confirmations(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        banner = self.image("dropwalk_1")
        self.assertIn("草の生えた石", pages.reward_banner(banner))
        self.assertIn("余った設計図", pages.reward_banner(self.image("drop_dismiss_after")))
        self.assertIsNone(pages.reward_banner(self.image("drop_dismiss2_after")))
        self.assertIsNone(pages.reward_banner(self.image("home_menu_after")))
        pages.ocr = Mock()
        pages.ocr.read.return_value = Reading("「鍵」を使用しますか？", .99)
        self.assertIsNone(pages.reward_banner(banner))

    def test_record_banner_needs_both_item_icon_and_acquisition_sentence(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        frame = self.image("record_reward")
        self.assertEqual(pages.reward_banner(frame), "レコードを獲得しました。")
        frame[348:410, 650:715] = 0
        self.assertIsNone(pages.reward_banner(frame))

    def test_walking_visitors_and_fountain_have_different_motion(self):
        fountain = [self.image("visitorsA_" + str(i)) for i in range(8)]
        self.assertEqual(visitors(fountain), [])
        self.assertEqual(visitors(fountain[1:5]), [])
        crossing = [self.image("visitorsB_" + str(i)) for i in range(4, 8)]
        approaching = visitors(crossing)
        self.assertTrue(any(1110 <= t.x <= 1180 and 365 <= t.y <= 405 for t in approaching))
        present, gone = self.image("visitor3_2"), self.image("visitor4_0")
        self.assertEqual(len(visitors([gone, present])), 2)
        self.assertEqual(visitors([present, gone]), [])

    def test_garden_layout_glyphs_over_dark_tree_and_outdoor_hud(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        self.assertTrue(pages.garden(self.image("yardBackB/failure")))
        self.assertFalse(pages.garden(self.image("rainExpandedA/meadow-000")))
        hidden = self.image("yardBackB/failure")
        hidden[18:72, 97:158] = 0
        self.assertFalse(pages.garden(hidden))

    def test_garden_camera_drift_fountain_and_real_guest_at_screen_edge(self):
        def seen(folder, n):
            return visitors([self.image(f"{folder}/{name}-{n:03}") for name in ("earlier", "search")])

        self.assertEqual(seen("yardBackA", 60), [])
        self.assertEqual(seen("yardBackA", 32), [])
        self.assertEqual(seen("yardBackB", 7), [])
        self.assertTrue(any(78 <= p.x <= 116 and 391 <= p.y <= 435 for p in seen("yardBackA", 63)))

    def test_turning_visitor_remains_visible_beside_someone_speaking(self):
        left = self.image("visitor8_0")
        right = self.image("visitor8_1_ready")
        candidates = visitors([left, right])
        self.assertTrue(any(335 < p.x < 390 and 330 < p.y < 397 for p in candidates))
        self.assertTrue(any(460 < p.x < 530 and 450 < p.y < 520 for p in candidates))
        for (weather, earlier), (_, current) in zip(weather_variants(left), weather_variants(right)):
            with self.subTest(weather=weather):
                targets = idle_visitors(earlier, current)
                self.assertTrue(any(460 < p.x < 530 and 450 < p.y < 520 for p in targets))

    def test_piano_decoration_and_reused_frame_are_not_visitors(self):
        first, second = self.image("seekB/2move"), self.image("seekB/3visitor")
        self.assertFalse(idle_visitors(first, second))
        frame = self.image("visitor8_0")
        self.assertFalse(idle_visitors(frame, frame))
        self.assertFalse(idle_visitors(self.image("visitor4_0"), self.image("visitor3_2")))

    def test_nearby_visitor_needs_talk_button_and_pin(self):
        self.assertEqual(speech(self.image("visitor5_1"))[0].x, 977)
        for name in ("visitor5_1", "visitor_chat_before", "visitor6_1", "step9_1"):
            frame = self.image(name)
            self.assertIsNone(active_visitor(frame))
            self.assertIsNone(talk_button(frame))
        for name in ("visitor7_1", "visitor9_0"):
            frame = self.image(name)
            self.assertEqual(talk_button(frame), (1058, 535))
            x, y = active_visitor(frame)
            frame[y-54:y+3, x-26:x+26] = 0
            self.assertIsNone(active_visitor(frame))

    def test_dialogue_completion_and_memoria_are_separate_observations(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        self.assertIsNone(pages.dialogue(self.image("seekB/chat_05")))
        self.assertEqual(pages.dialogue(self.image("seekB/chat_44")), "志歩")
        self.assertIsNone(pages.material(self.image("seekB/chat_44")))
        self.assertEqual(pages.material(self.image("finishA/progress018")), ("イエローグリーンメモリア", 1))
        self.assertEqual(pages.material(self.image("finishA/after00")), ("イエローグリーンメモリア", 1))
        self.assertIsNone(pages.material(self.image("finishA/after21")))

    def test_barrel_yields_two_distinct_items_and_partial_animation_is_ignored(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        self.assertEqual(pages.materials(self.image("coastPickB/039-move")),
                         (("おもたい木材", 1), ("設計図のきれはし", 1)))
        self.assertEqual(pages.materials(self.image("coastPickB/028-move")), ())

    def test_two_material_rows_with_a_low_confidence_full_line(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        for name in ("gather-1-pickup-1", "finish"):
            self.assertEqual(pages.materials(self.image("ruinsProbeA/"+name)),
                             (("モーター", 1), ("最高のツルハシの先端", 1)))

    def test_short_material_name_is_read_independently_from_quantity(self):
        pages = MySekaiPages(None, LineOcr(ROOT / "resource/models/song_title_ocr"))
        for name in ("barrelFocusA/items-24", "barrelFocusA/items-25"):
            frame = self.image(name)
            self.assertEqual(pages._material_row(frame, 10), ("月光石", 1))
        # 前一帧第二行的数量被星光遮挡，此时不能从后续完整的提示倒推。
        self.assertIsNone(pages._material_row(self.image("barrelFocusA/items-24"), 63))
        self.assertEqual(pages._material_row(self.image("barrelFocusA/items-25"), 63), ("設計図のきれはし", 1))

    def test_closed_chest_needs_rim_and_railway_even_in_other_light(self):
        a, b = self.image("white2_1"), self.image("white3_0")
        for (name, first), (_, second) in zip(weather_variants(a), weather_variants(b)):
            with self.subTest(name=name):
                chest = station_target(first, second)
                self.assertGreaterEqual(chest.score, .77)
                self.assertAlmostEqual(chest.x, 870, delta=8)
                self.assertAlmostEqual(chest.y, 405, delta=13)
        for n in ("drop_dismiss2_after", "purple1_1", "step1_0", "step6_1", "white3_1", "homewarp_after", "plains_after"):
            frame = self.image(n)
            self.assertIsNone(station_target(frame, frame))

    def test_station_approach_sees_closed_box_beyond_interaction_distance_in_rain(self):
        frame = self.image("station-rain-platform")
        target = station_target(frame, frame)
        self.assertIsNotNone(target)
        self.assertGreater(target.distance, 300.)
        self.assertAlmostEqual(target.x, 974., delta=15.)
        self.assertAlmostEqual(target.y, 528., delta=13.)
        self.assertIsNone(hand_button(frame))
        for name in ("ruins-platform", "ruins-chest", "ruins-last"):
            opened = self.image("stationWalkD/" + name)
            self.assertIsNone(station_target(opened, opened))

    def test_nearby_drops_are_not_a_pile_or_open_box(self):
        item = drops(self.image("station1_1"))
        self.assertEqual(len(item), 1)
        self.assertAlmostEqual(item[0].x, 511, delta=8)
        self.assertAlmostEqual(item[0].y, 354, delta=12)
        item = drops(self.image("map_return_after"), broad=True)
        self.assertEqual(len(item), 1)
        self.assertAlmostEqual(item[0].x, 780, delta=8)
        self.assertAlmostEqual(item[0].y, 498, delta=12)
        for n in ("step6_1", "drop_dismiss2_after", "white2_1"):
            self.assertFalse(drops(self.image(n), broad=True))
            self.assertFalse(drops(self.image(n)))

    def test_tilted_lid_on_the_other_side_of_the_rail(self):
        for name, frame in weather_variants(self.image("record_scaled")):
            with self.subTest(name=name):
                chest = station_target(frame, frame)
                self.assertGreaterEqual(chest.score, .8)
                self.assertLess(chest.distance, 216)
                self.assertAlmostEqual(chest.x, 525, delta=8)
                self.assertAlmostEqual(chest.y, 520, delta=15)

    def test_arched_lid_above_an_empty_compartment_is_not_a_closed_chest(self):
        for name, frame in weather_variants(self.image("stationWalkD/ruins-chest")):
            with self.subTest(name=name):
                self.assertIsNone(station_target(frame, frame))

    def test_front_of_chest_when_partly_hidden_by_player(self):
        first, second = self.image("r2122336"), self.image("r2122337")
        for (name, a), (_, b) in zip(weather_variants(first), weather_variants(second)):
            with self.subTest(name=name):
                chest = station_target(a, b)
                self.assertGreaterEqual(chest.score, .77)
                self.assertLess(chest.distance, 170)
                self.assertEqual(hand_button(b), (1063, 540))
        self.assertIsNone(station_target(self.image("r2122240"), second))

    def test_square_on_chest_by_the_tracks(self):
        first, second = self.image("r3122817"), self.image("r3122818")
        for (name, a), (_, b) in zip(weather_variants(first), weather_variants(second)):
            with self.subTest(name=name):
                chest = station_target(a, b)
                self.assertGreaterEqual(chest.score, .77)
                self.assertAlmostEqual(chest.x, 772, delta=10)
                self.assertAlmostEqual(chest.y, 426, delta=10)
