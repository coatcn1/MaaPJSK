from pathlib import Path
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from project_sekai.login_popup import notice_popup, reward_popup, standard_dialog
from project_sekai.ocr import LineOcr, Reading


ROOT = Path(__file__).resolve().parents[1]


class DialogTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((720, 1280, 3), 90, np.uint8)
        self.frame[248:472, 251:1029] = (242, 235, 235)
        self.ocr = Mock()
        self.ocr.read.side_effect = lambda _, box: Reading(self.labels.get(box, ""), .99)

    def test_only_one_confirmed_retry_action_on_a_network_error(self):
        self.frame[401:443, 665:855] = (215, 225, 102)
        for button, body, kind in [
                ("リトライ", "通信エラー", "network"),
                ("再試行", "通信に失敗しました。", "network"),
                ("再接続", "接続が切れました", "network"),
                ("OK", "通信エラー", "blocked"),
                ("購入", "通信エラー", "blocked"),
                ("リトライ", "ライブ失敗", "blocked")]:
            with self.subTest(button=button, body=body):
                self.labels = {(680, 403, 840, 441): button, (346, 269, 934, 311): body}
                popup = standard_dialog(self.frame, self.ocr)
                self.assertEqual(popup.kind, kind)
                self.assertEqual(popup.point, (760, 422) if kind == "network" else None)

    def test_close_requires_neutral_button_and_central_information_dialog(self):
        self.labels = {(560, 402, 720, 442): "閉じる"}
        self.assertEqual(standard_dialog(self.frame, self.ocr).kind, "blocked")
        self.frame[401:443, 533:747] = 255
        self.assertEqual(standard_dialog(self.frame, self.ocr).point, (640, 422))
        self.labels = {(560, 402, 720, 442): "OK"}
        self.assertEqual(standard_dialog(self.frame, self.ocr).kind, "blocked")
        self.frame[:, :300] = 0
        self.assertIsNone(standard_dialog(self.frame, self.ocr))

    def test_no_notice_close_point_without_a_cross(self):
        self.frame[27:64, 1128:1168] = 255
        self.frame[35:56, 1137:1158] = 45
        self.assertIsNone(notice_popup(self.frame).point)

    def test_obtained_text_without_reward_band_is_not_enough(self):
        self.labels = {(512, 402, 766, 437): "報酬を獲得しました。"}
        self.assertIsNone(reward_popup(self.frame, self.ocr, managed=True))

    def test_login_bonus_heading_is_matched_in_full_on_restart(self):
        self.frame[271:450] = (118, 96, 82)
        self.frame[409:428, 530:749] = 255
        self.labels = {(512, 402, 766, 437): "報酬を獲得しました。", (506, 135, 1126, 231): "LOGIN BONUS"}
        self.assertEqual(reward_popup(self.frame, self.ocr, managed=False).kind, "reward")
        self.labels[(506, 135, 1126, 231)] = "LIVE BONUS"
        self.assertIsNone(reward_popup(self.frame, self.ocr, managed=False))


class LocalLoginCaptureTests(unittest.TestCase):
    def test_local_login_campaigns_and_lookalikes(self):
        root = ROOT / ".local"
        images = {
            "login-recovery-1228/frame-02-before-back": "reward",
            "login-recovery-1228/frame-07-before-back": "reward",
            "login-recovery-1228/frame-12-after-back": None,
            "challenge-probe/initial": "reward",
            "challenge-probe/next": "reward",
            "uu-start-probe/game6": None,
            "uu-start-probe/stamp_info": "close",
            "uu-start-probe/reward_preview": "blocked",
            "captures/recovery_ok": "blocked",
            "captures/recovery_popup_1": "blocked",
            "ad-rewards-20261007/watch-confirm": "blocked",
            "challenge-probe/live": None,
        }
        if not all((root / f"{key}.png").is_file() for key in images):
            self.skipTest("未保留本机登录与弹窗回放帧")
        ocr = LineOcr(ROOT / "resource/models/song_title_ocr")
        for key, expected in images.items():
            with self.subTest(key=key):
                frame = cv2.imread(str(root / f"{key}.png"))
                popup = standard_dialog(frame, ocr) or reward_popup(frame, ocr, managed=False)
                self.assertEqual(popup.kind if popup else None, expected)
