"""Offline rejection-dialog checks. These tests never load a model or click."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from .bid_rejection import ACK_POINT, rejection_state


MESSAGE = "出价过低，请按最新价格重新出价"


class BidRejectionTests(TestCase):
    def setUp(self):
        self.im = np.zeros((800, 1280, 3), np.uint8)
        for x in range(497, 780, 20):
            self.im[382:399, x:x+12] = 255
        self.im[451:466, 560:576, 1] = 201
        self.im[451:466, 637:649] = self.im[451:466, 655:667] = 255
        self.reader = Mock()

    def read(self, image, text=MESSAGE, confidence=.99, label="确定", lit=.99):
        self.reader.read.side_effect = [(text, confidence), (label, lit)]
        return rejection_state(image, self.reader)

    def test_whitespace_and_comma_variations(self):
        for comma in ("，", ", ", "", " "):
            self.assertIs(self.read(self.im, MESSAGE.replace("，", comma)), True)

    def test_exact_message_and_button_required(self):
        for text in ("房间出现问题，请稍后再试", "出价失败，余额不足", "确认支付抢拍费用", "确定"):
            self.assertIsNone(self.read(self.im, text))
        for text in ("出价过低", "请按最新价格重新出价", MESSAGE + "确认支付"):
            self.assertIs(self.read(self.im, text), False)
        self.assertIs(self.read(self.im, confidence=.79), False)
        self.assertIs(self.read(self.im, lit=.78), False)
        for label in ("确认", "取消", "继续", "确定购买", ""):
            self.assertIs(self.read(self.im, label=label), False)

    def test_missing_checkmark_disabled_or_obscured_button(self):
        for area, value in ((np.s_[440:480, 550:590], 0),
                            (np.s_[451:466, 637:667], 110),
                            (np.s_[451:466, 637:649], 0),
                            (np.s_[440:480, 617:690], 255)):
            im = self.im.copy()
            im[area] = value
            self.assertIs(self.read(im), False)

    def test_no_ocr_on_unrelated_or_invalid_frames(self):
        im = self.im.copy()
        im[350:365] = 220
        for frame in (None, self.im[40:760], self.im[:, :, 0],
                      np.zeros_like(self.im), np.full_like(self.im, 200), im):
            self.assertIsNone(rejection_state(frame, self.reader))
        self.reader.read.assert_not_called()

    def test_reference_dialog_geometry_and_similar_room_error(self):
        folder = Path(__file__).resolve().parents[1] / "references/zzz-auction-tycoon/图片"
        for name, text, expected in (("new_bug_1207-2.png", MESSAGE, True),
                                     ("new_bug_1207.png", "房间出现问题", None)):
            path = folder / name
            if not path.is_file() or path.stat().st_size < 256:
                self.skipTest("可选的弹窗截图未下载")
            raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            scaled = cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_AREA)
            im = cv2.copyMakeBorder(scaled, 40, 40, 0, 0, cv2.BORDER_CONSTANT)
            self.assertIs(self.read(im, text), expected)
            x, y = ACK_POINT
            self.assertTrue(550 < x < 730 and 440 < y < 478)
