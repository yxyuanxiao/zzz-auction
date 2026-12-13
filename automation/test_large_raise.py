"""Offline checks for the final-auction large increment, without mouse input."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image

from .large_raise import LARGE_RAISE_POINT, large_raise_enabled
from .vision import ROOT, ScreenReader


class LargeRaiseTests(TestCase):
    def setUp(self):
        self.im = np.zeros((800, 1280, 3), np.uint8)
        self.im[555:574, 1073:1186:3] = 235
        self.ocr = Mock()
        self.ocr.read.return_value = ("+1,000,000", .97)

    def test_requires_lit_sign_and_all_digit_groups(self):
        for invalid in (None, self.im[40:-40], self.im[:, :, 0], self.im // 2,
                        np.full_like(self.im, 255), self.im.astype(np.float32)):
            self.assertFalse(large_raise_enabled(invalid, self.ocr, 250000))
        for x in (1070, 1110, 1150):
            obscured = self.im.copy()
            obscured[:, x:x+40] = 0
            self.assertFalse(large_raise_enabled(obscured, self.ocr, 250000))
        for step in (None, True, 250000., 20000, 0, "250000"):
            self.assertFalse(large_raise_enabled(self.im, self.ocr, step))
        self.ocr.read.assert_not_called()

    def test_exact_amount_and_confidence(self):
        for text, score in (("-1,000,000", .99), ("+250,000", .99), ("+1,000,000", .89),
                            ("+1,000,000?", .99), ("", 0)):
            self.ocr.read.return_value = (text, score)
            self.assertFalse(large_raise_enabled(self.im, self.ocr, 250000))
        for step in (250000, 500000):
            self.ocr.read.return_value = (f"+{step*4:,}", .99)
            self.assertTrue(large_raise_enabled(self.im, self.ocr, step))
            self.assertFalse(large_raise_enabled(self.im, self.ocr, 750000-step))
        x, y = LARGE_RAISE_POINT
        self.assertTrue(1071 < x < 1188 and 546 < y < 589)

    def test_reference_rooms_and_disabled_button(self):
        advisor = ROOT.parent / "ZenlessZoneZero-Auction-Advisor/docs/screenshots"
        tycoon = ROOT.parent / "zzz-auction-tycoon/图片"
        cases = ((advisor/"04-final-auction.png", 250000, True),
                 (advisor/"auto/final-outbid.png", 250000, False),
                 (tycoon/"13_28.png", 500000, True))
        if not (ROOT / "reader.onnx").is_file():
            self.skipTest("未安装视觉库")
        screen = ScreenReader()
        self.addCleanup(screen.close)
        for path, step, expected in cases:
            with self.subTest(image=path.name):
                if not path.is_file() or path.stat().st_size < 256:
                    self.skipTest("未安装可选终拍截图")
                with Image.open(path) as picture:
                    if picture.size == (1922, 1112):
                        picture = picture.crop((1, 31, 1921, 1111))
                    im = screen.module.normalize(np.asarray(picture.convert("RGB"))[:, :, ::-1])
                self.assertEqual(large_raise_enabled(im, screen.reader.reader, step), expected)
                self.assertFalse(large_raise_enabled(im, screen.reader.reader, 750000-step))
