"""Offline checks for the direct minimum-bid control. Never click a window."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image

from .minimum_button import minimum_available
from .vision import ROOT, ScreenReader


class MinimumButtonTests(TestCase):
    def setUp(self):
        self.im = np.zeros((800, 1280, 3), dtype=np.uint8)
        self.im[696:716, 841:921:3] = 235
        self.ocr = Mock()
        self.ocr.read.return_value = ("最低出价", .96)

    def test_requires_bright_text_on_both_halves(self):
        for invalid in (self.im // 2, self.im[40:-40], np.full_like(self.im, 255), None):
            self.assertFalse(minimum_available(invalid, self.ocr))
        self.im[:, 880:] = 0
        self.assertFalse(minimum_available(self.im, self.ocr))
        self.ocr.read.assert_not_called()

    def test_requires_exact_confident_label(self):
        for label, confidence in (("已有线索", .99), ("确认出价", .99), ("最低出价", .89),
                                  ("最低出价?", .99), ("", 0)):
            self.ocr.read.return_value = (label, confidence)
            self.assertFalse(minimum_available(self.im, self.ocr))
        self.ocr.read.return_value = ("最低出价", .94)
        self.assertTrue(minimum_available(self.im, self.ocr))
        self.assertTrue(np.shares_memory(self.ocr.read.call_args.args[0], self.im[696:716, 841:921]))

    def test_reference_frames_including_outbid_with_confirm_disabled(self):
        root = ROOT.parent / "ZenlessZoneZero-Auction-Advisor/docs/screenshots"
        examples = (("04-final-auction.png", True), ("auto/final-outbid.png", True),
                    ("01-clue-purchase.png", False), ("auto/early-final.png", False))
        if not (ROOT / "reader.onnx").is_file() or not all((root / name).is_file() for name, _ in examples):
            self.skipTest("缺少可选的公开终拍截图或视觉库")
        screen = ScreenReader()
        self.addCleanup(screen.close)
        for name, expected in examples:
            with self.subTest(image=name), Image.open(root / name) as window:
                image = window.crop((1, 31, 1921, 1111)).convert("RGB")
                im = screen.module.normalize(np.asarray(image)[:, :, ::-1])
                self.assertEqual(minimum_available(im, screen.reader.reader), expected)
