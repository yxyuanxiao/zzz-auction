"""Final-auction red countdown recognition, without a game window."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from .vision import ROOT, ScreenReader, _red_final_seconds


class FinalClockTests(TestCase):
    def setUp(self):
        self.im = np.zeros((800, 1280, 3), dtype=np.uint8)
        self.im[73:93, 630:645] = (32, 50, 220)
        self.ocr = Mock()

    def test_requires_agreement_on_two_distinct_readings(self):
        for first, second, expected in (
            (("4", .99), ("4", .91), 4),
            (("2", .97), ("2", .92), 2),
            (("1", .99), ("4", .99), None),
            (("4", .89), ("4", .99), None),
            (("4", .99), ("4", .89), None),
            (("14", .99), ("14", .99), None),
            (("?", .99), ("?", .99), None),
        ):
            with self.subTest(first=first, second=second):
                self.ocr.read.side_effect = [first, second]
                self.assertEqual(_red_final_seconds(self.im, self.ocr), expected)
                if expected is not None:
                    a, b = [call.args[0] for call in self.ocr.read.call_args_list[-2:]]
                    self.assertFalse(np.array_equal(a, b))

    def test_no_fallback_for_nonred_or_incomplete_digit(self):
        for change, color in (
            (np.s_[73:93, 630:645], (255, 255, 255)),  # white
            (np.s_[64:65, 638:641], (0, 0, 222)),      # clipped at top
            (np.s_[74:92, 647:655], (0, 0, 222)),      # second digit
        ):
            im = self.im.copy()
            im[change] = color
            self.assertIsNone(_red_final_seconds(im, self.ocr))
        self.ocr.read.assert_not_called()

    def test_only_missing_final_seconds_are_retried(self):
        module, vision = Mock(), Mock()
        module.normalize.return_value = self.im
        with patch("automation.vision.load_reader", return_value=(module, vision)):
            screen = ScreenReader()
        vision.reader.read.return_value = ("", 0.)
        with patch("automation.vision._red_final_seconds", return_value=4) as retry:
            for sec in (0, 2, 29):
                vision.inspect.return_value = dict(stage="最终拍卖", roles=["叶瞬光"],
                    wallet=4000000, final=dict(seconds=sec, highest=0))
                self.assertEqual(screen.read_bgr(self.im)["final"]["seconds"], sec)
            vision.inspect.return_value = dict(stage="公共线索", wallet=4000000, spent=0)
            screen.read_bgr(self.im)
            retry.assert_not_called()
            vision.inspect.return_value = dict(stage="最终拍卖", roles=["叶瞬光"],
                wallet=4000000, final=dict(highest=0))
            self.assertEqual(screen.read_bgr(self.im)["final"]["seconds"], 4)
            retry.assert_called_once()

    def test_optional_reference_outbid_frame(self):
        path = ROOT.parent / "ZenlessZoneZero-Auction-Advisor/docs/screenshots/auto/final-outbid.png"
        if not path.is_file():
            self.skipTest("未下载可选的终拍参考截图")
        screen = ScreenReader()
        self.addCleanup(screen.close)
        with Image.open(path) as picture:
            frame = screen.read(picture.crop((1, 31, 1921, 1111)))
        self.assertEqual(frame["stage"], "最终拍卖")
        self.assertEqual(frame["final"]["seconds"], 4)
        self.assertTrue(frame["final"]["raise_enabled"])
        self.assertFalse(frame["confirm_bid"])
