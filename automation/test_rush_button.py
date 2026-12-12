"""Offline checks for the early-auction label, without a game window."""
from unittest import TestCase
from unittest.mock import Mock
from zipfile import ZipFile, is_zipfile

import cv2
import numpy as np

from .rush_button import rush_available
from .vision import ROOT, ScreenReader


class RushButtonTests(TestCase):
    def setUp(self):
        self.reader = Mock()
        self.reader.read.return_value = ("提前竞拍", .99)
        self.im = np.zeros((800, 1280, 3), dtype=np.uint8)
        # Four groups of strokes. Real character recognition is covered below.
        for left in (608, 629, 650, 671):
            self.im[708:725, left:left + 16] = 255

    def test_bright_and_grey_ocr_does_not_modify_frame(self):
        for level, expected in ((255, True), (102, False)):
            with self.subTest(level=level):
                self.im[self.im > 0] = level
                before = self.im.copy()
                self.assertIs(rush_available(self.im, self.reader), expected)
                self.assertEqual(self.reader.read.call_args.args[0].max(), 255)
                np.testing.assert_array_equal(self.im, before)

    def test_uncertain_text_does_not_count_as_a_button(self):
        for result in (("提前竞拍", .75), ("提前竞价", .99), ("线索", .99), ("", 0)):
            with self.subTest(result=result):
                self.reader.read.return_value = result
                self.assertIsNone(rush_available(self.im, self.reader))

    def test_abstains_on_transition_obstruction_or_bad_frame(self):
        for frame in (None, self.im[40:760], self.im[:, :, 0], np.zeros_like(self.im)):
            self.assertIsNone(rush_available(frame, self.reader))
        for area, value in ((np.s_[699:732, 598:706], 255),
                            (np.s_[699:732, 598:625], 0),
                            (np.s_[708:725, 608:692], (0, 255, 255))):
            change = self.im.copy()
            change[area] = value
            self.assertIsNone(rush_available(change, self.reader))
        self.im[self.im > 0] = 170
        self.assertIsNone(rush_available(self.im, self.reader))
        self.reader.read.assert_not_called()

    def test_optional_reference_screenshots(self):
        root = ROOT.parent / "ZenlessZoneZero-Auction-Advisor/docs/screenshots"
        if not root.is_dir():
            self.skipTest("未下载可选的提前竞拍参考截图")
        screen = ScreenReader()
        self.addCleanup(screen.close)
        for name, expected in (("01-clue-purchase", True), ("02-public-clue", True),
                               ("03-clue-auction", True), ("01-a-first-round-purchase", False),
                               ("board-validation/01-dense", False), ("04-final-auction", None),
                               ("auto/early-final", None)):
            with self.subTest(name=name):
                raw = (root / (name + ".png")).read_bytes()
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                im = screen.module.normalize(bgr[31:1111, 1:1921])
                self.assertIs(rush_available(im, screen.reader.reader), expected)

    def test_optional_replays_same_positive_fee_different_states(self):
        folder = ROOT.parent / "ZenlessZoneZero-Auction/data/replays"
        examples = (("06a914974973feb01982a9f0", "7b7749cbba3e", False),
                    ("0e17926ecbd5d9590b272e9d", "113dfdc47c62", True))
        if not all(is_zipfile(folder / (name + ".zip")) for name, _, _ in examples):
            self.skipTest("未下载可选的提前竞拍回放")
        screen = ScreenReader()
        self.addCleanup(screen.close)
        for name, key, expected in examples:
            with self.subTest(name=name), ZipFile(folder / (name + ".zip")) as z:
                raw = z.read(next(n for n in z.namelist() if n.startswith("images/" + key)))
                im = screen.module.normalize(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
                reader = screen.reader.reader
                self.assertEqual(screen.module.after_coin(reader, im, 354, 698, 536, 735), 300000)
                self.assertIs(rush_available(im, reader), expected)
