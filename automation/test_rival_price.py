"""Public clue price evidence for switching away from the previous card only."""
from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image

from auction.metadata import CLUES
from .public_bids import verify_quotes
from .vision import ROOT, ScreenReader


def digits(value):
    roi = np.full((24, 67, 3), 35, np.uint8)
    cv2.putText(roi, f"{value:,}", (4, 17), cv2.FONT_HERSHEY_SIMPLEX,
                .39, (235, 235, 235), 1, cv2.LINE_AA)
    return roi


class RivalTests(TestCase):
    def setUp(self):
        self.im = np.zeros((800, 1280, 3), np.uint8)
        self.im[276:289, 908:920] = (20, 165, 230)  # 2P badge
        self.im[271:295, 931:998] = digits(4400)
        self.reader = Mock()
        self.offers = [dict(slot=i, id=clue, cost=None, who=0, bid_enabled=False)
                       for i, clue in enumerate((8204, 8001, 14001), 1)]
        self.market = [dict(o) for o in self.offers]
        self.market[0].update(who=2, bid=4400, locked=True)
        self.reader.evidence.offers.return_value = self.market
        self.preview = (CLUES[8204]["preview"], .99)

    def verify(self, *reads):
        self.reader.reader.read.side_effect = reads
        verify_quotes(self.im, self.reader, self.offers)
        self.assertIs(self.offers[0]["quote_verified"], False)
        self.assertNotIn("bidders", self.offers[0])
        self.assertEqual(self.offers[0]["who"], 0)
        return self.offers[0]["rival_verified"]

    def test_no_button_or_next_price_required_and_no_payment_permission(self):
        for text in ("4,400", "4400", "4.400", "４，４００"):
            with self.subTest(text=text):
                self.assertIs(self.verify((text, .97), self.preview), True)
        self.market[0].update(bid=6600, locked=False, cost=8800)
        self.offers[0].update(cost=8800, bid_enabled=True)
        # The old card's button is changing. Its rival price still stands.
        self.assertTrue(self.verify(("6,600", .99), self.preview, ("", 0)))
        self.assertTrue(self.verify(("6.600", .99), self.preview))

    def test_suspicious_read_needs_independent_contrast_view(self):
        self.assertTrue(self.verify(("4,400", .83), ("4,400", .96), self.preview))
        a, b, _ = [c.args[0] for c in self.reader.reader.read.call_args_list]
        self.assertNotEqual(a.shape, b.shape)
        self.assertFalse(self.verify(("", .5), ("4400", .89)))
        self.assertFalse(self.verify(("44", .5), ("440", .99)))
        self.im[271:295, 931:998] = 0
        self.assertFalse(self.verify(("4.400", .81)))

    def test_conflicts_wrong_card_and_mixed_badges_fail_closed(self):
        for text in ("4.40", "4,40,0", "440", "4,500", "4,4000", "4,400币"):
            self.assertFalse(self.verify((text, .99)))
        self.assertFalse(self.verify(("4400", .99), (CLUES[8001]["preview"], .99)))
        self.assertFalse(self.verify(("4400", .99), (self.preview[0], .80)))
        self.market[0]["id"] = 8001
        self.assertFalse(self.verify())
        self.market[0]["id"] = 8204
        self.assertTrue(self.verify(("4400", .99), self.preview))
        self.market[2]["who"] = 1
        self.assertFalse(self.verify(("4400", .99), self.preview))
        self.market[2]["who"] = 0
        self.im[276:289, 908:914] = (0, 0, 220)
        self.assertFalse(self.verify(("4400", .99)))
        self.im[276:289, 908:920] = 0
        self.assertFalse(self.verify(("4400", .99)))

    def test_real_leading_card_and_synthetic_prices_with_pinned_ocr(self):
        path = ROOT.parent / "ZenlessZoneZero-Auction-Advisor/docs/screenshots/auto/clue-lead.png"
        if not path.is_file() or not (ROOT / "reader.onnx").is_file():
            self.skipTest("未安装可选的公开截图和视觉库")
        screen = ScreenReader()
        self.addCleanup(screen.close)
        with Image.open(path) as window:
            image = window.crop((1, 31, 1921, 1111)).convert("RGB")
            im = screen.module.normalize(np.asarray(image)[:, :, ::-1])
        reader = screen.reader
        for current in (2200, 4400, 6600):
            # The screenshot has a real 4P lead at 2,200. The higher
            # prices replace only the digits for OCR stress tests.
            if current != 2200:
                im[416:440, 931:998] = digits(current)
            offers = reader.evidence.offers(im, "线索拍卖", own_only=True)
            verify_quotes(im, reader, offers)
            self.assertEqual(offers[1]["bid"], current)
            self.assertTrue(offers[1]["rival_verified"])
            self.assertFalse(offers[1]["quote_verified"])
            self.assertFalse(offers[0]["rival_verified"])
            self.assertFalse(offers[2]["rival_verified"])
