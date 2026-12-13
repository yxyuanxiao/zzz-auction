"""Offline settlement animation and receipt checks. No live input."""
import sys
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from .vision import ROOT, ScreenReader

SCREENSHOTS = ROOT.parent / "ZenlessZoneZero-Auction-Advisor" / "docs" / "screenshots"
WON = SCREENSHOTS / "07-result-won.png"
LOST = SCREENSHOTS / "08-result-lost.png"


class SettlementRevealTests(TestCase):
    def setUp(self):
        self.im = np.zeros((800, 1280, 3), np.uint8)
        self.module, self.vision = Mock(), Mock()
        self.module.normalize.return_value = self.im
        self.module.receipt_amount.side_effect = lambda _, roi: self.value if roi.shape[1] == 98 else 1700000
        self.value = 1900000
        evidence = Mock()
        evidence.receipt_signed.side_effect = lambda *_: self.value - 1700000
        modules = patch.dict(sys.modules, {"evidence": evidence})
        modules.start()
        self.addCleanup(modules.stop)
        self.vision.receipt_candidate = None
        self.vision.reader.read.return_value = ("下一步", .94)
        with patch("automation.vision.load_reader", return_value=(self.module, self.vision)):
            self.reader = ScreenReader()

    def read(self, cells=95, **overrides):
        self.vision.receipt_board = np.arange(120).reshape(10, 12) < cells
        self.vision.inspect.return_value = dict(
            dict(stage="结算", final_ready=False, total=None, warehouse_visible=True),
            **overrides)
        return self.reader.read_bgr(self.im)

    def payouts(self):
        for x, color in ((327, (0, 0, 240)), (417, (0, 250, 250)), (507, (250, 250, 0))):
            self.im[529:541, x-26:x+26] = color
            cv2.putText(self.im, "+1234", (x-25, 563), cv2.FONT_HERSHEY_SIMPLEX,
                        .48, (0, 220, 0), 1)

    def test_running_invoice_is_never_saved_even_during_a_pause(self):
        self.reader.collect_boards = True
        for cells in (0, 1, 2, 28, 28, 28, 46, 95, 95, 95):
            frame = self.read(cells)
            self.assertFalse(frame["final_ready"])
            self.assertIsNone(frame["total"])
            self.assertNotIn("_board_png", frame)
            self.assertEqual(bool(frame.get("reveal_pending")), 2 <= cells <= 46)
        self.module.receipt_amount.assert_not_called()

    def test_skip_needs_growth_same_screen_and_confirmed_control(self):
        for _ in range(4):
            self.assertNotIn("reveal_pending", self.read(28))
        self.assertNotIn("reveal_pending", self.read(30, stage="选场"))
        self.assertNotIn("reveal_pending", self.read(31))
        self.assertTrue(self.read(38, warehouse_visible=False)["reveal_pending"])
        self.vision.reader.read.return_value = ("下一步", .4)
        self.assertNotIn("reveal_pending", self.read(40))
        self.vision.reader.read.return_value = ("下一步", .94)
        self.assertNotIn("reveal_pending", self.read(44))
        self.assertTrue(self.read(46)["reveal_pending"])
        self.reader.reset_match()
        self.assertNotIn("reveal_pending", self.read(48))
        self.payouts()
        self.assertNotIn("reveal_pending", self.read(50))

    def test_missing_text_duplicate_badge_and_partial_payouts_stay_pending(self):
        for y, x in ((544, 327), (529, 417), (529, 507)):
            self.payouts()
            if y == 544:
                self.im[544:571, x-44:x+44] = 0
            else:
                self.im[529:541, x-26:x+26] = 0 if x == 417 else (0, 0, 240)
            for _ in range(4):
                frame = self.read()
                self.assertFalse(frame["final_ready"])
                self.assertNotIn("reveal_pending", frame)
        self.module.receipt_amount.assert_not_called()

    def test_complete_unreadable_payout_needs_two_matching_invoices(self):
        self.payouts()
        self.assertFalse(self.read()["final_ready"])
        self.assertFalse(self.read()["final_ready"])
        self.value += 100
        self.assertFalse(self.read()["final_ready"])
        self.assertFalse(self.read(warehouse_visible=False)["final_ready"])
        self.assertFalse(self.read()["final_ready"])
        frame = self.read()
        self.assertTrue(frame["final_ready"])
        self.assertEqual(frame["total"], self.value)
        self.assertEqual(frame["winner_cost"], 1700000)
        self.assertNotIn("own_won", frame)
        self.assertNotIn("net", frame)

    def test_lost_invoice_is_not_our_expense_or_winning_quote(self):
        frame = self.read(final_ready=True, total=self.value, own_won=False, net=-56000)
        self.assertEqual(frame["winner_cost"], 1700000)
        self.assertNotIn("own_expense", frame)
        self.assertNotIn("bid", frame)
        conflict = self.read(final_ready=True, total=self.value+50, own_won=False, net=-56000)
        self.assertNotIn("winner_cost", conflict)

    def test_first_good_personal_read_takes_priority_over_fallback(self):
        self.payouts()
        self.read()
        self.read()
        self.vision.receipt_candidate = (self.value, 200000, True, 1700000)
        self.assertFalse(self.read()["final_ready"])
        frame = self.read(final_ready=True, total=self.value, net=200000, own_won=True)
        self.assertTrue(frame["own_won"])
        self.assertEqual(frame["net"], 200000)
        self.assertNotIn("reveal_pending", frame)


@skipUnless(WON.is_file() and LOST.is_file() and (ROOT / "reader.onnx").is_file(),
            "未安装公开结算截图及视觉库")
class ArchivedSettlementTests(TestCase):
    def test_reveal_then_complete_receipts_keep_personal_results(self):
        reader = ScreenReader()
        self.addCleanup(reader.close)
        reader.auto_match = reader.collect_boards = True
        for path, total, won, net, cells in ((WON, 2821050, True, 1000250, 108),
                                              (LOST, 1667900, False, 165375, 90)):
            reader.reset_match()
            with Image.open(path) as desktop:
                image = desktop.crop((1, 31, 1921, 1111)).convert("RGB")
            # Simulate opening rows while the actual button and invoice are
            # already readable. A pause here used to trigger early archiving.
            full = reader.module.normalize(np.array(image)[:, :, ::-1])
            for rows in (0, 2, 2, 2, 4):
                partial = full.copy()
                partial[529:573, 274:556] = 18
                partial[233+round(rows*34.5):578, 591:1004] = 18
                frame = reader.read_bgr(partial[40:760])
                self.assertIn("next_button", frame)
                self.assertEqual(bool(frame.get("reveal_pending")), rows > 0)
                self.assertFalse(frame["final_ready"])
                self.assertNotIn("_board_png", frame)
            frames = [reader.read_bgr(full[40:760]) for _ in range(3)]
            self.assertFalse(any(f.get("reveal_pending") for f in frames))
            self.assertFalse(any(f.get("final_ready") for f in frames[:2]))
            result = frames[-1]
            self.assertTrue(result["final_ready"])
            self.assertIn("_board_png", result)
            self.assertEqual(result["settlement_board"]["occupied_cells"], cells)
            self.assertEqual((result["total"], result["own_won"], result["net"]),
                             (total, won, net))
