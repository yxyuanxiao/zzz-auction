"""Exercise the board and both palettes without opening a window or a live game."""
from copy import deepcopy
import os
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from panel_board import Board


class BoardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.item = dict(x=1, y=1, w=2, h=1, name="唱片", cat="音像文件", q="A", price=36_250)
        self.layout = dict(cells=4, rects=[dict(self.item, fixed=True),
                                           dict(x=3, y=1, w=2, h=1, fixed=False)])
        self.partial = [dict(x=1, y=1, q="C"), dict(x=3, y=1, q="S", cat="日用服饰")]

    def test_observed_before_partial_and_example(self):
        original = deepcopy((self.item, self.layout, self.partial))
        board = Board([self.item], self.partial, layout=self.layout)
        self.assertEqual((len(board.items), len(board.known), len(board.partial)), (1, 2, 1))
        self.assertEqual(board.cell_tip(1, 1), board.cell_tip(2, 1))
        for text in ("唱片", "音像文件", "36,250", "A 级", "2×1"):
            self.assertIn(text, board.cell_tip(1, 1))
        self.assertNotIn("局部", board.cell_tip(1, 1))
        for text in ("局部", "日用服饰", "不单独计件", "示例"):
            self.assertIn(text, board.cell_tip(3, 1))
        self.assertNotIn("局部", board.cell_tip(4, 1))
        self.assertIn("示例留空", board.cell_tip(12, 10))
        self.assertEqual((self.item, self.layout, self.partial), original)

    def test_only_receipt_grid_confirms_empty_cells(self):
        board = Board([self.item])
        self.assertFalse(board.empty)
        self.assertIn("尚未确认", board.cell_tip(1, 10))
        grid = [[-1] * 12 for _ in range(10)]
        grid[0][:2] = [1, 1]
        grid[9][11] = 0
        after = Board([self.item], grid=grid, layout=self.layout)
        self.assertIsNone(after.example)
        self.assertIn("结算空格", after.cell_tip(12, 10))
        self.assertIn("尚未确认", after.cell_tip(11, 10))
        self.assertEqual(after.empty, {(12, 10)})

    def test_unpositioned_invalid_and_overlapping_observations(self):
        invalid = [None, dict(w=1, h=1), dict(self.item, x=True), dict(self.item, x=12),
                   dict(self.item, y=11), dict(self.item, w=0), dict(self.item, x=2)]
        board = Board([self.item, *invalid], [None, dict(x=0, y=9)])
        self.assertEqual(len(board.items), 1)
        self.assertEqual(len(board.known), 2)
        self.assertFalse(board.partial)

    def test_malformed_or_stale_example_does_not_override_known(self):
        first, other = self.layout["rects"]
        for raw in (None, [], {}, dict(self.layout, cells=5),
                    dict(cells=4, rects=[first, dict(other, x=2)]),
                    dict(cells=4, rects=[first, dict(other, y=11)]),
                    dict(cells=4, rects=[dict(first, y=2), other])):
            with self.subTest(raw=raw):
                board = Board([self.item], layout=raw)
                self.assertIsNone(board.example)
                self.assertFalse(board.empty)
                self.assertIn("唱片", board.cell_tip(2, 1))

    def test_lookup_requires_matching_identified_item(self):
        from auction.boards import CATALOG
        ref = next(iter(CATALOG.values()))
        item = dict(x=1, y=1, w=ref["w"], h=ref["h"], id=ref["id"])
        self.assertIn(ref["name"], Board([item]).cell_tip(1, 1))
        self.assertNotIn(ref["name"], Board([dict(item, price=1)]).cell_tip(1, 1))

    def test_responsive_offscreen_render(self):
        for dark, background in ((False, "#ffffff"), (True, "#202937")):
            board = Board([self.item], self.partial, layout=self.layout, dark=dark)
            self.assertTrue(board.hasHeightForWidth())
            for width in (340, 384, 520):
                with self.subTest(width=width, dark=dark):
                    board.resize(width, board.heightForWidth(width))
                    image = board.grab().toImage()
                    self.assertEqual(image.deviceIndependentSize().toSize(), board.size())
                    self.assertEqual(image.pixelColor(0, 0).name(), background)
                    self.assertNotEqual(image.pixelColor(7, 7).name(), background)
                    self.assertAlmostEqual(board._geometry()[1], width / 12)
