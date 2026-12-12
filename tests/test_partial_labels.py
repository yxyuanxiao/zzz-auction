"""Synthetic receipts; never read the player's matches or generate training data."""
from copy import deepcopy
from itertools import product
from unittest import TestCase

from auction.boards import CATALOG, SUPPORT, consensus
from auction.partial_labels import hidden_bounds


def receipt(items, actual):
    marks = [dict(item, x=i % 12 + 1, y=i // 12 + 1, w=1, h=1)
             for i, item in enumerate(items)]
    grid = [[i + 1 if i < len(items) else 0 for i in range(r * 12, r * 12 + 12)]
            for r in range(10)]
    raw = dict(rows=10, cols=12, items=marks, occupied_cells=len(items),
               status="complete", grid=grid)
    result = consensus(raw, raw, {}, actual)
    assert result["status"] == "complete"
    return result


class PartialLabelsTests(TestCase):
    def setUp(self):
        self.board = receipt([{"q": "C"}] * 2, 1000)
        self.left = dict(x=1, y=1, w=1, h=1)
        self.state = {"items": [self.left]}

    def test_position_not_identity_partitions_the_board(self):
        a, b = [m for m in CATALOG.values() if m["w"] == m["h"] == 1][:2]
        actual = a["price"] + b["price"]
        board = receipt([a, b], actual)
        state = dict(self.state, partial=[dict(x=2, y=1, q=b["q"])],
                     layout={"rects": board["items"]})
        before = deepcopy((state, board))
        self.assertEqual(hidden_bounds(state, board, actual), (b["price"],) * 2)
        self.assertEqual(hidden_bounds({}, board, actual), (actual, actual))
        self.assertEqual(hidden_bounds({"items": board["items"]}, board, actual), (0, 0))
        self.assertEqual((state, board), before)

    def test_ambiguous_then_narrowed_by_visible_category(self):
        self.assertEqual(hidden_bounds(self.state, self.board, 1000), (300, 700))
        self.left["cat"] = "工业物资"
        self.assertEqual(hidden_bounds(self.state, self.board, 1000), (500, 500))
        self.left["cat"] = "不存在的品类"
        self.assertIsNone(hidden_bounds(self.state, self.board, 1000))

    def test_discrete_price_holes_and_multiple_unknown_prices(self):
        # 650 lies within the continuous price interval but no pair totals 650.
        self.assertIsNone(hidden_bounds(self.state, self.board, 650))
        board = receipt([{"q": "C"}] * 4, 2000)
        state = {"items": [board["items"][3], board["items"][1]]}
        values = set(SUPPORT[1, 1, "C"])
        totals = {}
        for a, b, c, d in product(values, repeat=4):
            totals.setdefault(a+b+c+d, []).append(a+c)
        for actual, hidden in totals.items():
            self.assertEqual(hidden_bounds(state, board, actual), (min(hidden), max(hidden)))

    def test_unverified_receipt_or_conflict_is_rejected(self):
        for bad in (None, dict(self.board, verified_frames=1), dict(self.board, status="partial"),
                    dict(self.board, grid=[]), dict(self.board, identity_issue="识别矛盾")):
            self.assertIsNone(hidden_bounds(self.state, bad, 1000))
        for item in (dict(self.left, q="Z"), dict(self.left, x=3), dict(self.left, w=True), {}):
            self.assertIsNone(hidden_bounds({"items":[item]}, self.board, 1000))
        self.assertIsNone(hidden_bounds({"items":[self.left]*2}, self.board, 1000))
        for bad in (None, 0, -50, 351, 1000.0, "1000", True, 10**20):
            self.assertIsNone(hidden_bounds(self.state, self.board, bad))
        self.board["items"][0]["price"] = 999999
        self.assertIsNone(hidden_bounds(self.state, self.board, 1000))

    def test_many_unknown_items(self):
        board = receipt([{"q":"C"}] * 120, 60000)
        state = {"items": board["items"][:60]}
        self.assertEqual(hidden_bounds(state, board, 60000), (18000, 42000))
