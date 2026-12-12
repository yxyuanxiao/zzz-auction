import unittest
from types import SimpleNamespace

import numpy as np

from auction.catalog import A, CATS, GRADES, MASK, V
from auction.domains import tighten


def evidence(groups, count=None, cells=None, pools=(), hidden=None):
    return SimpleNamespace(groups=groups, pools=list(pools), known={} if count is None else {8201: count},
                           allowed=A > 0, hidden=(A > 0 if hidden is None else hidden), deductions=[],
                           lo=cells or 1, hi=cells or 120)


class DomainTests(unittest.TestCase):
    def test_rounded_average_and_count(self):
        e = evidence({"S": {"avg": 48333.33}}, count=5)
        self.assertEqual(tighten(e)["S"], [3])
        self.assertEqual(e.groups["S"]["total"], 145000)
        self.assertTrue(e.deductions)
        with self.assertRaises(ValueError):
            tighten(evidence({"S": {"avg": 48333.34}}, count=5))

    def test_price_lattices_and_small_holes(self):
        # A-level prices are multiples of 500. The two remaining options
        # here differ by 2500, making even some multiples of 500 invalid.
        hidden = MASK["A"] & np.isin(V, [18000, 20500])
        with self.assertRaises(ValueError):
            tighten(evidence({"A": {"count": 5, "total": 90500}}, hidden=hidden))
        # The S-level gcd allows an increase of 1000 over the minimum,
        # but there is no item combination that can actually do this.
        with self.assertRaises(ValueError):
            tighten(evidence({"S": {"count": 5, "total": 226000}}))

    def test_area_price_joint_support(self):
        e = evidence({"S": {"total": 45000}})
        self.assertEqual(tighten(e)["S"], [1])
        self.assertEqual(e.groups["S"]["area"], 1)
        for group in ({"A": {"count": 1, "area": 1, "total": 18000}},
                      {"B": {"count": 1, "area": 3}}, {"C": {"total": 0, "count": 2}}):
            with self.subTest(groups=group), self.assertRaises(ValueError):
                tighten(evidence(group))

    def test_joint_bitset_for_larger_group(self):
        # The cheapest S item is exactly one cell. Increasing the price by
        # 5000 replaces one item with a two- or six-cell alternative.
        e = evidence({"S": {"count": 5, "total": 225000}})
        tighten(e)
        self.assertEqual(e.groups["S"]["area"], 5)
        with self.assertRaises(ValueError):
            tighten(evidence({"S": {"count": 5, "total": 230000, "area": 7}}))
        self.assertEqual(tighten(evidence({"S": {"count": 5, "total": 230000, "area": 10}}))["S"], [5])

    def test_global_average_constrains_area(self):
        e = evidence({"S": {"count": 1, "total": 50000}}, count=1)
        # Only six cells can reproduce this displayed per-cell average.
        e.known[8002] = 8333.33
        tighten(e)
        self.assertEqual(e.groups["S"]["area"], 6)

    def test_visible_slots_are_not_hidden_inventory(self):
        fixed = MASK["收藏纪念"] & (V == 36000)
        hidden = (A > 0) & ~MASK["收藏纪念"]
        e = evidence({"收藏纪念": {"count": 1}}, pools=[fixed], hidden=hidden)
        tighten(e)
        self.assertEqual(e.groups["收藏纪念"], {"count": 1, "area": 2, "total": 36000})
        with self.assertRaises(ValueError):
            tighten(evidence({"收藏纪念": {"count": 2}}, pools=[fixed], hidden=hidden))
        with self.assertRaises(ValueError):
            tighten(evidence({"A": {"count": 1}}, pools=[MASK["A"], MASK["A"]]))

    def test_complement_across_partitions(self):
        e = evidence({"C": {"count": 3}, "B": {"count": 1}, "A": {"area": 5},
                      "S": {"count": 0}, "Z": {"count": 1, "area": 1}}, count=7)
        self.assertEqual(tighten(e)["A"], [2])
        # All three existing clues describe the same two items.
        e = evidence({"S": {"count": 2}, "收藏纪念": {"avg": 90000}, 2: {"avg": 90000}},
                     count=2, cells=4, pools=[MASK["收藏纪念"] & (V == 90000)] * 2)
        self.assertEqual(tighten(e), {"S": [2], "收藏纪念": [2], 2: [2]})
        self.assertEqual(e.groups[2]["area"], 4)
        self.assertEqual(e.groups["收藏纪念"]["total"], 180000)

    def test_exact_footprint_eliminates_infeasible_count(self):
        e = evidence({4: {"avg": 600}}, count=3, cells=6)
        self.assertEqual(tighten(e)[4], [1])
        with self.assertRaises(ValueError):
            tighten(evidence({4: {"avg": 600}}, count=3, cells=5))

    def test_generated_feasible_boards_survive(self):
        rng = np.random.default_rng(404)
        # Repeated catalogue items are legal. Use intersecting grade,
        # category and footprint clues and only partially identify the board.
        for _ in range(40):
            board = rng.integers(len(V) - 1, size=int(rng.integers(4, 17)))
            scopes = [GRADES[int(rng.integers(5))], CATS[int(rng.integers(6))], 2]
            groups, truth = {}, {}
            for key in scopes:
                part = board[MASK[key][board]]
                n = len(part)
                total = int(V[part].sum())
                truth[key] = dict(count=n, total=total, area=int(A[part].sum()))
                groups[key] = {"avg": round(total / n, 2) if n else 0}
            e = evidence(groups, len(board), int(A[board].sum()),
                         pools=[A == A[i] for i in board[::2]])
            counts = tighten(e)
            for key in scopes:
                self.assertIn(truth[key]["count"], counts[key])
                for name, value in truth[key].items():
                    if name in e.groups[key]:
                        self.assertEqual(value, e.groups[key][name])


if __name__ == "__main__":
    unittest.main()
