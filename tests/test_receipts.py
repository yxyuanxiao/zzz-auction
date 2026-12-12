"""Legacy receipt and personal quote recovery, with no live data writes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from auction.collection import Collector, classify, rebuild, training_events
from auction.receipts import receipt_bids, receipt_issue, verified_bid


class ReceiptTests(TestCase):
    def setUp(self):
        self.state = dict(room=50000, round=5, agent="叶瞬光", items=[
            dict(x=x, y=8, w=1, h=1) for x in (1, 2)])
        self.board = dict(status="partial", grid=[[int(y < 4)]*12 for y in range(10)])
        self.row = dict(source="screen", event="settlement", state=self.state,
                        actual=196400, settlement_board=self.board)

    def test_only_personal_confirmed_amounts_on_valid_room_ticks(self):
        row = dict(event="snapshot", state=self.state, stage="最终拍卖", confirmed_bid=1250000,
                   final=dict(highest=1750000, preview=2000000, step=250000, left=2))
        self.assertEqual(verified_bid(row), 1250000)
        for changes in (dict(event="action"), dict(stage="线索拍卖"), dict(confirmed_bid=0),
                        dict(confirmed_bid=2000000), dict(confirmed_bid=1125000),
                        dict(final=dict(left=5)), dict(confirmed_bid=None, submitted_bid=1500000)):
            self.assertIsNone(verified_bid(dict(row, **changes)))
        rich = dict(self.row, state=dict(self.state, room=100000), confirmed_bid=1100000)
        self.assertEqual(verified_bid(rich), 1100000)
        self.assertIsNone(verified_bid(dict(rich, confirmed_bid=1000000)))
        self.assertEqual(receipt_bids(dict(rich, confirmed_bids=[600000, 1000000, None])), {600000, 1100000})
        self.assertEqual(receipt_bids(dict(row, confirmed_bids=[500000])), {1250000})

    def test_missing_items_require_explicit_empty_rows_and_no_personal_payout(self):
        self.assertIn("箱值未核实", receipt_issue(self.row))
        for changes in (dict(won=False), dict(net=0), dict(expense=50000),
                        dict(settlement_board=None), dict(state=dict(self.state, items=[])),
                        dict(settlement_board=dict(grid=[[]])), dict(source="panel")):
            self.assertFalse(receipt_issue(dict(self.row, **changes)))
        # A normal board may have empty bottom rows, and uncertain cells
        # alone do not prove a premature read.
        for cell in (-1, 1):
            self.board["grid"][7][:2] = [cell, cell]
            self.assertFalse(receipt_issue(self.row))

    def test_dataset_rejects_bad_value_and_keeps_raw_receipts(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "matches.jsonl"
            writer = Collector(True, path)
            result = dict(low=500000, median=1500000, mean=1600000, high=2500000)
            snap = writer("a", self.state, result, stage="最终拍卖", confirmed_bid=1250000)
            end = writer("a", self.state, result, actual=196400, settlement_board=self.board)
            data = path.read_bytes()
            summary = rebuild(path)
            self.assertEqual((summary["rejected"], summary["samples"], summary["boards"]), (1, 0, 0))
            self.assertEqual(list(training_events(path, 50000, "叶瞬光")), [])
            self.assertEqual(path.read_bytes(), data)
            report, samples, _ = classify("a", [snap, end])
            self.assertEqual(report["confirmed_bid"], 1250000)
            self.assertIn("箱值未核实", report["reason"])
            self.assertFalse(samples)
            report, samples, _ = classify("a", [snap, dict(end, won=False)])
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(samples), 1)
