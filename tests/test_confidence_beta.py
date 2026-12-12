"""Calibration tests use private temporary archives and no GUI or desktop."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from auction.bidding import SAMPLE_WARNING
from auction.collection import Collector
from auction.confidence_beta import load, predict


STATE = dict(room=50000, agent="叶瞬光", round=2, items=[])
RESULT = dict(mean=1_200_000, median=1_200_000, low=800_000, high=1_600_000,
              effective_samples=400, warnings=[])


class ConfidenceTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "matches.jsonl"

    def game(self, key, state=STATE, result=RESULT, actual=1_000_000):
        writer = Collector(path=self.path)
        writer(key, state, dict(RESULT, median=1_500_000))
        writer(key, state, result)
        if actual is not None:
            # Poison the estimate on settlement. Only its label is eligible.
            writer(key, state, dict(RESULT, median=99_900_000), actual=actual)

    def test_deduplicates_and_does_not_use_settlement_estimates(self):
        for i in range(8):
            self.game(str(i))
        self.game("unsettled", actual=None)
        self.game("other room", state=dict(STATE, room=100000))
        self.game("other turn", state=dict(STATE, round=1))
        history = load(self.path)
        self.assertFalse((self.path.parent / "dataset").exists())
        with patch.object(Path, "open", side_effect=AssertionError("unexpected I/O")):
            out = predict(STATE, RESULT, history)
            self.assertEqual((out["support"], out["status"]), (8, "limited"))
            self.assertEqual(out["error"], .20)
            self.assertTrue(.9 < out["rate"] < 1.)
            json.dumps(out, allow_nan=False)
            self.assertEqual(out, predict(dict(STATE, actual=100), dict(RESULT, ai=999), history))
            self.assertEqual(predict(STATE, RESULT, history, match_id="0")["support"], 7)
            self.assertIsNone(predict(dict(STATE, match_id="0"), RESULT, history)["rate"])
            self.assertEqual(predict(dict(STATE, agent="不认识"), RESULT, history)["support"], 0)
            self.assertEqual(predict(dict(STATE, room=100000), RESULT, history)["support"], 1)

    def test_corrupt_incomplete_and_contradictory_match_excluded(self):
        self.assertEqual(load(self.path), {})
        self.game("valid")
        self.game("conflict")
        self.game("gap")
        self.game("partial")
        rows = [json.loads(line) for line in self.path.read_bytes().splitlines()]
        rows.append(dict(rows[5], actual=1_300_000))
        rows[7]["seq"] = 0
        # Proven tail items are absent from the receipt, no personal payout.
        rows[11]["state"]["items"] = [dict(x=x, y=9, w=1, h=1) for x in (1, 2)]
        rows[11]["settlement_board"] = dict(grid=[[0]*12 for _ in range(10)])
        self.path.write_text("\n".join(map(json.dumps, rows))+"\n{bad", encoding="utf8")
        self.assertEqual(predict(STATE, RESULT, load(self.path))["support"], 1)

    def test_similar_observations_matter_and_warnings_are_not_overruled(self):
        broad = dict(RESULT, low=100_000, high=2_700_000, effective_samples=2,
                     warnings=[SAMPLE_WARNING])
        for i in range(16):
            self.game(f"a{i}")
            self.game(f"b{i}", result=broad, actual=500_000)
        history = load(self.path)
        near = predict(STATE, RESULT, history)
        far = predict(STATE, broad, history)
        self.assertEqual((near["status"], far["status"]), ("ok", "limited"))
        self.assertGreater(near["rate"], far["rate"])
        self.assertLess(near["error"], far["error"])
        self.assertGreater(far["error"], 1.)
        self.assertIn("有效样本", far["reason"])

    def test_abstain_without_history_or_when_price_conflicts_or_is_exact(self):
        with patch.object(Path, "open", side_effect=AssertionError("unexpected I/O")):
            self.assertIsNone(predict(STATE, RESULT)["rate"])
            for change in (dict(mode="算术锁价"), dict(warnings=["位置冲突"]),
                           dict(packing={"feasible": 0}), dict(median=float("nan")),
                           dict(low=1_200_000, high=1_200_000)):
                out = predict(STATE, dict(RESULT, **change), {})
                self.assertEqual(out["status"], "unavailable")
                self.assertIsNone(out["rate"])
                self.assertIsNone(out["error"])
