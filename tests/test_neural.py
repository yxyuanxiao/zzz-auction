import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from auction import neural


def fixture(count=60):
    rows = []
    for n in range(count):
        ts = datetime(2026, 1, 1) + timedelta(hours=n)
        state = {"agent": "叶瞬光", "room": 50000, "round": 1, "known": {"8205": 4}}
        result = {"mean": 1_000_000, "median": 960_000, "low": 500_000, "high": 1_500_000}
        frame = {"match_id": f"game-{n}", "state": state, "result": result, "actual": None}
        for i in (0, 1, 2):
            # Two refreshes in the first round, then one at final bidding.
            rows.append(dict(frame, ts=(ts + timedelta(minutes=i)).isoformat(),
                             state=dict(state, round=1 if i < 2 else 5)))
        rows.append(dict(frame, ts=(ts + timedelta(minutes=3)).isoformat(),
                         result={"mean": 1_120_000}, actual=1_120_000))
        rows.append(dict(frame, ts=(ts + timedelta(minutes=4)).isoformat(),
                         result={"mean": 1_120_000}))
    return rows


class NeuralTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "test.json"
        self.rows = fixture()
        self.state, self.result = self.rows[0]["state"], self.rows[0]["result"]

    def test_split_and_profile(self):
        report = neural.train(reversed(self.rows), self.path)
        self.assertEqual((report["train_matches"], report["val_matches"], report["test_matches"]),
                         (36, 12, 12))
        self.assertEqual(report["snapshots"], 120)
        self.assertTrue(report["enabled"])
        self.assertLess(report["test_used_mae"], report["test_math_mae"])
        self.assertGreater(neural.estimate(self.state, self.result, self.path), 1_000_000)
        exact = dict(self.result, low=1_000_000, high=1_000_000)
        self.assertEqual(neural.estimate(self.state, exact, self.path), 1_000_000)
        for state in [dict(self.state, agent="妮可"), dict(self.state, room=0)]:
            self.assertIsNone(neural.estimate(state, self.result, self.path))

    def test_direct_raw_training_also_excludes_unfinished_reveal(self):
        rows = fixture(neural.MIN_MATCHES + 1)
        end = rows[3]
        end.update(event="settlement", source="screen",
                   settlement_board=dict(grid=[[int(y < 4)]*12 for y in range(10)]),
                   state=dict(end["state"], items=[dict(x=x, y=8, w=1, h=1) for x in (1, 2)]))
        self.assertEqual(len(neural._matches(rows)[1]), neural.MIN_MATCHES)

    def test_test_labels_cannot_affect_learning_or_gate(self):
        a = neural.train(self.rows, self.path)
        params = json.loads(self.path.read_text(encoding="utf-8"))["net"]
        for row in self.rows:
            if row["actual"] and int(row["match_id"].split("-")[1]) >= 48:
                row["actual"] = 900_000
        b = neural.train(self.rows, self.path)
        self.assertEqual(params, json.loads(self.path.read_text(encoding="utf-8"))["net"])
        self.assertEqual((a["enabled"], a["blend"]), (b["enabled"], b["blend"]))
        self.assertGreater(b["test_used_mae"], b["test_math_mae"])

    def test_validation_blocks_unhelpful_model(self):
        for row in self.rows:
            if row["actual"] and 36 <= int(row["match_id"].split("-")[1]) < 48:
                row["actual"] = 1_000_000
        trained = neural.train(self.rows, self.path)
        self.assertFalse(trained["enabled"])
        self.assertEqual(trained["test_used_mae"], trained["test_math_mae"])
        self.assertIsNone(neural.estimate(self.state, self.result, self.path))

    def test_invalid_data_and_file(self):
        with self.assertRaises(ValueError):
            neural.train([r for r in self.rows if r["actual"]], self.path)
        with self.assertRaises(ValueError):
            neural.train(fixture(10), self.path)
        for row in self.rows[:5]:
            row["state"] = dict(row["state"], agent="卡芙卡")
        with self.assertRaises(ValueError):
            neural.train(self.rows, self.path)
        self.assertIsNone(neural.estimate(self.state, self.result, self.path))
        self.path.write_text("{", encoding="utf-8")
        self.assertIsNone(neural.estimate(self.state, self.result, self.path))


if __name__ == "__main__":
    unittest.main()
