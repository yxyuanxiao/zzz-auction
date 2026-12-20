"""Calibration tests use private temporary archives and no GUI or desktop."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from auction.bidding import SAMPLE_WARNING
from auction.collection import Collector
from auction.confidence_beta import check, load, predict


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

    def test_width_corrects_sparse_queries_and_low_ess_dampens_it(self):
        for i in range(12):
            self.game(str(i), actual=1_000_000 if i%2 else 500_000)
        history = load(self.path)
        narrow = dict(RESULT, low=1_100_000, high=1_300_000)
        wide = dict(RESULT, low=400_000, high=2_000_000)
        self.assertEqual(predict(STATE, RESULT, history)["rate"], .5)
        self.assertLess(predict(STATE, wide, history)["rate"], .5)
        limited = predict(STATE, dict(narrow, warnings=[SAMPLE_WARNING]), history)
        self.assertEqual(limited["status"], "limited")
        self.assertGreater(limited["rate"], .5)
        self.assertLess(limited["rate"], predict(STATE, narrow, history)["rate"])

    def test_forward_score_excludes_target_and_future_and_weights_whole_games(self):
        # The first 8 games warm up each round. The 9th wins both, the
        # 10th loses one. All inputs are identical so width contributes zero.
        point = (1., 3., 0., .1)
        first = {i: (point, .1) for i in range(9)}
        second = dict(first)
        second[9] = (point, .8)
        history = {(50000, "叶瞬光", 1): first, (50000, "叶瞬光", 2): second,
                   (100000, "叶瞬光", 2): second}
        with patch("builtins.print"):
            self.assertIsNone(check(history, 50000, "无记录"))
            before, after = check(history, 50000, "叶瞬光")
        self.assertAlmostEqual(before, ((1-round(12.5/13, 3))**2 + round(13.5/14, 3)**2)/2)
        self.assertEqual(after, before)
        # Opening order alone would let an unfinished game into the fit.
        times = {i: (i, 99 if i < 2 else i+.5) for i in range(10)}
        self.assertIsNone(check(history, 50000, "叶瞬光", timeline=times))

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

    def test_pool_weights_matches_equally_and_excludes_the_whole_target(self):
        from auction.confidence_beta import _by_game
        for i in range(19):
            self.game(str(i), actual=1_000_000 if i%2 else 500_000)
        for i in range(5):
            self.game("other"+str(i), state=dict(STATE, room=100000))
        before = load(self.path)
        self.assertNotIn("pool_support", predict(STATE, RESULT, before))
        writer = Collector(path=self.path)
        for turn in range(1, 6):
            writer("long", dict(STATE, round=turn), RESULT)
        writer("long", dict(STATE, round=5), RESULT, actual=1_000_000)
        after = load(self.path)
        self.assertEqual(predict(STATE, RESULT, after)["pool_support"], 20)
        self.assertEqual(predict(STATE, RESULT, after, match_id="long"), predict(STATE, RESULT, before))
        self.assertEqual(_by_game(after, 50000, "叶瞬光")["long"][1], 1)
        self.assertEqual(after.pools[50000, "叶瞬光"][2], .5)

    def test_forward_pool_excludes_unsettled_first_matches_and_future_games(self):
        point = (1., 3., 0., .1)
        rows = {i: (point, .1) for i in range(21)}
        history = {(50000, "叶瞬光", 1):rows, (50000, "叶瞬光", 5):dict(rows)}
        times = {i:(i, i+.5) for i in rows}
        times[0] = (0,23)
        with patch("builtins.print"):
            a,b = check(history, 50000, "叶瞬光", timeline=times, last=1)
            self.assertEqual(a,b)
            times[0] = (0,.5)
            a,b = check(history, 50000, "叶瞬光", timeline=times, last=1)
            self.assertNotEqual(a,b)
