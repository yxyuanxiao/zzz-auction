"""Terminal estimates only use the last verified clue round, never bids or receipts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from auction import predict
from auction.beta import Beta, summary
from auction.collection import Collector
from auction.terminal_beta import check, fit, valid
from automation.session import Match
from automation.test_session import final, purchase, stable
from tools.beta_train import build


STATE = dict(agent="叶瞬光", room=50000, round=5)
RESULT = dict(mean=2_000_000, low=1_500_000, median=2_000_000, high=3_000_000)
EXTRA = dict(stage="最终拍卖", last_round=2)


class TerminalTests(TestCase):
    def test_paired_signs_minimum_and_clamping(self):
        below = (1500000, 2000000, 3000000, 500000)
        above = (1500000, 2000000, 3000000, 9000000)
        self.assertIsNone(fit([above]*19))
        self.assertIsNone(fit([above]*11+[below]*9))
        self.assertEqual(fit([above]*20), (20, .25, 20))
        self.assertEqual(fit([below]*20), (20, -.25, 20))
        for corrupt in [[20, float("nan"), 12], [20, 10, 14], [9, .4, 8], [20, .4, 21]]:
            self.assertFalse(valid(corrupt))

    def test_observed_round_first_frame_profile_and_no_click_effect(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/"matches.jsonl"
            path = Path(tmp)/"model.json"
            for i in range(22):
                mid = f"personal-{i}"
                writer = Collector(path=source)
                writer(mid, dict(STATE, round=3 if i == 21 else 2), RESULT, stage="公共线索")
                writer(mid, STATE, dict(RESULT, warnings=["警告"] if i==20 else []), stage="最终拍卖")
                writer(mid, STATE, dict(RESULT, median=2900000), stage="最终拍卖")
                writer(mid, STATE, RESULT, actual=2500000)
            with patch("builtins.print"):
                build(source, 50000, "叶瞬光", path)
            self.assertNotIn("personal-", path.read_text(encoding="utf8"))
            frozen = Beta.load(50000, "叶瞬光", path=path)
            live = Beta.load(50000, "叶瞬光", path=path, archive=source)
            self.assertEqual(live.history.terminal, frozen.history.terminal)
            forecast = frozen.refresh(STATE, RESULT, {}, EXTRA)
            self.assertEqual(forecast["terminal"]["estimate"], 2250000)
            self.assertIn("终拍整箱参考", summary(dict(forecast, hidden_count={}, hidden_value={})))
            for change in (dict(last_round=3), dict(stage="表格"), dict(last_round=None)):
                self.assertNotIn("terminal", frozen.refresh(STATE, RESULT, forecast, dict(EXTRA, **change)))
            for change in (dict(warnings=["警告"]), dict(mode="算术锁价"), dict(high=2000000)):
                self.assertNotIn("terminal", frozen.refresh(STATE, dict(RESULT, **change), forecast, EXTRA))
            for change in (dict(room=100000), dict(match_id="personal-1")):
                self.assertNotIn("terminal", live.refresh(dict(STATE, **change), RESULT, forecast, EXTRA))
            control = Match(predict, Collector(persist=False), max_bid=1500000)
            aided = Match(predict, Collector(persist=False), beta=frozen, max_bid=1500000)
            for frame in [purchase(2), final()]:
                self.assertEqual(stable(control, frame), stable(aided, frame))
            out = dict(aided.result)
            self.assertIn("terminal", out.pop("beta"))
            self.assertEqual(out, control.result)

    def test_check_excludes_overlapping_and_future_matches(self):
        rows = {i: (1500000, 2000000, 3000000, 2500000) for i in range(21)}
        times = {i: (i, i+.5) for i in rows}
        times[0] = (0, 22)
        with patch("builtins.print") as out:
            check({(50000, "叶瞬光", 2):rows}, times)
            out.assert_not_called()
            times[0] = (0, .5)
            check({(50000, "叶瞬光", 2):rows}, times, last=1)
            self.assertIn("250,000", out.call_args.args[0])
