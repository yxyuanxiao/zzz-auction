"""Tests for the offline experiment. No archive, model or game access."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import numpy as np

import studies.partial_study as study
from auction import predict


class StudyTests(unittest.TestCase):
    def test_observed_round_does_not_fill_gaps(self):
        def turn(*values):
            return study.observed_round([{"round":v} for v in values])
        self.assertEqual(turn(1,2,5), 2)
        self.assertEqual(turn(2,3,4,5), 4)
        self.assertIsNone(turn(1,3,5))
        self.assertIsNone(turn(5))

    def test_first_final_never_draws_on_the_label_or_solver_example(self):
        def game(i, actual):
            stamp = f"2026-12-12T11:{i:02d}:30+08:00"
            first = dict(state=dict(round=5), result=dict(median=1550000),
                         ts=stamp.replace(":30+", ":00+"))
            sample = dict(round=5, label={"box_value":actual})
            return stamp, [sample], first, dict(settlement_board={"label":actual})

        def run(last):
            games = [game(i, 2000000+i*20000) for i in range(5)] + [game(5,last)]
            fake = dict(math=1550000, low=500000, high=3000000, scaled=1500000)
            with patch.object(study,"games",return_value=games), \
                    patch.object(study,"forecast",side_effect=lambda *a:(dict(fake),(np.ones(8),900000))) as fc, \
                    patch.object(study,"reference",return_value=(100, {}, None)), \
                    patch.object(study,"hidden_bounds",side_effect=lambda s,b,x:(x//2,x//2)):
                result = study.study()["rows"]
                self.assertTrue(all(c.args[0] == {"round":5} for c in fc.call_args_list))
                self.assertTrue(all(r["partial"] is None and r["residual"] is None for r in result[:-1]))
                self.assertEqual(result[-1]["train_games"], 5)
                return result[-1]
        a,b = run(3000000),run(1000000)
        self.assertNotEqual(a["hidden"],b["hidden"])
        for key in ("partial","residual"):
            self.assertIsNotNone(a[key])
            self.assertEqual(a[key],b[key])

    def test_math_matches_normal_path_and_first_round_unknown_is_neutral(self):
        state = dict(round=5, room=50000, agent="叶瞬光", known={"8206":0})
        actual = predict(state)
        fn = Mock(side_effect=AssertionError("should not weight without round"))
        out, features = study.forecast(state, None, {2:1.5}, fn)
        self.assertEqual((out["math"], out["low"], out["high"], out["ess"]),
                         tuple(actual[k] for k in ("median", "low", "high", "effective_samples")))
        for k in ("weighted","scaled","scaled_part"):
            self.assertEqual(out[k],out["math"])
        self.assertEqual(features[1],out["math"])

    def test_arithmetic_lock_cannot_be_adjusted(self):
        state = dict(round=5, room=50000, agent="叶瞬光", known={"8002":35278.57,"cells":112})
        out, features = study.forecast(state, 2, {2:1.5}, Mock())
        self.assertIsNone(features)
        for key in ("math","weighted","scaled","scaled_part"):
            self.assertEqual(out[key],3951200)

    def test_weighting_and_output(self):
        self.assertEqual(study.weighted_median(np.array([8,1,5]), np.array([.7,.1,.2])),8)
        with tempfile.TemporaryDirectory() as temp:
            report = dict(reference_n=11,rows=[],note="</script>")
            study.write_report(report,temp)
            html = (Path(temp)/"partial_study.html").read_text(encoding="utf8")
            self.assertNotIn("__STUDY_DATA__",html)
            self.assertNotIn('"</script>"',html)
            self.assertEqual(json.loads((Path(temp)/"partial_study.json").read_bytes()),report)
