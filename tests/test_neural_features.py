import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from auction import neural


STATE = dict(agent="叶瞬光", room=50000, round=2)
RESULT = dict(mean=1_000_000, median=900_000, low=500_000, high=1_500_000)


def features(state=STATE, result=RESULT):
    x = neural._sample(state, result)[1]
    assert len(neural.FEATURE_NAMES) == len(x)
    return dict(zip(neural.FEATURE_NAMES, x))


def events():
    for n in range(neural.MIN_MATCHES):
        ts = datetime(2026, 1, 1) + timedelta(hours=n)
        frame = dict(match_id=str(n), state=STATE, result=RESULT, ts=ts.isoformat())
        yield dict(frame, event="snapshot")
        # All three events share a timestamp. Only the first is an input.
        future = dict(frame, state=dict(STATE, items=[dict(q="Z", w=3, h=3)]),
                      result=dict(RESULT, mean=1_120_000))
        yield dict(future, event="action")
        yield dict(future, event="settlement", actual=1_120_000)
        yield dict(future, event="snapshot", ts=(ts + timedelta(seconds=1)).isoformat())


class NeuralFeatureTests(unittest.TestCase):
    def test_observed_outlines_and_dashed_cells(self):
        state = dict(STATE, items=[
            dict(x=11, y=8, w=2, h=2, q="Z"), dict(w=2, h=3, q="B"), dict(q="A")],
            partial=[dict(x=12, y=9, q="Z"), dict(x=1, y=1, q="S"),
                     dict(x=1, y=1, q="S"), dict(x=1, y=1, cat="工业制品"),
                     dict(x=12, y=10, q="Z"), dict(x=13, y=10, q="Z")])
        values = features(state)
        self.assertEqual((values["items"], values["placed_cells"], values["bottom_cells"],
                          values["last_placed_cell"]), (3, 4, 2, 108))
        self.assertEqual([values[f"visible_area_{q}"] for q in "CBASZ"], [0, 6, 0, 0, 4])
        self.assertEqual((values["partial_cells"], values["partial_S"], values["partial_Z"],
                          values["partial_category"]), (2, 1, 1, 1))

    def test_constraints_distinguish_unknown_from_zero(self):
        state = dict(STATE, items=[dict(cat="音像文件")], complete_cats=["音像制品"],
                     category_counts={"工业制品": 0}, category_reveals={"战术装备": ["轮廓"]},
                     known={8105: 0, "8308": 40000},
                     group_facts={"S": {"area": 4}, "全箱": {"count": 35},
                                  "日用服饰": {"count": 7}})
        values = features(state, dict(RESULT, effective_samples=7, warnings=["采样不足"]))
        self.assertEqual((values["count_音像文件"], values["count_工业物资"],
                          values["count_日用服饰"], values["count_战术装备"]), (1, 0, 7, -1))
        self.assertEqual(values["constrained_categories"], 4)
        self.assertEqual((values["area_Z"], values["area_S"], values["total_count"]), (0, 4, 35))
        self.assertAlmostEqual(values["log_effective_samples"], math.log(8))
        self.assertTrue(values["warned"])
        self.assertEqual(features()["log_effective_samples"], -1)
        self.assertEqual(features()["area_Z"], -1)

    def test_layout_and_result_labels_are_never_inputs(self):
        layout = [dict(x=1, y=1, w=3, h=3, q="Z", price=1_120_000)]
        extra = dict(settlement_board=layout, layout=layout, packing={"items": layout},
                     label={"box_value": 1_120_000}, actual=1_120_000, ai=1_120_000)
        self.assertEqual(features(dict(STATE, **extra), dict(RESULT, **extra)), features())
        _, games = neural._matches(events())
        self.assertEqual(len(games), neural.MIN_MATCHES)
        for rows in games:
            self.assertEqual(len(rows), 1)
            x, mean, _, _, actual = rows[0]
            self.assertEqual(x.tolist(), list(features().values()))
            self.assertEqual((mean, actual), (1_000_000, 1_120_000))

    def test_mislabeled_events_cannot_count_towards_threshold(self):
        rows = list(events())
        rows[2]["event"] = "snapshot"
        with self.assertRaisesRegex(ValueError, f"当前有 {neural.MIN_MATCHES - 1} 局"):
            neural._matches(rows)

    def test_v2_records_schema_and_rejects_reordering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            neural.train(events(), path)
            model = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(model["version"], 2)
            self.assertEqual(model["features"], list(neural.FEATURE_NAMES))
            self.assertIsNotNone(neural.estimate(STATE, RESULT, path))
            model["features"].reverse()
            path.write_text(json.dumps(model), encoding="utf8")
            self.assertIsNone(neural.estimate(STATE, RESULT, path))

    def test_legacy_model_uses_original_16_inputs(self):
        state = dict(STATE, known={"8205": 3, "cells": 110}, complete_cats=["日用服饰"],
                     items=[dict(q="S", price=60_000)])
        old = neural._sample(state, RESULT, version=1)[1].tolist()
        self.assertEqual(old, [math.log(1_000_000), -.1, 1., 0., 2, 2, 1, 1,
                               1, 110, 0, -1, 3, 0, 1, .06])
        self.assertEqual(old, list(features(state).values())[:16])
        w = [[0.] * 6 for _ in range(16)]
        w[4][0] = 1.  # The trained V1 round coefficient.
        net = dict(center=[0.] * 16, inverse=[1.] * 16, scale=100_000,
                   layers=[w, [0.] * 6, [1., 0., 0., 0., 0., 0.], [0.]])
        model = dict(STATE, version=1, catalog=neural.DATA["version"], enabled=True,
                     blend=.5, val_ai_mae=1, val_math_mae=2, stages=[2], net=net)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.json"
            path.write_text(json.dumps(model), encoding="utf8")
            self.assertEqual(neural.estimate(state, RESULT, path),
                             round(1_000_000 + 50_000 * math.tanh(2)))
