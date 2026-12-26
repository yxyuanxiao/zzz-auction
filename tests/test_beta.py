"""Exercise only the advisory channel, never the user's game or archive."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from auction import DATA, predict
from auction.beta import Beta, VERSION, summary
from auction.collection import Collector, snapshot
from auction.hidden_beta import FIELDS, features, fit
from automation.session import Match
from automation.test_session import final, purchase, stable
from tools.beta_train import build


ROOM = 50_000
ROLE = "叶瞬光"
STATE = dict(room=ROOM, agent=ROLE, round=2, items=[dict(q="A", w=2, h=1)],
             known={"8206": 0}, options=[8002, 8205])


class BetaTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"model.json"
        self.empty = Beta(ROOM, ROLE)

    def trained(self):
        r = predict(STATE, samples=512, beta=self.empty)
        base = {k: r["beta"][k]["base"] for k in FIELDS}
        x = features(STATE, r, *base.values())
        sample = (x, base, dict(hidden_count=base["hidden_count"]-6,
                                hidden_value=base["hidden_value"]//2))
        models = fit([[sample]*4]+[[sample]]*9)
        for model in models.values():
            self.assertEqual(model["support"], 10)
            self.assertAlmostEqual(sum(model["weight"]), 10.)
        confidence = {"2": [([1., 3., 0., .05], .15)] * 10}
        self.path.write_text(json.dumps(dict(version=VERSION, catalog=DATA["version"], room=ROOM,
                                            agent=ROLE, hidden=models, confidence=confidence)), encoding="utf8")
        return Beta.load(ROOM, ROLE, path=self.path)

    def test_advisory_only_same_draws_amount_and_rank(self):
        beta = self.trained()
        math = predict(STATE, samples=512)
        out = predict(STATE, samples=512, beta=beta)
        forecast = out.pop("beta")
        self.assertEqual(out, math)
        self.assertEqual(forecast["confidence"]["support"], 10)
        self.assertIsNotNone(forecast["opponent"]["pressure"])
        for k in FIELDS:
            head = forecast[k]
            self.assertLess(head["estimate"], head["base"])
            self.assertLessEqual(head["low"], head["estimate"])
            self.assertGreaterEqual(head["high"], head["estimate"])
        self.assertLessEqual(forecast["hidden_value"]["estimate"], out["median"])
        self.assertIn("Beta", summary(forecast))
        json.dumps(forecast, allow_nan=False)

    def test_unlocated_slot_is_hidden_and_exact_constraints_win(self):
        # The solver reserves an additional slot before drawing the board.
        s = dict(STATE, known={"8201": 2, "8304": 180000, "8205": 2},
                 items=[dict(price=90000)])
        result = predict(s, beta=self.trained())
        self.assertEqual(result["mode"], "算术锁价")
        split = result['beta']['breakdown']
        self.assertEqual((split['priced_count'], split['priced_value'], split['total']), (1, 90000, 180000))
        for item, value in zip(FIELDS, (1, 90_000)):
            self.assertEqual(result["beta"][item]["status"], "exact")
            self.assertEqual(result["beta"][item]["estimate"], value)
        full = predict(dict(s, items=s["items"]*2), beta=self.empty)["beta"]
        self.assertEqual([full[k]["estimate"] for k in FIELDS], [0, 0])
        self.assertEqual(full['breakdown']['priced_value'], 180000)
        self.assertEqual(full['breakdown']['total'], 180000)

    def test_whole_price_does_not_identify_hidden_value(self):
        s = dict(STATE, known={"8002":35278.57, "cells":112}, items=[dict(q="S")])
        r = predict(s, beta=self.empty)
        self.assertEqual(r["median"], 3_951_200)
        self.assertIsNone(r["beta"]["hidden_value"]["estimate"])
        self.assertIsNone(r["beta"]["confidence"]["rate"])
        self.assertIsNone(r['beta']['breakdown']['unpriced_value'])
        self.assertIsNone(r['beta']['breakdown']['total'])

    def test_visible_values_from_paired_draws_are_independent_of_hidden_correction(self):
        import numpy as np
        from auction.hidden_beta import value_breakdown
        from auction.evidence import Evidence
        s = dict(STATE, items=[dict(id=4150001), dict(q='A')])
        parts = dict(box_values=np.array([620000, 1130000, 1140000]),
                     hidden_value=np.array([500000, 950000, 1000000]))
        result = dict(mode='约束采样', median=1130000)
        heads = dict(hidden_value=dict(estimate=890000))
        split = value_breakdown(s, result, Evidence(s), parts, heads)
        # Visible draws are 120k, 180k, 140k. Their median excludes 90k already priced.
        self.assertEqual(split, dict(priced_count=1, priced_value=90000, unpriced_count=1,
                                     unpriced_value=50000, total=1030000, locked=False))
        warned = value_breakdown(s, dict(result, warnings=['读数冲突']), Evidence(s), parts, heads)
        self.assertIsNone(warned['total'])
        self.assertIsNone(warned['unpriced_value'])
        self.assertEqual(warned['priced_value'], 90000)

    def test_later_warning_drops_estimate_without_changing_recorded_values(self):
        s = dict(STATE, items=[dict(id=4150001), dict(q='A')])
        result = predict(s, samples=512, beta=self.empty)
        beta = result['beta']
        split = beta['breakdown']
        self.assertEqual(split['total'], 90000+split['unpriced_value']+beta['hidden_value']['estimate'])
        self.assertNotIn('box_values', json.dumps(beta))
        refreshed = self.empty.refresh(s, dict(result, warnings=['冲突']), beta)
        self.assertIsNone(refreshed['breakdown']['total'])
        self.assertIsNotNone(split['total'])
        self.assertIn('分项合计', summary(beta))

    def test_dashed_cells_do_not_count_as_seen(self):
        s = dict(STATE, known={"8201":35}, items=[dict(x=1, y=1, w=1, h=2, price=90000)],
                 partial=[dict(x=4, y=3, q="S")])
        r = predict(s, samples=512, beta=self.empty)
        self.assertEqual(r["beta"]["hidden_count"]["estimate"], 34)
        self.assertEqual(r['beta']['breakdown']['priced_count'], 1)
        self.assertEqual(r['beta']['breakdown']['unpriced_count'], 0)
        self.assertLessEqual(r["beta"]["hidden_value"]["estimate"], r["median"] - 90000)

    def test_no_cross_profile_or_archive_dependency(self):
        self.trained()
        with patch("auction.confidence_beta.load", side_effect=AssertionError("archive read")):
            model = Beta.load(100000, ROLE, path=self.path)
            self.assertFalse(model.hidden)
            self.assertIsNone(model.history)
            self.path.write_text("{", encoding="utf8")
            self.assertFalse(Beta.load(ROOM, ROLE, path=self.path).hidden)
            model = Beta.live(ROOM, ROLE)
            with patch("auction.beta.model_path", return_value=self.path):
                result = predict(STATE, beta=model, samples=512)
            self.assertIsNone(result["beta"]["confidence"]["rate"])
            self.assertEqual(result["beta"]["hidden_count"]["support"], 0)

    def test_training_respects_loader_byte_limit_and_preserves_previous_model(self):
        archive = self.path.with_name("matches.jsonl")
        hidden = {"hidden_count": {"support": 8}}
        with patch("tools.beta_train.train", return_value=hidden), patch("builtins.print"):
            build(archive, ROOM, ROLE, self.path)
            size = self.path.stat().st_size
            with patch("auction.beta.MAX_MODEL_BYTES", size):
                build(archive, ROOM, ROLE, self.path)
                self.assertEqual(Beta.load(ROOM, ROLE, path=self.path).hidden, hidden)
            with patch("auction.beta.MAX_MODEL_BYTES", size - 1):
                self.assertFalse(Beta.load(ROOM, ROLE, path=self.path).hidden)
                self.path.write_bytes(b"previous")
                with self.assertRaisesRegex(ValueError, "超过加载上限"):
                    build(archive, ROOM, ROLE, self.path)
                self.assertEqual(self.path.read_bytes(), b"previous")

    def test_pool_round_trip_matches_live_rates_without_game_ids(self):
        from auction.confidence_beta import predict as confidence
        archive = self.path.with_name("matches.jsonl")
        r = dict(mean=1250000, median=1200000, low=750000, high=1800000,
                 effective_samples=60, warnings=[])
        for i in range(21):
            writer = Collector(path=archive)
            writer(f"private-game-{i}", STATE, r)
            writer(f"private-game-{i}", STATE, r, actual=1000000 if i%3 else 700000)
        with patch("builtins.print"):
            build(archive, ROOM, ROLE, self.path, last=5)
        saved = Beta.load(ROOM, ROLE, path=self.path)
        live = Beta.load(ROOM, ROLE, path=self.path, archive=archive)
        self.assertNotIn("private-game-", self.path.read_text(encoding="utf8"))
        self.assertEqual(confidence(STATE, r, saved.history), confidence(STATE, r, live.history))
        self.assertEqual(confidence(STATE, r, saved.history)["pool_support"], 21)

    def test_live_stage_refresh_no_change_to_clicks_or_math(self):
        rows = []
        writer = Collector(persist=False)
        def save(*args, **kwargs):
            rows.append(writer(*args, **kwargs))
        model = self.trained()
        match = Match(predict, save, beta=model, max_bid=1_500_000)
        control = Match(predict, Collector(persist=False), max_bid=1_500_000)
        for f in (purchase(2), final()):
            self.assertEqual(stable(match, f), stable(control, f))
            out = dict(match.result)
            data = out.pop("beta")
            self.assertEqual(out, control.result)
            self.assertEqual(snapshot(rows[-1])["result"]["beta"], data)
        self.assertEqual(data["opponent"]["rival_floor"], 1_250_000)
        frame = final()
        frame["final"]["highest"] = 1_750_000
        stable(match, frame)
        self.assertEqual(rows[-1]["result"]["beta"]["opponent"]["rival_floor"], 1_750_000)
        self.assertEqual(rows[-2]["result"]["beta"]["opponent"]["rival_floor"], 1_250_000)
        self.assertNotIn("wallet", json.dumps(rows))
