from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from auction import hidden_beta, predict
from auction.beta import Beta
from auction.count_prior import COEFFICIENTS, estimate, geometry
from tools import beta_train
from tools.fit_count_prior import fit


STATE = dict(room=50000, agent="叶瞬光", round=2,
             items=[dict(x=1, y=1, w=2, h=1, q="A")])


class CountPriorTests(TestCase):
    def test_check_only_never_serializes_a_model(self):
        with TemporaryDirectory() as temp, patch("builtins.print"), \
                patch.object(beta_train, "NamedTemporaryFile") as writer:
            source = Path(temp) / "matches.jsonl"
            source.touch()
            beta_train.build(source, 50000, "叶瞬光", None, last=26)
        writer.assert_not_called()

    def test_reproduce_without_a_personal_archive(self):
        games, weights = fit()
        self.assertEqual(games, 879)
        np.testing.assert_allclose(weights, COEFFICIENTS, rtol=0, atol=1e-8)

    def test_marks_only_change_observed_extent(self):
        item = STATE["items"]
        mark = dict(x=12, y=10)
        self.assertEqual(geometry(item, [mark])[3], 120)
        self.assertEqual(geometry(item, [mark]), geometry(item, [mark, mark]))
        self.assertEqual(geometry(item), geometry(item, [dict(mark, confirmed_dashed=False)]))
        self.assertEqual(geometry(item), geometry(item, [dict(x=13, y=3)]))
        self.assertIsNone(geometry(item * 2))

    def test_profile_and_solid_outlines_required(self):
        self.assertGreater(estimate(STATE), 0)
        for changes in [dict(room=100000), dict(agent="星见雅"), dict(items=[]),
                        dict(items=[dict(w=2, h=1)])]:
            self.assertLess(estimate(dict(STATE, **changes)), 0)
        self.assertEqual(estimate(STATE), estimate(dict(STATE, actual=1, bid=1, final={})))

    def test_count_projection_uses_real_options_and_never_changes_value_head(self):
        x = hidden_beta.features(STATE, dict(median=100, high=150, low=40), 6, 50)
        x[11] = 12
        model = dict(support=8, kind="hidden_count")
        options = np.array([3, 6, 8, 12])
        with patch.object(hidden_beta, "_adjust", return_value=0):
            head = hidden_beta._head(x, model, 6, 3, 12, options)
            self.assertEqual(head["estimate"], 8)
            self.assertEqual(hidden_beta._head(x, {}, 6, 3, 12, options)["estimate"], 6)
            self.assertEqual(hidden_beta._head(x, model, 6, 3, 12, options,
                                               use_geometry=False)["estimate"], 6)
            self.assertEqual(hidden_beta._head(x, model, 6, 3, 12)["estimate"], 6)
            x[11] = 1000
            self.assertEqual(hidden_beta._head(x, model, 6, 3, 8, options)["estimate"], 8)

    def test_live_count_model_keeps_quotes_and_cards_identical(self):
        state = dict(STATE, options=[8002, 8205])
        math = predict(state, samples=1024)
        x = hidden_beta.features(state, math, 30, 1_000_000)
        row = (x, dict(hidden_count=30), dict(hidden_count=28))
        models = hidden_beta.fit([[row] for _ in range(8)])
        model = Beta(50000, "叶瞬光", hidden=models)
        enriched = predict(state, beta=model, samples=1024)
        head = enriched.pop("beta")["hidden_count"]
        self.assertIn("棋盘空位", head["reason"])
        self.assertEqual(math, enriched)
        known = predict(dict(STATE, known={8201: 35}), beta=model, samples=1024)
        self.assertEqual(known["beta"]["hidden_count"]["estimate"], 34)
        self.assertEqual(known["beta"]["hidden_count"]["status"], "exact")
