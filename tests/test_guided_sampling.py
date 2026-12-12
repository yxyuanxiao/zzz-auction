"""Conditional sampling checks with synthetic observations only."""
from unittest import TestCase

import numpy as np

from auction import predict
from auction.catalog import MASK, PAD, Q
from auction.evidence import Evidence
from auction.sampling import _category_slots, _draw_boards, sample


class GuidedSamplingTests(TestCase):
    def test_probability_correction_matches_enumeration(self):
        # Two uncertain slots, a guaranteed match and a padding slot.
        # The prior probabilities of zero, one and two extra matches
        # are 3/16, 10/16 and 3/16. The same prior applies to both rows.
        n = 8000
        prob = np.tile([.25, .75, 1., 0.], (n, 1))
        seen = np.arange(n) % 2
        likelihood = np.array([.02, .1, .8, .2, .05, .03])
        logw = np.zeros(n)
        chosen = _category_slots(np.random.default_rng(41), prob, seen, likelihood, logw)
        self.assertTrue(chosen[:,2].all())
        self.assertFalse(chosen[:,3].any())
        prior = np.array([3, 10, 3])/16
        for count in (0, 1):
            rows = seen == count
            observed = chosen[rows,:2].sum(1)
            posterior = prior * likelihood[count+1:count+4]
            np.testing.assert_allclose(np.exp(logw[rows]) * likelihood[count+1+observed],
                                       posterior.sum(), rtol=1e-12)
            np.testing.assert_allclose(np.bincount(observed, minlength=3)/rows.sum(),
                                       posterior/posterior.sum(), atol=.02)

    def test_two_rare_category_averages_keep_seen_items_and_grade_counts(self):
        state = {"known": {"8509": 111406.25, "8511": 7565},
                 "items": [{"cat": "珠宝饰品"} for _ in range(10)]}
        e = Evidence(state)
        def proposals(guide):
            return _draw_boards(e, 50000, np.random.default_rng(342), 2048, guide=guide)
        old, _ = proposals(False)
        new, w = proposals(True)
        np.testing.assert_array_equal(old[:,:10], new[:,:10])
        np.testing.assert_array_equal(Q[old], Q[new])
        self.assertTrue(np.isfinite(w).all())
        def compatible(b):
            return ((MASK["战术装备"][b].sum(1)%8 == 0) &
                    (MASK["战术装备"][b].sum(1) > 0) &
                    (MASK["珠宝饰品"][b].sum(1)%10 == 0)).mean()
        self.assertLess(compatible(old), .05)
        self.assertGreater(compatible(new), .9)
        result = predict(state, samples=1024)
        self.assertGreaterEqual(result["effective_samples"], 40)
        self.assertFalse(result["warnings"])

    def test_known_count_excludes_fully_observed_category_from_hidden_slots(self):
        e = Evidence({"category_counts": {"战术装备": 8}, "complete_cats": ["日用服饰"],
                      "items": [{"cat": "日用服饰"}]})
        board, _ = _draw_boards(e, 50000, np.random.default_rng(80), 1024, guide=True)
        self.assertTrue((MASK["日用服饰"][board].sum(1)==1).all())
        self.assertGreater((MASK["战术装备"][board].sum(1)==8).mean(), .95)
        self.assertTrue((board==PAD).any())

    def test_exact_red_draw_remains_intact(self):
        e = Evidence({"known": {"8105": 22, "8305": 7000000, "8509": 111406.25}})
        self.assertIsNotNone(e.red)
        def run(guide):
            return sample(e, 100000, np.random.default_rng(34), 512, guide=guide)
        original, prices, ess = run(False)
        guided, updated, new_ess = run(True)
        np.testing.assert_array_equal(guided, original)
        np.testing.assert_array_equal(prices, updated)
        self.assertEqual(new_ess, ess)

    def test_too_few_samples_still_block_payment(self):
        result = predict({"known": {"8509": 111406.25}}, samples=4)
        self.assertLess(result["effective_samples"], 40)
        self.assertEqual(result["bid_cap"], 0)
        self.assertTrue(result["warnings"])
