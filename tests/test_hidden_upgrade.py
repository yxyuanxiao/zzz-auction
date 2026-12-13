from unittest import TestCase

import numpy as np

from auction import hidden_beta
from beta_train import Game, train, validation_errors


def sample(turn=2, known=None, label=400_000):
    state = dict(round=turn, known=known or {})
    result = dict(median=1_000_000, low=300_000, high=1_500_000)
    base = dict(hidden_count=12, hidden_value=500_000)
    x = hidden_beta.features(state, result, 12, 500_000)
    heads = dict(hidden_value=dict(low=50_000, high=800_000, estimate=500_000, cap=900_000))
    return (x, base, dict(hidden_value=label)), heads


class HiddenUpgradeTests(TestCase):
    def test_value_tracks_clue_coverage_and_legacy_models_keep_the_old_query(self):
        row = sample(known={"min_cells": 96, "8203": 2, 8203: 2})
        games = [Game(i, i+.5, [row]) for i in range(8)]
        model = train(games)["hidden_value"]
        previous = train(games, legacy_value=True)["hidden_value"]
        self.assertEqual(model["centres"][0], [2., 1.])
        self.assertEqual(len(previous["centres"][0]), 10)
        near = row[0][0]
        far = sample(known={str(i): i for i in range(9)})[0][0]
        self.assertAlmostEqual(hidden_beta._adjust(model, near, 500_000), -50_000)
        self.assertAlmostEqual(hidden_beta._adjust(model, far, 500_000), 0)
        self.assertAlmostEqual(hidden_beta._adjust(previous, near, 500_000), -25_000)
        self.assertAlmostEqual(hidden_beta._adjust(previous, far, 500_000), -25_000)

    def test_longer_games_do_not_steer_the_kernel_width(self):
        games = [Game(i, i+.5, [sample(turn=2+i%2)]) for i in range(8)]
        first = train(games)["hidden_value"]
        games[0].rows *= 4
        second = train(games)["hidden_value"]
        np.testing.assert_allclose(first["scale"], second["scale"])
        self.assertAlmostEqual(sum(second["weight"]), 8.)

    def test_forward_uses_only_already_settled_games(self):
        # The overlapping game starts earlier but settles after the first
        # test game. Its contradictory receipt must not affect that forecast.
        games = [Game(i, i+.5, [sample()]) for i in range(8)]
        games.append(Game(8., 11., [sample(label=700_000)]))
        games.append(Game(9., 10., [sample()]*4))
        games.append(Game(10., 12., [sample(label=700_000)]))
        errors = validation_errors(games)["hidden_value"]
        self.assertEqual(errors, [(200_000., 225_000., 250_000.),
                                  (100_000., 75_000., 50_000.),
                                  (200_000., 225_000., 250_000.)])
        self.assertFalse(validation_errors(games[:8]))
        self.assertEqual(len(validation_errors(games, forward=False)["hidden_value"]), 11)
