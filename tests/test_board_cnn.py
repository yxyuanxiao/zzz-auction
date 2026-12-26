"""Offline and live CNN checks, without reading or writing the player's archive."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from auction import board_cnn as cnn, predict
from auction.beta import Beta, summary, VERSION
from auction.catalog import DATA
from auction.collection import Collector, snapshot
from auction.hidden_beta import features, fit
from tools import train_board_cnn as trainer


ITEM = dict(x=1, y=1, w=2, h=1, q='A')
STATE = dict(room=50000, agent='叶瞬光', round=2, items=[ITEM], options=[8002, 8205])


def model():
    return dict(profile=list(cnn.PROFILE), version=cnn.VERSION, catalog=DATA['version'],
                nets=[[w.tolist() for w in trainer.initialize(i)] for i in (341, 927, 1729)],
                threshold=cnn.THRESHOLD, enabled=['count', 'cells', 'A', 'S', 'p_high'],
                heads=dict(p_high=dict(support=21, coef=[.01]*cnn.N_FEATURES)))


class BoardTests(TestCase):
    def test_planes_mask_unknowns_and_geometry_only_partial(self):
        x = cnn.encode([ITEM], [dict(x=12, y=10, q='Z')])
        self.assertEqual(x.shape, (10, 12, cnn.CHANNELS))
        self.assertEqual(x.sum(axis=(0,1)).tolist(), [118, 2, 1, 120, 1, 0, 0])
        np.testing.assert_array_equal(x, cnn.encode([dict(ITEM, price=10, actual=1)],
                                                    [dict(x=12, y=10)]*2))
        with self.assertRaises(ValueError):
            cnn.encode([ITEM, ITEM])
        with self.assertRaises(ValueError):
            cnn.encode([dict(w=1, h=1)])

    def test_gradient_and_masked_pool(self):
        x = np.array([cnn.encode([ITEM]), cnn.encode([])], dtype=float)
        y = np.array([[30, 92, 8, 2, 0], [40, 109, 10, 5, 1]])
        params = [a.astype(float) for a in trainer.initialize(341)]
        _, grads = trainer.gradient(params, x, y)
        for a, grad in zip(params, grads):
            j = abs(grad).argmax()
            a.flat[j] += 1e-6
            plus = trainer.gradient(params, x, y)[0]
            a.flat[j] -= 2e-6
            minus = trainer.gradient(params, x, y)[0]
            a.flat[j] += 1e-6
            np.testing.assert_allclose((plus-minus)/2e-6, grad.flat[j], atol=.001, rtol=1e-4)
        x[:, :, :, 0] = 0
        np.testing.assert_array_equal(cnn.forward(params, x), np.zeros_like(y))

    def test_training_minibatch(self):
        planes = np.array([cnn.encode([ITEM]), cnn.encode([])])
        labels = np.array([[33, 96, 7, 2, 0], [40, 111, 12, 4, 1]], dtype='f')
        learned = trainer.fit(4, planes, labels, epochs=2)
        self.assertFalse(np.array_equal(learned[0], trainer.initialize(4)[0]))
        self.assertTrue(np.isfinite(cnn.spatial([learned], planes)).all())
        solo = trainer.fit(4, planes, labels[:, :1], epochs=2)
        self.assertEqual(tuple(p.shape for p in solo), cnn.COUNT_SHAPES)
        alt = planes.copy()
        alt[:, :, :, 4:] = 0
        np.testing.assert_array_equal(cnn.specialist([solo], planes), cnn.specialist([solo], alt))

    def test_no_fabricated_targets_or_visible_leak(self):
        label = dict(items=[ITEM, dict(x=6, y=10, w=1, h=1)])
        target = trainer.receipt_targets(STATE, label, (1_950_000, 2_100_000), 3_000_000)
        self.assertEqual(target, dict(count=1, cells=1))
        label['items'][1]['q'] = 'Z'
        target = trainer.receipt_targets(STATE, label, (2_000_000, 2_000_000), 3_000_000)
        self.assertEqual(target, dict(count=1, cells=1, A=0, S=0, Z=1, p_z=1,
                                      value=2_000_000., p_high=1))

    def test_projection_is_one_real_joint_sample(self):
        post = dict(vectors=np.array([[3, 6, 2, 1, 0], [3, 9, 1, 0, 1], [4, 8, 2, 1, 1]]),
                    mass=np.array([5, 5, 1]), median=np.array([3, 8, 2, 1, 1]))
        selected = cnn.project(post, 3, np.array([4, 8, 2, 1, 1]), trainer.OUTPUTS)
        self.assertIn(list(selected.values()), post['vectors'][:2, 1:].tolist())
        self.assertIsNone(cnn.project(post, 9, np.zeros(5), trainer.OUTPUTS))

    def test_ridge_uses_each_game_once_and_skips_bad_labels(self):
        post = dict(mean=np.ones(5), p_z=.25, p_high=.3)
        r = dict(warn=False, x=np.ones(12), post=post, spatial=np.ones(5),
                 labels={}, truth=dict(p_z=1))
        games = [dict(rows=[r]) for _ in range(cnn.MIN_LOCAL)]
        self.assertEqual(trainer.fit_heads(games[:-1]), {})
        a = trainer.fit_heads(games)
        self.assertEqual(set(a), {'p_z'})
        games[0]['rows'] = [r]*6 + [dict(r, warn=True, truth=dict(p_z=0))]
        b = trainer.fit_heads(games)
        np.testing.assert_allclose(a['p_z']['coef'], b['p_z']['coef'])
        self.assertEqual(b['p_z']['samples'], cnn.MIN_LOCAL + 5)

    def test_time_split_precedes_validation_and_evaluation(self):
        games = [dict(start=i, end=i+.5, rows=[]) for i in range(54)]
        games[8]['end'] = 49
        compared = []
        def score(game, models, heads, enabled, *, single=False):
            self.assertTrue(all(g['end'] < game['start'] for g in models))
            if game['start'] >= 34:
                self.assertTrue(all(g['start'] < 34 for g in models))
                self.assertEqual(enabled, ['count'])
                self.assertTrue(single)
                compared.append(game['start'])
            return dict(count=[2,1 if single else 1.5], value=[1,2])
        with patch.object(trainer, 'local_models', side_effect=lambda gs: (gs, {})), \
             patch.object(trainer, 'compare', side_effect=score):
            result = trainer.evaluate(games)
        self.assertEqual(result['train_games'], 33)
        self.assertTrue(result['specialist'])
        self.assertEqual(compared, list(range(34, 54)))

    def test_bad_weights_never_overwrite_good_file(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)/'cnn.json'
            self.assertIsNone(cnn.load(p))
            data = model()
            trainer.save_model(p, data)
            self.assertIsNotNone(cnn.load(p))
            saved = p.read_bytes()
            data['nets'][0][0] = [0]
            with self.assertRaises(ValueError):
                trainer.save_model(p, data)
            self.assertEqual(p.read_bytes(), saved)
            for invalid in [dict(profile=[100000, '叶瞬光']), dict(catalog='bad'),
                            dict(enabled=['value']), dict(nets=[]),
                            dict(heads={'p_z': dict(support=20, coef=['1']*10)})]:
                p.write_text(json.dumps(dict(model(), **invalid)), encoding='utf8')
                self.assertIsNone(cnn.load(p))
            p.write_bytes(b'{' + b' '*512_000)
            self.assertIsNone(cnn.load(p))

    def test_live_load_recording_fallback_and_exact_count(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'beta.json'
            weights = Path(directory)/'cnn.json'
            spec = [[a.tolist() for a in trainer.initialize(6, single=True)]]*3
            trainer.save_model(weights, dict(model(), specialist=spec))
            base = dict(hidden_count=33, hidden_value=1_500_000)
            x = features(STATE, dict(median=2_000_000, high=3_000_000, low=900_000), 33, 1_500_000)
            hidden = fit([[(x,base,base)]]*10)
            path.write_text(json.dumps(dict(version=VERSION, catalog=DATA['version'], room=50000,
                                            agent='叶瞬光', hidden=hidden, confidence={})), encoding='utf8')
            with patch('auction.beta.model_path', return_value=path), patch.object(cnn,'MODEL',weights):
                m = Beta.live(*cnn.PROFILE)
                r = predict(STATE, samples=1024, beta=m)
                old_model = Beta.load(*cnn.PROFILE, path=path)
                old = predict(STATE, samples=1024, beta=old_model)
                record = Collector(persist=False)('game', STATE, r)
                beta = r.pop('beta')
                ref = old.pop('beta')
                self.assertEqual(r, old)
                self.assertEqual(r, predict(STATE, samples=1024))
                self.assertEqual(snapshot(record)['result']['beta'], beta)
                self.assertIn('CNN', summary(beta))
                self.assertNotIn('board_cnn', ref)
                joint = beta['board_cnn']
                self.assertEqual(joint['count_source'], 'specialist')
                warned = m.refresh(STATE, dict(r, warnings=['品质轮廓冲突']), beta)
                self.assertNotIn('board_cnn', warned)
                self.assertIn('board_cnn', beta)
                self.assertEqual(joint['cells']+joint['empty']+2, 120)
                self.assertLessEqual(sum(joint[q] for q in 'ASZ'), beta['hidden_count']['estimate'])
                self.assertEqual(ref['hidden_value'], beta['hidden_value'])
                known = predict(dict(STATE, known={8201:35}), beta=m, samples=1024)['beta']
                self.assertEqual(known['hidden_count']['estimate'], 34)
                self.assertEqual(known['hidden_count']['status'], 'exact')
                self.assertNotIn('board_cnn', predict(dict(STATE, items=[dict(q='A')]),
                                                    beta=m, samples=1024)['beta'])
                with patch.object(cnn, 'spatial', side_effect=MemoryError):
                    self.assertEqual(predict(STATE, samples=1024, beta=m)['beta'], ref)
                self.assertIsNone(Beta.load(100000, '叶瞬光').cnn)
                json.dumps(beta, allow_nan=False)
