import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from auction import intervals, predict
from auction.bidding import final_policy
from auction.collection import Collector, _gain, rebuild
from auction.metadata import DATA


STATE = dict(room=50000, agent='叶瞬光', round=5)


def observation(i, **settings):
    result = dict(low=1_000_000, high=2_000_000, mode='约束采样',
                  calibrated_interval=dict(low=0, high=4_000_000))
    sample = dict(STATE, match_id=str(i), version=DATA['version'], observation=dict(result=result),
                  label=dict(box_value=2_000_000 + i*10_000))
    return dict(sample, **settings)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        model = patch.object(intervals, 'MODEL', self.path/'dataset'/intervals.FILENAME)
        model.start()
        self.addCleanup(model.stop)

    def test_finite_sample_rank_and_separate_profiles(self):
        scores = intervals.Scores()
        for i in range(1, 20):
            scores.add(observation(i))
            scores.add(observation(i))
        scores.add(observation(20, room=100000))
        scores.add(observation(21, version='other'))
        scores.add(observation(22, round=4))
        locked = observation(23)
        locked['observation']['result']['mode'] = '算术锁价'
        scores.add(locked)
        self.assertFalse(scores.model()['profiles'])
        scores.add(observation(20))
        profile, = scores.model()['profiles']
        self.assertEqual((profile['matches'], profile['margin']), (20, 170_000))
        intervals.MODEL.parent.mkdir()
        scores.save(intervals.MODEL.parent)
        args = 1_000_000, 2_000_000, 900_000, 2_050_000
        self.assertEqual(intervals.reference(STATE, *args),
                         dict(low=900_000, high=2_050_000, margin=170_000, matches=20))
        self.assertIsNone(intervals.reference(dict(STATE, round=4), *args))
        self.assertIsNone(intervals.reference(dict(STATE, room=100000), *args))
        self.assertIsNone(intervals.reference(dict(STATE, agent='other'), *args))
        for content in ('x', '[]', '{"profiles":null}', '{"version":"other"}'):
            intervals.MODEL.write_text(content)
            self.assertIsNone(intervals.reference(STATE, *args))

    def test_rebuild_and_predict_change_only_the_display(self):
        state = dict(STATE, options=[8002, 8106, 8204], spent=3000)
        before = [predict(state, samples=n) for n in (4, 1024)]
        path = self.path/'matches.jsonl'
        for i in range(20):
            writer = Collector(True, path)
            mid = str(i)
            result = dict(before[-1], low=1_000_000, mean=1_500_000, median=1_500_000,
                          high=2_000_000, calibrated_interval=dict(low=0, high=3_000_000))
            writer(mid, state, result)
            writer(mid, state, result)
            writer(mid, state, result, actual=2_500_000)
        self.assertEqual(rebuild(path)['complete'], 20)
        model = json.loads(intervals.MODEL.read_bytes())
        self.assertEqual(model['profiles'][0]['matches'], 20)
        self.assertEqual(model['profiles'][0]['margin'], 500_000)
        for n, raw in zip((4, 1024), before):
            shown = predict(state, samples=n)
            self.assertEqual(shown.pop('calibrated_interval')['margin'], 500_000)
            self.assertEqual(raw, shown)
            self.assertEqual(final_policy(raw, 'p50'), final_policy(shown, 'p50'))
        self.assertNotIn('calibrated_interval', predict(dict(STATE, known={8201:1},
                                                             items=[dict(id=4360026)])))

    def test_augmented_observation_is_reversible_and_not_card_credit(self):
        rectangle = dict(x=4, y=1, w=1, h=2)
        patch_ = dict(rectangle, id=4360001, price=340000)
        augmented = dict(STATE, items=[patch_], item_memory=[patch_],
                         likely_complete_cats=['战术装备'])
        self.assertEqual(_gain(dict(STATE, items=[rectangle]), dict(state=augmented))['items'], [])
        writer = Collector(True, self.path/'matches.jsonl')
        row = writer('abc', augmented, dict(calibrated_interval={'margin':1000}))
        self.assertEqual(row['state'], augmented)
        self.assertEqual(row['result']['calibrated_interval'], {'margin':1000})
