import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from auction import predict, record
from auction.catalog import DATA, ROOMS, CLUES, ROOT, prior
from auction.evidence import Evidence
from tools.replay import known_facts


class AuctionTests(unittest.TestCase):
    def test_batched_evidence_preserves_estimates_and_ranking(self):
        state = json.loads((ROOT/'examples/round.json').read_bytes())
        with patch('auction.sampling.SCORE_BATCH',50000):
            expected = predict(state,samples=512)
        with patch('auction.sampling.SCORE_BATCH',117):
            self.assertEqual(predict(state,samples=512),expected)

    def test_lattice(self):
        m = predict({'known':{'8002':50000.49,'cells':103},'options':[8206,8401]})
        self.assertEqual(m['mean'],5150050)
        self.assertEqual(m['high'],m['low'])
        self.assertTrue(all(x['score']<=0 for x in m['ranking']))
        self.assertEqual(m['ai'],None)
        with self.assertRaises(ValueError):
            predict({'known':{'8002':50000.49,'cells':104}})

    def test_wrong_clues(self):
        for k in [{'8001':'S','8206':1},{'cells':85,'min_cells':90},
                  {'8206':1,'8305':212350},{'8205':2,'8503':33333.33},
                  {'8201':0},{'8202':-1},{'8206':0,'8305':1000000}]:
            with self.subTest(k=k),self.assertRaises(ValueError):
                predict({'known':k})
        with self.assertRaises(ValueError):
            predict({'known':{'8206':0},'items':[{'q':'Z'}]})

    def test_all_cards_and_rooms(self):
        self.assertEqual(len(DATA['items']),355)
        self.assertEqual(len(CLUES),121)
        for room,(start,step) in ROOMS.items():
            result = predict({'room':room,'options':list(CLUES)}, samples=512)
            self.assertEqual(len(result['ranking']),121)
            self.assertLessEqual(result['low'],result['median'])
            self.assertLessEqual(result['median'],result['high'])
            self.assertEqual(result['ranking'][0]['id'],8002)
            cap = result['bid_cap']
            self.assertTrue(cap==0 or cap>=start and (cap-start)%step==0)
            self.assertTrue(cap<=result['median'])
            self.assertGreater(len(prior(room)[0]),100)

    def test_zero_red_and_expensive(self):
        state = json.loads((ROOT/'examples/round.json').read_bytes())
        m = predict(state)
        self.assertEqual(m,predict(state))
        self.assertEqual(m['ranking'][0]['id'],8002)
        self.assertEqual(m['ranking'][-1]['gain'],0)
        self.assertEqual(m['ranking'][-1]['id'],8305)
        state['costs']['8002'] = 50000000
        state['spent'] = 50000000
        r = predict(state)
        self.assertEqual(r['ranking'][-1]['id'],8002)
        self.assertEqual(r['bid_cap'],0)
        self.assertEqual(m['mean'],r['mean'])

    def test_role_and_complete(self):
        z = predict({'agent':'雅','round':2,'options':[3001,3002,3003]})
        self.assertEqual({r['id'] for r in z['ranking'] if r['redundant']},{3001,3002})
        e = Evidence({'complete_cats':['收藏纪念'],
                      'items':[{'w':1,'h':2,'q':'S','cat':'收藏纪念'}]})
        self.assertEqual(e.groups['收藏纪念']['count'],1)

    def test_all_prices_and_overlaps(self):
        one = {'price':90000,'q':'S','cat':'收藏纪念','w':1,'h':2}
        r = predict({'known':{'8201':2,'8304':180000,'8309':180000},'items':[one,one]})
        self.assertEqual(r['mean'],180000)
        with self.assertRaises(ValueError):
            predict({'known':{'8201':2,'8304':180000,'8309':230000},'items':[one,one]})

    def test_public_model_is_stage_specific(self):
        s = {'agent':'叶瞬光','room':100000,'round':5,
             'known':{'8206':1,'min_cells':102},'items':[{'q':'Z'}]}
        with patch('auction.neural.model_path',return_value=ROOT/'missing-example-model.json'):
            r = predict(s,use_ai=True)
            self.assertIsNone(predict(s)['ai'])
            self.assertIsNotNone(r['ai'])
            self.assertEqual(r['bid_cap'],predict(s,use_ai=False)['bid_cap'])
            self.assertIsNone(predict(dict(s,round=2),use_ai=True)['ai'])
            self.assertIsNone(predict(dict(s,room=50000),use_ai=True)['ai'])

    def test_log_separates_settlement(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'game.jsonl'
            with patch('auction.LOG',path):
                record('a',{},dict(mean=1000000))
                record('a',{},dict(mean=1000000),actual=1200000,bid=750000)
                rows = [json.loads(t) for t in path.read_text(encoding='utf8').splitlines()]
                self.assertIsNone(rows[0]['actual'])
                self.assertEqual(rows[1]['actual'],1200000)
                self.assertEqual(rows[1]['bid'],750000)
                with self.assertRaises(ValueError):
                    record('b',{},{},actual=1000001)

    def test_ocr_text(self):
        self.assertEqual(known_facts(['个人线索：所有Z级藏品的总数量为1件。',
                                      '公共线索：所有藏品占格每格的均价为39，285.91。',
                                      '所有藏品的总数量为？件。']),
                         {'8206':1,'8002':39285.91})
