import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from auction.collection import Collector, rebuild, training_events
from automation.session import Match
from automation.test_session import stable, purchase, final


class CollectionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'matches.jsonl'
        self.writer = Collector(True,self.path)
        self.state = dict(room=50000,agent='叶瞬光',round=1,known={},items=[],options=[8206])
        self.result = dict(mean=2800000,median=2600000,low=900000,high=4600000,
                           bid_cap=1750000,warnings=[],ranking=[dict(id=8002,cost=3000,score=25000)])
        self.dataset = self.path.parent/'dataset'

    def read(self, name):
        return [json.loads(line) for line in (self.dataset/(name+'.jsonl')).read_bytes().splitlines()]

    def test_flow(self):
        m = Match(lambda _:self.result,self.writer,max_bid=1750000)
        frame = purchase()
        action = stable(m,frame)
        m.acknowledge(action)
        self.assertEqual(action.clue,8002)
        stable(m,frame)
        after = purchase()
        after['spent'] = 3000
        after['offers'][1]['obtained'] = True
        after['stats'] = [dict(scope='全部',kind='每格均价',value=23000)]
        stable(m,after)
        m.acknowledge(stable(m,final()))
        stable(m,dict(stage='结算',final_ready=True,total=2300000,own_expense=1900000,
                      own_won=True,net=400000,marks=[dict(price=23123)]))
        self.writer.close()
        info = rebuild(self.path)
        self.assertEqual((info['samples'],info['decisions'],info['complete']),(2,1,1))
        decision, = self.read('decisions')
        self.assertEqual(decision['label']['attempt']['selected_clue'],8002)
        self.assertEqual(decision['label']['confirmed_clues'],[8002])
        self.assertNotIn('8002',decision['observation']['state']['known'])
        self.assertEqual(decision['label']['new_facts']['8002'],23000)
        self.assertEqual(self.read('samples')[0]['label']['box_value'],2300000)
        self.assertNotIn('wallet',self.path.read_text(encoding='utf8'))
        self.assertNotIn('"price": 23123',self.path.read_text(encoding='utf8'))
        self.assertIn('"submitted_bid": 1500000',self.path.read_text(encoding='utf8'))
        self.assertEqual(len(list(training_events(self.path,50000,'叶瞬光'))),3)
        self.assertFalse(list(training_events(self.path,100000,'叶瞬光')))

    def test_missing_receipt_is_not_a_label(self):
        self.writer('a',self.state,self.result)
        self.writer.close('用户停止')
        self.assertEqual(rebuild(self.path)['incomplete'],1)
        self.assertEqual(self.read('samples'),[])
        self.assertEqual(self.read('quality')[0]['reason'],'用户停止')

    def test_bid_strategy_survives_panel_and_history_without_changing_labels(self):
        from panel_history import recent_matches, summarize
        state = dict(self.state, round=5, options=[])
        result = dict(self.result, p25=1850000, p37_5=2200000, normal_bid='p37.5', bid_cap=2000000)
        live = Collector(True,persist=False)('live',state,result,stage='最终拍卖')
        self.assertEqual(live['result'],result)
        for mid, estimate in (('old',self.result),('new',result)):
            writer = Collector(True,self.path)
            writer(mid,state,estimate,stage='最终拍卖')
            writer(mid,state,estimate,actual=2300000)
            writer.close()
        games = recent_matches(self.path)
        self.assertEqual([game['last']['result'] for game in games],[result,self.result])
        self.assertEqual(summarize(games)['mae'],300000)
        old, new = self.read('samples')
        self.assertEqual(old['observation']['result'],self.result)
        self.assertEqual(new['observation']['result'],result)
        for sample in (old,new):
            self.assertEqual(sample['observation']['state'],state)
            self.assertEqual(sample['label'],{'box_value':2300000})

    def test_label_cannot_leak(self):
        self.writer('b',self.state,self.result,stage='线索购买')
        self.writer('b',dict(self.state,known={'8206':3}),self.result,actual=7123450)
        self.writer.close()
        sample, = self.read('samples')
        self.assertEqual(sample['observation']['state']['known'],{})
        self.assertNotIn('7123450',str(sample['observation']))
        self.assertIsNone(self.read('decisions')[0]['label']['confirmed_clues'])
        with self.assertRaises(ValueError):
            self.writer('b',self.state,self.result)

    def test_recovery_and_duplicate_labels(self):
        self.path.write_bytes(b'{"truncated"')
        self.writer('c',self.state,self.result)
        row = self.writer('c',self.state,self.result,actual=1500000)
        self.writer.close()
        with self.path.open('a',encoding='utf8') as f:
            f.write(json.dumps(row)+'\n')
        info = rebuild(self.path)
        self.assertEqual(info['damaged_lines'],[1])
        self.assertEqual(info['samples'],1)
        self.assertEqual(self.read('quality')[0]['duplicate_settlements'],1)
        with self.path.open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(row,actual=1550000))+'\n')
        info = rebuild(self.path)
        self.assertEqual(info['rejected'],1)
        self.assertFalse(self.read('samples'))

    def test_mismatched_or_out_of_order(self):
        self.writer('d',self.state,self.result)
        with self.assertRaises(ValueError):
            self.writer('e',self.state,self.result)
        self.writer('d',dict(self.state,round=4),self.result)
        self.writer('d',dict(self.state,round=2),self.result)
        self.writer('d',self.state,self.result,actual=2500000)
        self.writer.close()
        self.assertEqual(rebuild(self.path)['rejected'],1)
        self.assertFalse(self.read('samples'))
