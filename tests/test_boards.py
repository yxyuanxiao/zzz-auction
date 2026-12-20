"""Synthetic receipt labels. No game access or writes to the player's dataset."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from auction.boards import CATALOG, consensus, load_crop, save_crop, training_board
from auction.collection import Collector, board_training_examples, rebuild
from automation.session import Match, board


CARD = next(m for m in CATALOG.values() if m['w']==m['h']==1)
TOTAL = CARD['price']*96
STATE = dict(room=50000,agent='叶瞬光',round=1,known={'8201':96,'cells':96},items=[])
RESULT = dict(mean=1200000,median=1200000,low=800000,high=2200000,layout=[{'fake':True}],
              candidates=[1230000],warnings=[],ranking=[])


def receipt():
    items = [dict(CARD,x=i%12+1,y=i//12+1) for i in range(96)]
    return dict(rows=10,cols=12,items=items,occupied_cells=96,status='complete',
                grid=[[i+1 if i<96 else 0 for i in range(r*12,r*12+12)] for r in range(10)])


def png():
    from PIL import Image
    buf = io.BytesIO()
    Image.new('RGB',(416,348),'green').save(buf,format='PNG')
    return buf.getvalue()


class BoardTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'matches.jsonl'

    def rows(self, name):
        path = self.path.parent/'dataset'/(name+'.jsonl')
        return [json.loads(s) for s in path.read_bytes().splitlines()]

    def test_order_does_not_matter_but_uncertain_attributes_are_masked(self):
        a,b = receipt(),receipt()
        b['items'].reverse()
        b['grid'] = [[97-i if i else 0 for i in row] for row in b['grid']]
        b['items'][-1].pop('id')
        b['items'][-2].pop('q')
        result = consensus(a,b,STATE,TOTAL)
        self.assertEqual(result['status'],'complete')
        self.assertEqual((result['identified'],result['graded']),(94,95))
        self.assertNotIn('price',result['items'][0])
        self.assertNotIn('q',result['items'][1])
        self.assertEqual(result['grid'][-1],[0]*12)
        self.assertEqual(training_board(result,STATE,TOTAL),result)
        self.assertIsNone(training_board(result,STATE,50))
        self.assertIsNone(training_board(result,dict(STATE,known={'8201':97}),TOTAL))
        self.assertIsNone(training_board(result,dict(STATE,known={'min_cells':97}),TOTAL))
        self.assertIsNotNone(training_board(result,dict(STATE,known={'min_cells':96}),TOTAL))
        self.assertIsNone(training_board(result,dict(STATE,known={str(8202+'CBASZ'.index(CARD['q'])):0}),TOTAL))
        self.assertIsNone(training_board(result,dict(STATE,items=[dict(x=1,y=1,w=2,h=1)]),TOTAL))
        self.assertIsNone(training_board(receipt(),STATE,TOTAL))
        self.assertIsNone(training_board(RESULT['layout'],STATE,TOTAL))

    def test_overlap_bad_indices_unknowns_and_impossible_values(self):
        a = receipt()
        for field,bad in [('x',2),('y',0),('w',100),('h',False)]:
            b = receipt()
            b['items'][0][field] = bad
            self.assertEqual(consensus(a,b,STATE,TOTAL)['status'],'unavailable')
        for change in (-1, 32, False):
            b = receipt()
            b['grid'][-1][2] = change
            self.assertEqual(consensus(a,b,STATE,TOTAL)['status'],'unavailable')
        self.assertEqual(consensus(a,a,STATE,TOTAL-50)['status'],'partial')
        self.assertEqual(consensus(a,None,STATE,TOTAL)['status'],'unavailable')

    def test_receipt_is_separate_and_only_written_once(self):
        writer = Collector(False,self.path)
        m = Match(None,writer)
        for turn in (1,5):
            state = dict(STATE,round=turn)
            writer(m.match_id,state,RESULT,settlement_board=receipt(),_board_png=png())
        self.assertFalse((self.path.parent/'settlement_boards').exists())
        m.saved = state,RESULT,'最终拍卖'
        f = dict(stage='结算',final_ready=True,total=TOTAL,settlement_board=receipt(),_board_png=png())
        m.observe(f)
        self.assertFalse(m.settled)
        m.observe(dict(f,settlement_board=receipt()))
        self.assertTrue(m.settled)
        writer.close()
        raw = [json.loads(s) for s in self.path.read_bytes().splitlines()]
        saved = raw[-1]['settlement_board']
        self.assertEqual(saved['status'],'complete')
        self.assertEqual(load_crop(self.path.parent,saved['image']),png())
        self.assertNotIn('settlement_board',str(raw[:-1]))
        self.assertNotIn('_board_png',str(raw))
        self.assertNotIn('settlement_board',str(self.rows('samples')))
        self.assertEqual(self.rows('samples')[0]['observation']['result']['candidates'],[1230000])
        self.assertEqual(len(self.rows('boards')),1)
        self.assertNotIn('fake',str(self.rows('boards')))
        examples = list(board_training_examples(self.path,50000,'叶瞬光'))
        self.assertEqual([x['round'] for x in examples],[1,5])
        self.assertEqual(examples[-1]["observed_at"], raw[0]["ts"])
        self.assertEqual(examples[0]['label']['settlement_board']['occupied_cells'],96)
        self.assertNotIn('settlement_board',str(examples[0]['observation']))
        self.assertFalse(list(board_training_examples(self.path,100000,'叶瞬光')))
        raw[-1]['settlement_board']['grid'][0][1] = 1
        self.path.write_text(''.join(json.dumps(r)+'\n' for r in raw),encoding='utf8')
        self.assertEqual(rebuild(self.path)['boards'],0)
        self.assertEqual(len(self.rows('samples')),2)

    def test_bad_board_does_not_block_value_or_trigger_training(self):
        writer = Collector(False,self.path)
        m = Match(None,writer)
        writer(m.match_id,STATE,RESULT)
        m.saved = STATE,RESULT,'最终拍卖'
        f = dict(stage='结算',final_ready=True,total=TOTAL,settlement_board=receipt(),_board_png=png())
        m.observe(f)
        m.observe({})  # Lost receipt stability.
        m.observe(dict(f,settlement_board={'status':'unavailable'}))
        with patch('auction.collection.save_crop',side_effect=OSError('disk')):
            m.observe(f)
        writer.close()
        self.assertTrue(m.settled)
        self.assertEqual(self.rows('samples')[0]['label']['box_value'],TOTAL)
        self.assertEqual(self.rows('quality')[0]['board_status'],'unavailable')
        self.assertEqual(self.rows('boards'),[])

    def test_restrict_crop_and_check_identity(self):
        self.assertIsNone(save_crop(self.path.parent,b'not an image'))
        with self.assertRaises(ValueError):
            load_crop(self.path.parent,'../image.png')
        name = save_crop(self.path.parent,png())
        (self.path.parent/'settlement_boards'/name).write_bytes(png()+b'changed')
        with self.assertRaises(ValueError):
            load_crop(self.path.parent,name)
        mark = dict(CARD,x=1,y=1)
        self.assertEqual(board([mark])[0][0]['id'],CARD['id'])
        self.assertNotIn('id',board([dict(mark,price=1)])[0][0])
