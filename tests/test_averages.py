import unittest
from unittest.mock import patch
import numpy as np

from auction import predict
from auction.averages import price_step, rounded_total
from auction.catalog import CATS
from auction.evidence import Evidence
from auction.information import category_gain
from auction.redundancy import Redundancy
from auction.sampling import _per_cell


class DecimalInversion(unittest.TestCase):
    def test_catalogue_steps_and_rounded_products(self):
        self.assertEqual([price_step(g) for g in ('全箱','A','S','Z')],[50,500,1000,50000])
        self.assertEqual(rounded_total(137627.78,9),1238650)
        self.assertIsNone(rounded_total(137627.77,9))
        self.assertEqual(rounded_total(67946.88,16),1087150)
        self.assertIsNone(rounded_total(67946.87,16))
        # Both common rounding rules remain possible for x.xx5 with an even cent below.
        for mean in (1128.12,1128.13):
            self.assertEqual(rounded_total(mean,16),18050)
        with self.assertRaises(ValueError):
            rounded_total(123.456,3)

    def test_true_total_survives_each_denominator(self):
        for n in range(1,121):
            for unit in (50,500,1000,50000):
                total = unit*(131+n*7)
                self.assertEqual(rounded_total(round(total/n,2),n,unit),total)
                half_up = (200*total+n)//(2*n)/100
                self.assertEqual(rounded_total(half_up,n,unit),total)

    def test_industrial_average_before_and_after_tightening(self):
        state = {'known':{8510:26091.67,8201:18},'options':[8311]}
        e = Evidence(state)
        self.assertEqual(e.domains['工业物资'],{6:156550,12:313100,18:469650})
        self.assertFalse(Redundancy(state,e).reason(8311))
        state['known'][8201] = 10
        e = Evidence(state)
        self.assertEqual(e.groups['工业物资']['count'],6)
        self.assertEqual(e.groups['工业物资']['total'],156550)
        self.assertTrue(Redundancy(state,e).reason(8311))
        self.assertIn('156,550',' '.join(e.deductions))

    def test_candidate_area_stays_linked_to_group_count(self):
        state = dict(known={8201:2},group_facts={'S':{'per_cell':8333.33}})
        e = Evidence(state)
        self.assertEqual(e.cell_domains['S'],{6:50000,12:100000})
        # A mismatch in a proposal cannot mix one item's count with two items' subtotal.
        cells,values = _per_cell(e,'S',np.array([1,2]),np.array([12,6]))
        self.assertEqual(cells.tolist(),[6,12])
        self.assertEqual(values.tolist(),[50000,100000])
        state['group_facts']['S']['avg'] = 50000
        self.assertEqual(Evidence(state).domains['S'],{1:50000,2:100000})
        state['known'][8201] = 1
        self.assertEqual(Evidence(state).groups['S']['area'],6)

    def test_whole_box_grid_eliminates_one_of_two_values(self):
        state = {'known':{8002:35278.57,'min_cells':102}}
        out = predict(state,samples=256)
        self.assertEqual(out['candidates'],[3704250,3951200])
        detail = ' '.join(out['deductions'])
        self.assertIn('105 格 → 3,704,250',detail)
        self.assertIn('112 格 → 3,951,200',detail)
        state['known']['min_cells'] = 106
        out = predict(state,samples=256)
        self.assertEqual((out['mode'],out['mean']),('算术锁价',3951200))

    def test_whole_count_and_multiple_scopes(self):
        state = {'group_facts':{'全箱':{'avg':137315.38,'area':16}}}
        e = Evidence(state)
        self.assertEqual(e.known[8201],13)
        self.assertEqual(e.floor,e.ceiling)
        self.assertEqual(e.floor,1785100)
        self.assertTrue(Redundancy(state,e).reason(8201))
        self.assertEqual(Evidence({'known':{8504:416666.67,8201:5}}).domains['Z'],{3:1250000})
        self.assertEqual(Evidence({'known':{8515:137315.38,8201:20}}).domains[1],{13:1785100})


class LinkedClues(unittest.TestCase):
    def test_average_and_count(self):
        e = Evidence(dict(known={8205:2,8503:95000}))
        self.assertEqual(e.groups['S']['total'],190000)
        self.assertTrue(Redundancy({},e).reason(8304))
        self.assertIn('190,000',' '.join(e.deductions))

    def test_per_cell_known_from_outlines(self):
        # Rounded two-decimal price, 95,000 for 2 cells + 28,000 for one.
        state = dict(items=[dict(cat='音像文件',w=2,h=1),dict(cat='音像文件',w=1,h=1)],
                     complete_cats=['音像文件'],group_facts={'音像文件':{'per_cell':41000}},
                     options=[7004,8308,8512,8311])
        group = Evidence(state).groups['音像文件']
        self.assertEqual((group['count'],group['area'],group['total']),(2,3,123000))
        out = predict(state,samples=256)
        self.assertEqual({r['id'] for r in out['ranking'] if r['redundant']},{7004,8308,8512})

    def test_rounding_and_mismatch(self):
        # 180,000 / 4 cells and 18,000 / 2 cells in the industrial group.
        state = dict(category_counts={'工业物资':2},known={8510:99000},
                     group_facts={'工业制品':{'area':6,'per_cell':33000}})
        self.assertEqual(Evidence(state).groups['工业物资']['total'],198000)
        state['group_facts']['工业制品']['per_cell'] = 35000
        with self.assertRaises(ValueError):
            Evidence(state)
        group = Evidence(dict(group_facts={'工业物资':dict(count=1,area=9,per_cell=2666.67)}))
        self.assertEqual(group.groups['工业物资']['total'],24000)
        with self.assertRaises(ValueError):
            Evidence(dict(group_facts={'工业物资':dict(count=1,area=9,per_cell=2666.66)}))

    def test_whole_box_and_scope(self):
        state = dict(known={'cells':102,8201:34},
                     group_facts={'全箱':{'avg':150000}},options=[8002])
        p = predict(state)
        self.assertEqual((p['low'],p['high']),(5100000,5100000))
        self.assertTrue(p['ranking'][0]['redundant'])
        with self.assertRaises(ValueError):
            Evidence(dict(state,known=dict(state['known'],**{'8002':55000})))

    def test_category_card_values_only_unseen_draws(self):
        e = Evidence({})
        check = Redundancy({'category_reveals':{c:['完整信息'] for c in CATS[:-1]}},e)
        board = np.array([[0],[1]])
        with patch('auction.information.gain',return_value=60000):
            # One new group in six, or five new pairs in fifteen.
            for key,want in [(5001,10000),(5002,20000),(5004,10000)]:
                self.assertEqual(category_gain(key,50000,board,[1,2],check),want)
