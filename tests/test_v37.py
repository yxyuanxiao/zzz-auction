"""Deterministic synthetic evidence, never the player's archive."""
from copy import deepcopy
from itertools import product
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from auction import predict, ordered, joint, refinement
from auction.boards import consensus
from auction.card_order import reprice
from auction.card_decision import Decision
from auction.card_value import Draws
from auction.metadata import DATA
from auction.review_labels import recover, review_lines, numeric_answers, supplement
from tools.clue_replay import displays, inject
from tests.test_boards import receipt, STATE, TOTAL


class OrderedTests(TestCase):
    def test_first_cell_oriented_and_no_cross_row(self):
        mix=tuple(float(c in (11,21)) for c in ordered.CODES)
        two,n=ordered.partitions(0,2,2,mix,())
        self.assertEqual(two,(0.,1.,1.))
        # A second origin inside a domino precludes that domino.
        both,_=ordered.partitions(0,2,2,mix,((2,1<<8),))
        self.assertEqual(both,(0.,0.,1.))
        across,_=ordered.partitions((1<<11)-1,13,13,mix,())
        self.assertEqual(across,both)
        with self.assertRaises(ordered.TooWide):
            ordered.partitions(0,2,2,mix,(),0)

    def test_does_not_assert_a_trailing_blank_is_occupied(self):
        mix=tuple(float(c in (11,21)) for c in ordered.CODES)
        one,_=ordered.partitions(0,1,2,mix,())
        self.assertEqual(one,(0.,2.))

    def test_intersection_is_one_shared_price(self):
        pools=[(1,2),(1,2),(1,2)]
        cycles=[({0,1},3),({1,2},3),({0,2},3)]
        self.assertEqual(joint.overlap_support(pools,cycles),{})
        cycles[-1]=({0,2},2)
        self.assertEqual(joint.overlap_support(pools,cycles),{0:{1},1:{2},2:{1}})
        self.assertIsNone(joint.overlap_support(pools,cycles,budget=1))

    def test_vector_search_matches_brute_force(self):
        rng=Random(7)
        for _ in range(40):
            pools=[tuple(sorted(rng.sample(range(1,7),3))) for j in range(4)]
            eq=[({0,1,2},rng.randint(4,15)),({2,3},rng.randint(2,12))]
            valid=[x for x in product(*pools) if all(sum(x[i] for i in ids)==v for ids,v in eq)]
            want={i:set(col) for i,col in enumerate(zip(*valid))}
            self.assertEqual(joint.overlap_support(pools,eq),want)

    def test_both_support_guards_and_zeros(self):
        w=np.r_[np.full(100,.01),0.]
        groups=np.arange(len(w))//2
        out,strength,ne,ng=refinement.modify(w,groups,np.r_[10.,np.zeros(100)],refinement.support(w,groups))
        self.assertEqual(out[-1],0.)
        self.assertLess(strength,1)
        self.assertGreaterEqual(ne,79.99)
        self.assertGreaterEqual(ng,39.99)
        self.assertAlmostEqual(out.sum(),1)

    def test_display_forecast_does_not_change_bid_or_random_stream(self):
        state=dict(room=50000,round=5,known={'8204':9})
        a=predict(state,samples=1024)
        with patch('auction.refinement.forecast',return_value=None):
            b=predict(state,samples=1024)
        self.assertIn('median',a.pop('refined'))
        self.assertEqual(a,b)
        self.assertNotIn('refined',predict(dict(state,room=100000),samples=512))
        self.assertNotIn('median',predict(state,samples=8).get('refined',{}))


class LabelTests(TestCase):
    def test_only_settled_complete_two_frame_boards(self):
        b=consensus(receipt(),receipt(),STATE,TOTAL)
        lab=recover(b,TOTAL)
        self.assertEqual(lab['values'][8201],{96})
        self.assertEqual(lab['values'][8002],{TOTAL/96})
        self.assertIsNone(recover(dict(b,verified_frames=1),TOTAL))
        self.assertIsNone(recover(b,TOTAL+50))
        end=dict(version=DATA['version'],event='settlement',settlement_board=b,actual=TOTAL)
        self.assertEqual(review_lines(end,[8201]),[(8201,'96')])
        self.assertEqual(review_lines(dict(end,event='snapshot'),[8201]),[])
        self.assertEqual(review_lines(dict(end,receipt_issue='bad'),[8201]),[])

    def test_use_other_equations_without_self_certification(self):
        raw=dict(possibilities=2,values={8202:{2,3},8204:{4,5}})
        filtered=dict(possibilities=1,values={8202:{2},8204:{5}})
        with patch('auction.review_labels.recover',return_value=filtered) as solve:
            self.assertIs(supplement(raw,{},100,{'8202':7}),raw)
            solve.assert_not_called()
            lab=supplement(raw,{},100,{'8202':2,'cells':12})
            solve.assert_called_once_with({},100,limit=6000,evidence={8202:2})
        self.assertEqual(lab['values'],{8202:{2,3},8204:{5}})
        self.assertEqual(raw['values'][8204],{4,5})

    def test_partial_enumeration_never_becomes_exact(self):
        items=[dict(w=2,h=1,x=1,y=1)]
        with patch('auction.review_labels.solutions',return_value=(items,[],[])):
            lab=recover({},1000)
        self.assertIsNone(lab['possibilities'])
        self.assertEqual(lab['values'],{8201:{1},8002:{500}})
        self.assertEqual(displays(lab,8202,0,0),('ambiguous',[]))

    def test_random_and_ties_stay_unresolved(self):
        items=[dict(w=1,h=1,q='Z',cat='工业物资',price=p,x=i+1,y=1)
               for i,p in enumerate((500000,600000))]
        lab=dict(items=items,values=numeric_answers(items,1100000))
        self.assertEqual(lab['values'][8401],{500000,600000})
        self.assertEqual(displays(lab,8401,1,0),('ambiguous',[]))
        self.assertEqual(displays(lab,8106,0,0),('exact',[1]))
        kind,draw=displays(lab,2201,2,1)
        self.assertEqual(kind,'simulated')
        self.assertEqual(set(draw[0][0]),{'x','y','w','h'})

    def test_counterfactual_does_not_leak_other_fields(self):
        state=dict(items=[],known={},options=[8201,8301],spent=3000)
        original=deepcopy(state)
        changed=inject(state,8201,36)
        self.assertEqual(changed['known'],{'8201':36})
        self.assertEqual(changed['spent'],3000)
        self.assertEqual(changed['items'],[])
        self.assertEqual(state,original)

    def test_decision_reprice_only_deducts_once(self):
        st=dict(options=[8001,8204],costs={'8001':3000,'8204':3000})
        r=predict(st,samples=1024)
        updated=reprice(st,r,dict(st,costs={'8001':5000,'8204':3000}))
        first=next(row for row in r['ranking'] if row['id']==8001)
        second=next(row for row in updated['ranking'] if row['id']==8001)
        self.assertEqual(first['decision_net']-second['decision_net'],2000)
        self.assertEqual(first['decision_gain'],second['decision_gain'])

    def test_crossfit_no_signal_and_perfect_signal(self):
        d=Draws(np.repeat([0,50000],100))
        ev=Decision(d,np.array([[0.,-2000.],[0.,2000.]]))
        self.assertEqual(ev.evaluate(d.mass[:,None]),0)
        perfect=np.column_stack((d.y==0,d.y>0))*d.mass[:,None]
        self.assertGreater(ev.evaluate(perfect),0)
