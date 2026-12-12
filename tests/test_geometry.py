import unittest

import numpy as np
from auction import predict
from auction.catalog import A, MASK, V
from auction.evidence import Evidence
from auction.geometry import capacity, rectangles
from auction.sampling import sample


class BoardConstraints(unittest.TestCase):
    def test_conflict(self):
        a = dict(x=1,y=1,w=2,h=1)
        for b in [dict(a,x=2),dict(a,x=12),dict(a,x=0),dict(a,y=11),dict(w=2,h=1,x=5)]:
            with self.assertRaises(ValueError):
                Evidence(dict(items=[a,b]))

    def test_last_cell_and_orientation(self):
        items = [dict(x=x,y=y,w=1,h=2) for x in range(2,13,2) for y in range(1,10,2)]
        e = Evidence(dict(items=items))
        self.assertEqual(e.lo,120)
        self.assertFalse(e.hidden[A>=4].any())
        self.assertTrue(e.hidden[A==2].any())
        with self.assertRaises(ValueError):
            Evidence(dict(items=items+[dict(w=2,h=1)]))
        with self.assertRaises(ValueError):
            Evidence(dict(items=items,known={'cells':118}))

    def test_residue_bound(self):
        self.assertEqual(capacity(rectangles(22),2,2),30)
        self.assertEqual(capacity(rectangles(34),3,4),8)
        square = rectangles(22)
        self.assertEqual(capacity((square[0],square[1],square[4]),2,2),2)

    def test_partial_is_not_a_second_item(self):
        state = dict(partial=[dict(x=1,y=1,q='Z'),dict(x=2,y=1,q='Z')],known={'8206':1})
        e = Evidence(state)
        self.assertEqual(len(e.pools),0)
        self.assertEqual(len(e.grid.witnesses),1)
        b,_,_ = sample(e,50000,np.random.default_rng(1),512)
        self.assertTrue((MASK['Z'][b].sum(1)==1).all())

    def test_tied_highest(self):
        with self.assertRaises(ValueError):
            Evidence(dict(known={'8401':4000000,'8001':'S'}))
        known = {'8206':1,'8401':4000000}
        e = Evidence(dict(known=known))
        self.assertEqual(e.known[8001],'Z')
        self.assertEqual(e.groups['Z']['total'],4000000)
        b,_,_=sample(e,100000,np.random.default_rng(1),512)
        self.assertTrue(np.all((MASK['Z'][b]*V[b]).sum(1)==4000000))
        two = Evidence(dict(known={'8206':2,'8401':4000000,'8106':12}))
        self.assertNotIn('total',two.groups['Z'])

    def test_red_redundancy(self):
        result = predict({'known':{'8305':400000},'options':[8105,8206,8504]})
        self.assertTrue(all(x['gain']==0 for x in result['ranking']))
        self.assertTrue(any('件数' in x for x in result['deductions']))
