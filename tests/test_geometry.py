import unittest

import numpy as np
from auction import predict
from auction.catalog import A, MASK, PAD, SHAPE, V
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

    def test_dashes_need_distinct_placements_but_can_share_one_shape(self):
        marks = [dict(x=x,y=1,q='S') for x in (1,2,12)]
        e = Evidence(dict(partial=marks))
        self.assertEqual(e.grid.hidden_min, {'S': 2})
        self.assertEqual(e.grid.grade_min, {'S': 2})
        self.assertNotIn('S', e.groups)
        self.assertNotIn(8201, e.known)
        # Both boards can show one S, but only one can cover both ends.
        s, c = [np.flatnonzero(MASK[q] & (SHAPE == 11))[0] for q in ('S', 'C')]
        logw = np.zeros(2)
        e.grid.weight(np.array([[s, c], [s, s]]), logw)
        self.assertTrue(np.isfinite(logw).all())
        self.assertLess(logw[0], logw[1])

    def test_dashed_grade_residual_area_and_narrow_space(self):
        # Each corner is isolated. Two S singles use only two of 27 S
        # cells, so a minimum of three more items is required (max 12).
        items = [dict(x=x,y=y,w=1,h=1,q='B') for x,y in ((2,1),(1,2),(11,1),(12,2))]
        marks = [dict(x=x,y=1,q='S') for x in (1,12)]
        e = Evidence(dict(items=items, partial=marks, known={8104:27}))
        self.assertEqual(e.grid.grade_min, {'S':5})
        self.assertEqual(e.grid.hidden_min, {'S':5})
        self.assertEqual(e.grid.count_min, 9)
        self.assertNotIn('count', e.groups['S'])
        # Meeting the grade count alone doesn't supply two required singles.
        b = np.flatnonzero(MASK['B'] & (SHAPE == 11))[0]
        s, large = [np.flatnonzero(MASK['S'] & (SHAPE == shape))[0] for shape in (11, 12)]
        logw = np.zeros(2)
        e.grid.weight(np.array([[b]*4 + [s] + [large]*4, [b]*4 + [s]*2 + [large]*3]), logw)
        self.assertLess(logw[0], logw[1])

    def test_dashed_cell_floor_guides_without_rewriting_observed_extent(self):
        e = Evidence(dict(known={'min_cells':100}, partial=[dict(x=12,y=9,q='S')]))
        self.assertEqual(e.grid.cell_min, 108)
        self.assertEqual(e.known['min_cells'], 100)
        self.assertEqual((e.lo,e.hi), (100,120))
        large = np.flatnonzero(MASK['S'] & (SHAPE == 43))[0]
        logw = np.zeros(2)
        e.grid.weight(np.array([[large]*8 + [PAD], [large]*9]), logw)
        self.assertTrue(np.isfinite(logw).all())
        self.assertLess(logw[0], logw[1])

    def test_untrusted_or_conflicting_dashes_do_not_override_counts(self):
        first = dict(x=1,y=1,q='S')
        for state in (dict(partial=[first,dict(first,q='C')]),
                      dict(partial=[dict(first,confirmed_dashed=False)]),
                      dict(partial=[first,dict(first,x=12)],known={8205:1}),
                      dict(partial=[first],items=[dict(first,w=1,h=1)]),
                      dict(partial=[first],items=[dict(w=1,h=1,q='S')])):
            with self.subTest(state=state):
                e = Evidence(state)
                self.assertFalse(e.grid.grade_min)
                self.assertFalse(e.grid.hidden_min)
                self.assertFalse(e.grid.count_min)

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
