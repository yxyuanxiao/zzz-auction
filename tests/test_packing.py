import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from auction import predict
from auction.collection import Collector, read_rows
from auction.packing import CODES, complete, origins, solve
from auction.geometry import rectangles


def counts(*codes):
    return [codes.count(c) for c in CODES]


class PackingTests(unittest.TestCase):
    def test_origins_do_not_wrap(self):
        for mask in ((1<<120)-1, (1<<103)-1, ((1<<93)-1) ^ (1<<50)):
            for code, legal in zip(CODES,origins(mask)):
                expected = sum(m & -m for m in rectangles(code) if m & mask == m)
                self.assertEqual(legal,expected)

    def test_joint_failure_and_unknown(self):
        # Both orientations fit this square separately, but not together.
        square = 3 | (3<<12)
        self.assertIs(solve(square,counts(12,21))[0],False)
        self.assertIsNone(solve(square,counts(12,12),budget=0)[0])
        self.assertEqual(solve(square,counts(12,12))[0],[(12,0),(12,1)])
        self.assertEqual(solve(0,counts())[0],[])

    def test_hidden_piece_count(self):
        shapes = {CODES.index(s) for s in (11,21,22)}
        self.assertIs(complete(7,counts(),shapes,1,100)[0],False)
        self.assertEqual(len(complete(7,counts(),shapes,2,100)[0]),2)

    def test_visible_but_unlocated(self):
        fixed = [dict(x=x,y=1,w=1,h=1) for x in range(3,13)]
        pair = [dict(w=1,h=2),dict(w=2,h=1)]
        with self.assertRaisesRegex(ValueError,'完整棋盘'):
            predict(dict(known={'cells':14,8201:12},items=fixed+pair))

    def test_partial_last_row_and_empty_bottom_rows(self):
        for n in (90,96,103,118):
            r = predict(dict(known={'cells':n,8002:50000},items=[dict(x=1,y=1,w=2,h=1)]))
            layout = r['layout']
            self.assertEqual(layout['cells'],n)
            self.assertEqual(sum(t['fixed'] for t in layout['rects']),1)
            covered = [12*(y-1)+x for t in layout['rects']
                       for y in range(t['y'],t['y']+t['h'])
                       for x in range(t['x'],t['x']+t['w'])]
            self.assertEqual(sorted(covered),list(range(1,n+1)))

    def test_manual_archive_includes_ranking_and_witness(self):
        state = dict(room=50000,agent='叶瞬光',round=2,options=[8202,8002],
                     items=[dict(x=1,y=1,w=2,h=2)])
        result = predict(state,samples=512)
        self.assertTrue(result['layout'])
        self.assertGreater(result['packing']['feasible'],0)
        with TemporaryDirectory() as folder:
            path = Path(folder)/'matches.jsonl'
            collector = Collector(play=False,path=path)
            collector('test',state,result)
            _,row = next(read_rows(path))
            self.assertFalse(row['play'])
            self.assertEqual(row['result']['layout'],result['layout'])
            self.assertEqual(row['result']['ranking'],result['ranking'])
