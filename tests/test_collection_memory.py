"""Bounded export from append-only logs, without touching the live dataset."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from weakref import ref

from auction import collection


class ExportTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'matches.jsonl'
        self.dataset = self.path.parent/'dataset'
        self.state = dict(room=50000,agent='叶瞬光',round=1,options=[8206])
        self.result = dict(mean=1000000,median=990000,low=800000,high=1500000)

    def exported(self, name):
        return [row for _,row in collection.read_rows(self.dataset/(name+'.jsonl'))]

    def game(self, mid):
        record = collection.Collector(path=self.path)
        record(mid,self.state,self.result)
        record(mid,self.state,self.result,actual=1000000)

    def test_interleaved_games_and_damaged_lines(self):
        a = collection.Collector(path=self.path)
        b = collection.Collector(path=self.path)
        a('甲',self.state,self.result)
        other = b('乙',self.state,self.result)
        with self.path.open('ab') as f:
            f.write(b'\xff\r\n')
            f.write(json.dumps(dict(other,source='panel')).encode()+b'\r\n')
        b('乙',self.state,self.result,actual=1200000)
        collection.Collector(path=self.path)('丙',self.state,self.result)
        a('甲',dict(self.state,round=2),self.result)
        a('甲',dict(self.state,round=2),self.result,actual=1300000)
        with self.path.open('ab') as f:
            f.write(b'{"incomplete"')
        original = self.path.read_bytes()
        summary = collection.rebuild(self.path)
        self.assertEqual(self.path.read_bytes(),original)
        self.assertEqual(summary,dict(matches=3,complete=2,incomplete=1,rejected=0,
                                      samples=3,decisions=3,boards=0,damaged_lines=[3,9],
                                      profiles=[dict(room=50000,agent='叶瞬光',matches=2,samples=3)]))
        self.assertEqual(json.loads((self.dataset/'summary.json').read_bytes()),summary)
        self.assertEqual([(r['match_id'],r['events']) for r in self.exported('quality')],
                         [('甲',3),('乙',2),('丙',1)])
        for name in ('samples','decisions'):
            self.assertEqual([(r['match_id'],r['round'],r['label']['box_value'])
                              for r in self.exported(name)],
                             [('甲',1,1300000),('甲',2,1300000),('乙',1,1200000)])

    def test_previous_game_and_training_examples_released(self):
        class Marker(dict):
            pass

        for i in range(12):
            self.game(str(i))
        last = []
        classify = collection.classify

        def checked(mid, rows):
            # A nested ranking is shared by the raw, sample and decision rows.
            self.assertFalse(any(item() is not None for item in last))
            marker = Marker(id=8206)
            rows[0]['result']['ranking'] = [marker]
            last.append(ref(marker))
            return classify(mid,rows)

        with patch.object(collection,'classify',checked):
            result = collection.rebuild(self.path)
        self.assertEqual((result['samples'],result['decisions']),(12,12))
        self.assertFalse(any(item() is not None for item in last))

    def test_write_failure_keeps_previous_exports_and_removes_temps(self):
        self.game('old')
        collection.rebuild(self.path)
        previous = {p:p.read_bytes() for p in self.dataset.iterdir()}
        self.game('new')
        # Fail on the last file, after all three temporary JSONL files were written.
        with patch.object(Path,'write_text',side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                collection.rebuild(self.path)
        self.assertEqual({p:p.read_bytes() for p in self.dataset.iterdir()},previous)
        self.assertEqual(collection.rebuild(self.path)['complete'],2)

    def test_missing_log_exports_empty_files(self):
        self.assertEqual(collection.rebuild(self.path)['matches'],0)
        for name in ('quality','samples','decisions','boards'):
            self.assertEqual((self.dataset/(name+'.jsonl')).read_bytes(),b'')
