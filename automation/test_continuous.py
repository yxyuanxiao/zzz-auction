"""Exercise an unlimited run without a real keyboard, game, or data library."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch
import sys

from auction.collection import Collector,read_rows
from .__main__ import main,run_batch
from .test_session import purchase


class ContinuousCapture(TestCase):
    def test_zero_in_console_and_launcher(self):
        import start_collect
        with patch('builtins.input',side_effect=['1','2','1','0']),patch('builtins.print'), \
                patch('start_collect.collect') as run:
            start_collect.main()
            self.assertEqual(run.call_args.args[0].games,0)
        for n in ('0','5','-1'):
            with patch.object(sys,'argv',['automation','--games',n]),patch.object(sys,'platform','win32'), \
                    patch('automation.__main__.collect') as run,redirect_stderr(StringIO()):
                if n=='-1':
                    with self.assertRaises(SystemExit):
                        main()
                else:
                    main()
                    self.assertEqual(run.call_args.args[0].games,int(n))

    def run_series(self,frames):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/'matches.jsonl'
        def create(play):
            return Collector(play=play,path=path)
        desk,binding,monitor = Mock(),Mock(),Mock()
        desk.abort.is_set.return_value = False
        def wait(delay):
            if frames:
                return False
            desk.abort.is_set.return_value = True
            return True
        desk.abort.wait.side_effect = wait
        binding.identity = binding.target.return_value = (110,112)
        binding.note = ''
        binding.capture.side_effect = lambda *_:frames.pop(0)
        args = SimpleNamespace(games=0,play=False,record=True,room='新贵场',clue_budget=12000,max_bid=None)
        predict = Mock(return_value=dict(mean=2600000,median=2500000,low=1000000,high=4000000,
                                         bid_cap=1750000,warnings=[],ranking=[]))
        # Simulate a break of several hours between every observation.
        with patch('automation.__main__.time.monotonic',side_effect=range(0,10**7,10000)), \
                patch('automation.__main__.ScreenReader') as reader,patch('builtins.print'):
            run_batch(args,predict,create,desk,binding,monitor)
        reader.assert_called_once_with()
        self.resets = reader.return_value.reset_match.call_count
        desk.click.assert_not_called()
        desk.foreground.assert_not_called()
        self.assertTrue(desk.abort.is_set())
        return ([r for _,r in read_rows(path)],
                json.loads((path.parent/'dataset/summary.json').read_bytes()))

    def test_three_settlements_with_long_breaks_and_f8_between_games(self):
        end = dict(stage='结算',final_ready=True,total=2200000)
        lobby = dict(stage='选场')
        game = [purchase(),purchase(),end,end]
        rows,summary = self.run_series((game+[end,lobby,lobby])*2+game+[end,end])
        self.assertEqual(summary['complete'],3)
        self.assertEqual(self.resets,2)
        self.assertEqual(len({r['match_id'] for r in rows}),3)
        self.assertEqual([r['seq'] for r in rows],[0,1]*3)

    def test_f8_during_play_saves_incomplete_only(self):
        rows,summary = self.run_series([purchase(),purchase()])
        self.assertEqual([r['event'] for r in rows],['snapshot','stop'])
        self.assertIn('F8',rows[-1]['reason'])
        self.assertEqual((summary['incomplete'],summary['samples']),(1,0))

    def test_unpaired_game_never_inherits_next_receipt(self):
        end = dict(stage='结算',final_ready=True,total=2200000)
        lobby = dict(stage='选场')
        rows,summary = self.run_series([purchase(),purchase()]+[lobby]*4+[purchase(),purchase(),end,end])
        self.assertEqual([r['event'] for r in rows],['snapshot','stop','snapshot','settlement'])
        self.assertEqual((summary['incomplete'],summary['complete']),(1,1))
        self.assertNotEqual(rows[0]['match_id'],rows[-1]['match_id'])
