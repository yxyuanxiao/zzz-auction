"""No native windows, live logs or real input in these integration checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from types import SimpleNamespace
import sys

import cv2
import numpy as np

from auction import predict
from auction.collection import Collector,read_rows
from .__main__ import live,collect
from .status import Monitor
from .session import Match
from .test_session import purchase,stable
from .window import BoundGame,LOW_MEMORY,client_crop


class FakeCapture:
    def __init__(self,**kw):
        self.control = Mock()
        self.control.is_finished.return_value = False

    def event(self,handler):
        setattr(self,handler.__name__,handler)
        return handler

    def start_free_threaded(self):
        return self.control

    def push(self,pixels,t):
        control = Mock()
        self.on_frame_arrived(SimpleNamespace(frame_buffer=pixels,timespan=t),control)
        return control


class BackgroundTests(TestCase):
    def make_binding(self):
        desk = Mock()
        desk.user.IsIconic.return_value = False
        desk.abort.is_set.return_value = False
        desk.find_game.return_value = desk.window.return_value = (500,701,(10,10,1290,730))
        self.backends = []
        def create(**params):
            self.backends.append(FakeCapture(**params))
            return self.backends[-1]
        modules = patch.dict(sys.modules,windows_capture=SimpleNamespace(WindowsCapture=create))
        modules.start()
        self.addCleanup(modules.stop)
        binding = BoundGame(desk)
        self.addCleanup(binding.close)
        binding.bounds = Mock(return_value=[(9,-21,1291,731)])
        self.assertEqual(binding.target(),(500,701))
        return desk,binding,self.backends[0]

    def test_crop_and_identity(self):
        self.assertEqual(client_crop((-1920,30,0,1110),(1922,1112),
                                     [(-1921,-1,1,1111)]),(1,31,1921,1111))
        self.assertIsNone(client_crop((0,0,1920,1080),(1280,720),[]))
        desk,binding,backend = self.make_binding()
        identity = (500,701)
        reader = Mock()
        reader.read_bgr.side_effect = lambda bgr: tuple(bgr[0,0,::-1])
        pixels = np.zeros((752,1282,4),np.uint8)
        pixels[31:751,1:1281] = (41,12,3,255)
        with patch('automation.window.time.monotonic',return_value=4) as clock:
            backend.push(pixels,1)
            self.assertEqual(binding.capture(identity,reader),(3,12,41))
            self.assertIsNone(binding.capture(identity,reader))
            backend.push(pixels,2)
            clock.return_value = 7
            self.assertIsNone(binding.capture(identity,reader))
            backend.push(pixels,3)
            desk.user.IsIconic.return_value = True
            self.assertIsNone(binding.capture(identity,reader))
            desk.user.IsIconic.return_value = False
            backend.push(pixels,4)
            desk.window.return_value = (500,999,(10,10,1290,730))
            self.assertIsNone(binding.capture(identity,reader))
        reader.read_bgr.assert_called_once()
        desk.foreground.assert_not_called()
        desk.capture.assert_not_called()

    def test_bounded_1440p_buffers_and_dropped_frame_recovery(self):
        desk,binding,backend = self.make_binding()
        desk.window.return_value = (500,701,(0,0,2560,1440))
        reader = Mock()
        reader.read_bgr.side_effect = lambda bgr: tuple(bgr[0,0])
        identity = binding.identity
        self.assertIsNone(binding.capture(identity,reader))  # refresh geometry
        pixels = np.zeros((1440,2560,4),np.uint8)
        with patch('automation.window.time.monotonic',return_value=4) as clock,patch('builtins.print'):
            backend.push(pixels,1)
            scaled = binding._scaled
            self.assertEqual(scaled.shape,(720,1280,4))
            self.assertFalse(np.shares_memory(pixels,scaled))
            pixels[:2,:2] = (9,8,7,255)
            self.assertEqual(binding.capture(identity,reader),(0,0,0))
            bgr = binding._bgr
            backend.push(pixels,2)
            self.assertEqual(binding.capture(identity,reader),(9,8,7))
            self.assertIs(scaled,binding._scaled)
            self.assertIs(bgr,binding._bgr)
            backend.push(pixels,3)
            with patch.object(cv2,'resize',side_effect=MemoryError('14.1 MiB')):
                backend.push(pixels,4).stop.assert_not_called()
            self.assertEqual(binding.note,LOW_MEMORY)
            self.assertIsNone(binding.latest)
            self.assertIsNone(binding._scaled)
            backend.push(pixels,5)
            self.assertIsNone(binding.capture(identity,reader))
            clock.return_value = 6
            backend.push(pixels,6)
            self.assertEqual(binding.capture(identity,reader),(9,8,7))
            self.assertEqual(binding.note,'')
            backend.push(pixels,7)
            reader.read_bgr.side_effect = MemoryError()
            self.assertIsNone(binding.capture(identity,reader))
            self.assertEqual(binding.note,LOW_MEMORY)
            reader.reset_match.assert_called_once()

    def test_native_thread_error_reconnects_once_and_ignores_late_callbacks(self):
        desk,binding,old = self.make_binding()
        old.control.stop.side_effect = Exception('Failed to stop the capture thread: _ArrayMemoryError')
        pixels = np.zeros((720,1280,4),np.uint8)
        with patch('automation.window.time.monotonic',return_value=4),patch('builtins.print') as log:
            old.push(pixels,1)
            binding.capture(binding.identity,Mock())
            old.control.is_finished.return_value = True
            self.assertIsNone(binding.target())
            self.assertTrue(binding.reconnect((500,701)))
            old.control.stop.assert_called_once()
            self.assertIn('_ArrayMemoryError',str(log.call_args))
            old.on_closed()
            old.push(pixels,2).stop.assert_called_once()
            self.assertIsNone(binding.latest)
            self.assertEqual(binding.target(),(500,701))
            new = self.backends[-1]
            new.push(pixels,1)
            self.assertIsNotNone(binding.latest)
            new.control.stop.side_effect = old.control.stop.side_effect
            binding.detach()
            binding.close()
            new.control.stop.assert_called_once()
            self.assertIsNone(binding.identity)
            self.assertIsNone(binding.control)
            self.assertIsNone(binding._scaled)

    def test_reconnect_refuses_changed_pid(self):
        desk,binding,old = self.make_binding()
        old.push(np.zeros((720,1280,4),np.uint8),1)
        binding.capture(binding.identity,Mock())
        desk.window.return_value = (500,722,(0,0,1280,720))
        self.assertFalse(binding.reconnect((500,701)))
        self.assertEqual(len(self.backends),1)
        self.assertIsNone(binding.identity)

    def test_same_match_survives_capture_worker_failure(self):
        desk,binding,old = self.make_binding()
        old.control.stop.side_effect = Exception('Failed to stop the capture thread: _ArrayMemoryError')
        pixels = np.zeros((720,1280,4),np.uint8)
        reader,writer = Mock(),Mock()
        end = dict(stage='结算',final_ready=True,total=2200000)
        reader.read_bgr.side_effect = [purchase(),purchase(),end,end,end]
        # A receipt observed on either side of the outage must not count as
        # two consecutive frames. Force two more reads after rebinding.
        def tick(delay):
            i = desk.abort.wait.call_count
            if i==4:
                old.control.is_finished.return_value = True
            elif i<=6:
                self.backends[-1].push(pixels,i)
            return i>6
        desk.abort.wait.side_effect = tick
        match = Match(lambda _:dict(median=2000000,bid_cap=0,ranking=[]),writer)
        with patch('builtins.print'),patch('automation.window.time.monotonic',return_value=4):
            live(reader,match,False,desk=desk,binding=binding,continuous=True)
        self.assertTrue(match.settled)
        self.assertEqual(len(self.backends),2)
        self.assertEqual(reader.read_bgr.call_count,5)
        reader.reset_match.assert_called_once()
        self.assertEqual([c.kwargs['event'] for c in writer.call_args_list],['snapshot','settlement'])
        self.assertEqual({c.args[0] for c in writer.call_args_list},{match.match_id})
        desk.click.assert_not_called()

    def test_only_bind_for_read_only(self):
        for play in (False,True):
            with patch('automation.desktop.Desktop'),patch('automation.status.Monitor'), \
                    patch('automation.window.BoundGame') as backend, \
                    patch('automation.__main__.run_batch') as batch:
                collect(SimpleNamespace(play=play,record=True),Mock())
                self.assertEqual(backend.call_count,int(not play))
                self.assertEqual(backend.return_value.close.call_count,int(not play))
                self.assertIs(batch.call_args.args[4],None if play else backend.return_value)
        with self.assertRaises(ValueError):
            live(Mock(),Mock(),True,desk=Mock(),binding=Mock())

    def test_background_two_frames_then_settlement(self):
        with TemporaryDirectory() as folder,patch('builtins.print'):
            path = Path(folder)/'matches.jsonl'
            desk,binding = Mock(),Mock()
            desk.abort.wait.return_value = False
            binding.target.return_value = (110,112)
            binding.note = ''
            end = dict(stage='结算',final_ready=True,total=2200000)
            binding.capture.side_effect = [purchase(),None,purchase(),end,end]
            writer = Collector(False,path)
            match = Match(lambda state:predict(state,samples=256),writer)
            monitor = Monitor(False,True,Path(folder)/'status.json')
            live(Mock(),match,False,desk=desk,binding=binding,monitor=monitor)
            desk.foreground.assert_not_called()
            desk.click.assert_not_called()
            self.assertTrue(match.settled)
            writer.close()
            rows = [row for _,row in read_rows(path)]
            self.assertEqual([row['event'] for row in rows],['snapshot','settlement'])
            self.assertFalse(rows[0]['play'])
            self.assertEqual(len(rows[0]['result']['ranking']),3)
            self.assertEqual(json.loads((path.parent/'dataset/summary.json').read_bytes())['complete'],1)
            self.assertIn('配对',json.loads(monitor.path.read_bytes())['status'])

    def test_verified_receipt_carries_to_next_round(self):
        m = Match(lambda state:predict(state,samples=256),Mock())
        first = purchase()
        first['offers'][0]['id'] = 3004
        stable(m,first)
        self.assertNotIn('revealed_ids',m.state)
        stable(m,dict(first,revealed_ids=[3004]))
        next_turn = purchase(2)
        for offer, key in zip(next_turn['offers'],(8205,8104,8304)):
            offer['id'] = key
        stable(m,dict(next_turn,unobscured=True))
        self.assertEqual(m.state['revealed_ids'],[3004])
        self.assertEqual(m.state['complete_grades'],['S'])
        rows = {r['id']:r for r in m.result['ranking']}
        self.assertTrue(rows[8104]['redundant'])
        self.assertIn('6 格',rows[8104]['reason'])
        self.assertTrue(rows[8205]['redundant'])
        self.assertFalse(rows[8304]['redundant'])

    def test_purchase_never_uses_redundant_even_with_bad_score(self):
        result = dict(median=2200000,bid_cap=1000000,
                      ranking=[dict(id=8002,cost=3000,score=1000000,redundant=True)])
        m = Match(lambda _:result,Mock())
        self.assertIsNone(stable(m,purchase()))
