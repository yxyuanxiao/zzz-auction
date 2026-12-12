"""Synthetic WGC frames and fake foreground handles only. No desktop access."""
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from .desktop import Desktop, ForegroundChange
from .test_binding import FakeCapture
from .window import LOW_MEMORY


WINDOW = (300, 45, (20, 30, 1300, 750))


class ForegroundStreamTests(TestCase):
    def setUp(self):
        self.now = 10.
        self.pending = None
        self.pixels = np.zeros((720,1280,4),np.uint8)
        self.reader = Mock()
        self.reader.read_bgr.side_effect = lambda im: {"pixel":int(im[0,0,0])}
        self.backend = FakeCapture()
        self.make_capture = Mock(return_value=self.backend)
        module = SimpleNamespace(WindowsCapture=self.make_capture)
        for override in (patch.dict(sys.modules,windows_capture=module),
                         patch("automation.window.time.monotonic",side_effect=lambda: self.now),
                         patch("builtins.print")):
            override.start()
            self.addCleanup(override.stop)
        self.gdi = Mock()
        blocker = patch("automation.desktop._read_client",self.gdi)
        blocker.start()
        self.addCleanup(blocker.stop)
        d = self.desk = Desktop.__new__(Desktop)
        d.abort,d.user,d.gdi = Mock(),Mock(),Mock()
        d.failures,d._bgr,d.note = 0,None,""
        d.abort.is_set.return_value = False
        d.abort.wait.side_effect = self.tick
        d.user.GetForegroundWindow.return_value = WINDOW[0]
        d.user.IsIconic.return_value = False
        d.user.GetAsyncKeyState.return_value = 0
        d.user.WindowFromPoint.return_value = WINDOW[0]
        d.window = Mock(return_value=WINDOW)
        d.find_game = Mock(side_effect=AssertionError("must not enumerate other windows"))
        d.enable_game_capture()
        self.addCleanup(d.close_capture)
        d._game_capture.bounds = Mock(return_value=[])

    def tick(self, delay):
        self.now += delay
        if self.pending is not None:
            cb,self.pending = self.pending,None
            cb()
        return self.desk.abort.is_set()

    def push(self, value, ts):
        self.pixels[0,0,0] = value
        self.backend.push(self.pixels,ts)

    def capture(self):
        return self.desk.capture(WINDOW,self.reader)

    def test_requires_new_callback_after_every_read_even_during_recheck(self):
        self.pending = lambda: self.push(11,1)
        self.assertEqual(self.capture(),{"pixel":11})
        self.make_capture.assert_called_once_with(window_hwnd=WINDOW[0],cursor_capture=False,
                                                  minimum_update_interval=80)
        self.push(22,2)  # Arrived before the next confirmation request.
        self.now += .001
        self.pending = lambda: self.push(33,3)
        self.assertEqual(self.capture(),{"pixel":33})
        self.pending = lambda: self.push(44,3)  # A repeated native timespan.
        self.assertIsNone(self.capture())
        self.assertIn("等待",self.desk.note)
        self.assertEqual(self.reader.read_bgr.call_count,2)
        self.gdi.assert_not_called()
        self.desk.close_capture()
        self.desk.close_capture()
        self.backend.control.stop.assert_called_once()

    def test_minimized_focus_loss_and_abort_during_wait(self):
        self.desk.user.IsIconic.return_value = True
        self.assertEqual(self.capture(),ForegroundChange(None))
        self.make_capture.assert_not_called()
        self.desk.user.IsIconic.return_value = False
        def changed():
            self.push(10,1)
            self.desk.user.IsIconic.return_value = True
        self.pending = changed
        self.assertEqual(self.capture(),ForegroundChange(None))
        self.desk.user.IsIconic.return_value = False
        self.pending = lambda: setattr(self.desk.abort.is_set,"return_value",True)
        self.assertEqual(self.capture(),{})
        self.reader.read_bgr.assert_not_called()
        self.gdi.assert_not_called()

    def test_recheck_after_ocr_and_refuse_new_identity(self):
        moved = (*WINDOW[:2], (40,40,1320,760))
        def move(im):
            self.desk.window.return_value = moved
            return {"stage":"线索购买"}
        self.reader.read_bgr.side_effect = move
        self.pending = lambda: self.push(10,1)
        self.assertEqual(self.capture(),ForegroundChange(moved))
        replaced = (WINDOW[0],77,WINDOW[2])
        self.desk.window.return_value = replaced
        with self.assertRaisesRegex(RuntimeError,"拒绝切换"):
            self.desk.capture(replaced,self.reader)
        self.make_capture.assert_called_once()
        self.gdi.assert_not_called()

    def test_interrupted_stream_never_silently_switches_to_desktop(self):
        self.pending = lambda: self.push(8,1)
        self.assertEqual(self.capture(),{"pixel":8})
        self.backend.control.is_finished.return_value = True
        self.assertIsNone(self.capture())
        self.reader.reset_match.assert_called_once()
        self.backend.control.stop.assert_called_once()
        self.make_capture.side_effect = RuntimeError("lost stream")
        with self.assertRaisesRegex(RuntimeError,"lost stream"):
            self.capture()
        self.gdi.assert_not_called()

    def test_only_initial_unsupported_wgc_can_use_gdi(self):
        self.make_capture.side_effect = ImportError()
        self.gdi.side_effect = lambda user,gdi,area,dst: dst.fill(5)
        self.assertEqual(self.capture(),{"pixel":5})
        self.gdi.assert_called_once()
        self.assertIsNone(self.desk._game_capture)

    def test_low_memory_drops_frame_then_requires_new_one_after_cooldown(self):
        self.pending = lambda: self.push(1,1)
        self.reader.read_bgr.side_effect = MemoryError
        self.assertIsNone(self.capture())
        self.assertEqual(self.desk.note,LOW_MEMORY)
        self.reader.reset_match.assert_called_once()
        self.now += 1.5
        self.push(2,2)
        self.pending = lambda: self.push(3,3)
        self.reader.read_bgr.side_effect = lambda im: int(im[0,0,0])
        self.assertEqual(self.capture(),3)
        self.gdi.assert_not_called()

    def test_occluded_click_and_strict_public_price_timeout(self):
        action = SimpleNamespace(name="线索竞价",x=1100,y=315,automatable=True)
        self.assertFalse(self.desk.click(WINDOW,action,self.now-.6))
        self.assertIn("0.6 秒",self.desk.note)
        self.desk.user.WindowFromPoint.return_value = 901
        self.assertFalse(self.desk.click(WINDOW,action,self.now))
        self.assertIn("遮挡",self.desk.note)
        self.desk.user.SetCursorPos.assert_not_called()
        self.desk.user.mouse_event.assert_not_called()
