"""Only synthetic frames, fake Win32 APIs and temporary diagnostics."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from .__main__ import collect, _recover_startup
from .desktop import Desktop, ForegroundChange, _read_client
from .session import Action
from .status import Monitor


WINDOW = (20, 88, (-1920, 0, 0, 1080))
ROLE = dict(stage='角色选择', selected='叶瞬光', confirm=True)


class Diagnostics(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'status.json'
        self.log = self.path.with_name('automation_diagnostics.jsonl')
        self.args = SimpleNamespace(play=True, record=True, games=1, max_bid=0,
                                    room='新贵场', clue_budget=0)
        self.desk, self.reader, self.writer = Mock(), Mock(), Mock()
        self.writer.return_value.export_failed = False
        self.desk.abort.is_set.return_value = self.desk.abort.wait.return_value = False
        self.desk.foreground.return_value = WINDOW
        self.desk.original_alive.return_value = True
        self.desk.user.IsIconic.return_value = False
        self.desk.click.return_value = False
        self.desk.note = '点击位置被其他窗口遮挡'

    def simulate(self, error=None, busy=False):
        monitor = Monitor(self.args.play, self.args.record, self.path)
        monitor.api = Mock()
        monitor._lock = Mock(side_effect=ValueError('busy') if busy else None)
        with patch('automation.status.Monitor', return_value=monitor), \
                patch('automation.desktop.Desktop', return_value=self.desk), \
                patch('automation.__main__.ScreenReader', return_value=self.reader, side_effect=error), \
                patch('builtins.print'):
            collect(self.args, Mock(return_value=dict(median=100000, bid_cap=0, ranking=[])), self.writer)

    def rows(self):
        return [json.loads(s) for s in self.log.read_text(encoding='utf8').splitlines()]

    def test_startup_failure_before_first_snapshot_does_not_log_exception_text(self):
        with self.assertRaises(MemoryError):
            self.simulate(MemoryError('sensitive'))
        rows = self.rows()
        self.assertEqual([r['event'] for r in rows], ['启动', '加载识别模型', '异常'])
        self.assertIn('内存不足', rows[-1]['detail'])
        self.assertNotIn('sensitive', str(rows))
        self.assertFalse(json.loads(self.path.read_bytes())['active'])
        self.writer.assert_not_called()

    def test_duplicate_launch_preserves_existing_heartbeat(self):
        self.path.write_bytes(b'busy')
        with self.assertRaises(ValueError):
            self.simulate(busy=True)
        self.assertEqual(self.path.read_bytes(), b'busy')
        self.assertIn('已有采集', self.rows()[-1]['detail'])

    def test_interrupted_role_selection_has_reason_without_match_sample(self):
        self.desk.capture.side_effect = [ROLE]*3
        self.simulate()
        self.writer.return_value.assert_not_called()
        self.assertTrue(self.reader.collect_boards)
        self.assertIn('角色选择', str(self.rows()))
        self.assertIn('已锁定游戏前台', str(self.rows()))
        self.assertEqual(self.rows()[-1]['detail'], self.desk.note)

    def test_missing_recheck_invalidates_old_frame_and_f8_ends_run(self):
        self.desk.capture.side_effect = [ROLE, ROLE, None, ROLE]
        self.desk.abort.wait.side_effect = [False, False, False, True]
        self.desk.note = '内存紧张'
        self.simulate()
        self.desk.click.assert_not_called()
        self.assertIn('暂停复核', str(self.rows()))
        self.assertIn('F8', self.rows()[-1]['detail'])

    def test_no_record_creates_neither_file(self):
        self.args.record = False
        self.desk.capture.side_effect = [ROLE]*3
        self.simulate()
        self.assertFalse(self.reader.collect_boards)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.log.exists())
        self.writer.assert_not_called()

    def test_startup_pause_revalidates_after_focus_and_geometry_change(self):
        moved = (20, 88, (10, 10, 1290, 730))
        self.desk.foreground.side_effect = [WINDOW, None, None, WINDOW, moved, moved, moved, moved]
        self.desk.capture.side_effect = [ROLE]*4
        self.simulate()
        self.reader.reset_match.assert_called_once()
        self.assertEqual([c.args[0] for c in self.desk.capture.call_args_list],
                         [WINDOW, moved, moved, moved])
        self.desk.click.assert_called_once()
        self.assertEqual(self.desk.click.call_args.args[0], moved)
        self.assertIn('暂停操作', str(self.rows()))
        self.assertIn('重新核验', str(self.rows()))

    def test_focus_lost_during_recheck_discards_pending_click(self):
        self.desk.capture.side_effect = [ROLE, ROLE, ForegroundChange(None), ROLE]
        self.desk.abort.wait.side_effect = [False]*5+[True]
        self.simulate()
        self.reader.reset_match.assert_called_once()
        self.desk.click.assert_not_called()
        self.assertIn('F8', self.rows()[-1]['detail'])

    def test_foreground_wait_times_out_and_honors_f8(self):
        self.desk.foreground.side_effect = [WINDOW, None]
        self.desk.capture.return_value = {}
        with patch('automation.__main__.time.monotonic', side_effect=[0, 0, 0, 0, 31]):
            self.simulate()
        self.assertIn('超过 30 秒', self.rows()[-1]['detail'])
        self.desk.foreground.side_effect = [WINDOW, None]
        self.desk.abort.wait.side_effect = [False, False, True]
        self.simulate()
        self.assertIn('F8', self.rows()[-1]['detail'])
        self.desk.click.assert_not_called()

    def test_pause_keeps_panel_alive_without_repeating_diagnostics(self):
        match, monitor = Mock(started=False, actions=set()), Mock()
        self.desk.foreground.return_value = None
        with patch('automation.__main__.time.monotonic', side_effect=[0, 1, 2, 3, 4, 31]), \
                patch('builtins.print'):
            _recover_startup(self.desk, WINDOW, None, self.reader, match, True, monitor)
        self.assertEqual(monitor.update.call_count, 3)
        monitor.trace.assert_called_once()

    def test_waiting_for_next_game_skips_receipt_recognition(self):
        self.args.games = 2
        first = dict(stage='线索购买', turn=1, roles=['叶瞬光'], offers=[dict(cost=3000)]*2,
                     stats=[dict(scope='Z', kind='件数', value=1)])
        end = dict(stage='结算', final_ready=True, total=2200000)
        frames = iter([first, first, end, end, end, ROLE, ROLE, ROLE, ROLE, ROLE])
        flags = []
        def read(window, reader):
            flags.append(reader.collect_boards)
            return next(frames)
        self.desk.capture.side_effect = read
        self.simulate()
        self.assertEqual(flags, [True]*4+[False]*3+[True]*3)

    def test_window_or_process_change_never_resumes(self):
        for changed, reason in [((20, 99, WINDOW[2]), 'PID'), ((42, 88, WINDOW[2]), 'HWND')]:
            self.desk.foreground.side_effect = [WINDOW, None, changed]
            self.desk.capture.return_value = ROLE
            self.simulate()
            self.assertIn(reason, self.rows()[-1]['detail'])
        self.desk.click.assert_not_called()

    def test_after_role_click_or_verified_game_focus_change_is_fatal(self):
        self.desk.foreground.side_effect = [WINDOW, WINDOW, None]
        self.desk.capture.return_value = ROLE
        self.desk.click.return_value = True
        self.simulate()
        self.assertIn('失去前台', self.rows()[-1]['detail'])
        self.desk.click.assert_called_once()
        self.desk.foreground.side_effect = [WINDOW, WINDOW, (20, 88, (0, 0, 1280, 720))]
        self.desk.capture.return_value = dict(stage='线索购买', roles=['叶瞬光'], turn=1,
                                               offers=[dict(cost=3000)]*2)
        self.simulate()
        self.assertIn('客户区位置或尺寸变化', self.rows()[-1]['detail'])
        self.reader.reset_match.assert_not_called()
        self.desk.click.assert_called_once()


class Foreground(TestCase):
    def setUp(self):
        self.desk = Desktop.__new__(Desktop)
        self.desk.abort, self.desk.user, self.desk.gdi = Mock(), Mock(), Mock()
        self.desk.abort.is_set.return_value = False
        self.desk.foreground = Mock(return_value=WINDOW)
        self.desk.original_alive = Mock(return_value=True)
        self.user, self.gdi = self.desk.user, self.desk.gdi
        self.user.GetAsyncKeyState.return_value = 0
        self.user.WindowFromPoint.return_value = WINDOW[0]
        self.user.IsIconic.return_value = False

    def test_minimized_window_is_not_a_foreground_candidate_even_if_hwnd_matches(self):
        del self.desk.foreground
        self.desk.window = Mock(return_value=WINDOW)
        self.user.GetForegroundWindow.return_value = WINDOW[0]
        self.user.IsIconic.return_value = True
        self.assertIsNone(self.desk.foreground())
        self.assertFalse(self.desk.click(WINDOW, Action('继续', 1096, 704), 0))
        self.assertIn('最小化', self.desk.note)
        self.user.SetCursorPos.assert_not_called()
        self.user.mouse_event.assert_not_called()
        self.desk.window.assert_not_called()
        self.user.IsIconic.return_value = False
        self.assertEqual(self.desk.foreground(), WINDOW)

    def test_gdi_only_reads_verified_viewport_and_releases_on_error(self):
        self.user.GetSystemMetrics.side_effect = [-1920, 0, 4480, 1440]*2
        def create(dc, info, usage, bits, section, offset):
            bits._obj.value = 1
            return 100
        self.gdi.CreateDIBSection.side_effect = create
        self.gdi.StretchBlt.side_effect = OSError('test')
        with patch('ctypes.set_last_error', create=True), self.assertRaises(OSError):
            _read_client(self.user, self.gdi, WINDOW[2], Mock())
        args = self.gdi.StretchBlt.call_args.args
        self.assertEqual(args[1:5], (0, 0, 1280, 720))
        self.assertEqual(args[6:10], (-1920, 0, 1920, 1080))
        self.assertEqual(self.gdi.SelectObject.call_count, 2)
        self.gdi.DeleteObject.assert_called_once_with(100)
        self.gdi.DeleteDC.assert_called_once()
        self.user.ReleaseDC.assert_called_once()
        with self.assertRaises(ValueError):
            _read_client(self.user, self.gdi, (-2000, 0, -80, 1080), Mock())
        self.user.GetDC.assert_called_once()

    def test_capture_retries_memory_only_and_does_not_return_stale_pixels(self):
        reader = Mock()
        self.desk._bgr, self.desk.failures = None, 0
        cv = SimpleNamespace(error=RuntimeError)
        with patch.dict(sys.modules, cv2=cv, numpy=Mock()), patch('builtins.print'), \
                patch('automation.desktop._read_client', side_effect=MemoryError):
            for _ in range(2):
                self.assertIsNone(self.desk.capture(WINDOW, reader))
                self.assertIsNone(self.desk._bgr)
            with self.assertRaises(MemoryError):
                self.desk.capture(WINDOW, reader)
        reader.read_bgr.assert_not_called()
        self.assertEqual(reader.reset_match.call_count, 2)

    def test_click_guard_reasons_and_second_foreground_check(self):
        action = Action('继续', 1096, 704)
        with patch('automation.desktop.time.monotonic', return_value=5):
            self.assertFalse(self.desk.click(WINDOW, action, 3.75))
            self.assertIn('过期', self.desk.note)
            self.user.WindowFromPoint.return_value = 999
            self.assertFalse(self.desk.click(WINDOW, action, 5))
            self.assertIn('遮挡', self.desk.note)
            self.user.WindowFromPoint.return_value = WINDOW[0]
            self.user.GetAsyncKeyState.return_value = 0x8000
            self.assertFalse(self.desk.click(WINDOW, action, 5))
            self.assertIn('F8', self.desk.note)
            self.user.GetAsyncKeyState.return_value = 0
            self.desk.foreground.side_effect = [WINDOW, None]
            def read_pos(out):
                out._obj.x, out._obj.y = self.user.SetCursorPos.call_args.args
                return True
            self.user.GetCursorPos.side_effect = read_pos
            self.assertFalse(self.desk.click(WINDOW, action, 5))
            self.assertIn('前台', self.desk.note)
        self.user.mouse_event.assert_not_called()
