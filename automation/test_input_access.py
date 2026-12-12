"""Synthetic tokens and cursor events only. Never move the real pointer."""
import ctypes as ct
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from .__main__ import collect
from .desktop import Desktop
from .input_access import check_access
from .session import Action


WINDOW = (21, 42, (0, 0, 1280, 720))


class AccessTests(TestCase):
    def test_permission_difference_and_unknown_are_distinct(self):
        for levels,expected in [((0x2000,0x3000),False), ((0x2000,0x2000),True),
                                ((0x3000,0x3000),True), ((0x3000,0x2000),True)]:
            with patch("automation.input_access.integrity_level",side_effect=levels):
                allowed, note = check_access(WINDOW[1])
                self.assertIs(allowed,expected)
                if not expected:
                    self.assertIn("以管理员身份运行",note)
        with patch("automation.input_access.integrity_level",side_effect=PermissionError("private")):
            allowed,note = check_access(WINDOW[1])
            self.assertIsNone(allowed)
            self.assertNotIn("private",note)

    def test_precheck_does_not_authorize_a_different_game(self):
        d = Desktop.__new__(Desktop)
        d.find_game = Mock(return_value=None)
        monitor = Mock()
        with patch("automation.desktop.check_access",side_effect=[(True,"通过"),(False,"权限不符")]) as check, \
                patch("builtins.print"):
            self.assertTrue(d.check_input_access(monitor))
            check.assert_not_called()
            self.assertTrue(d.check_input_access(monitor,WINDOW))
            self.assertTrue(d.check_input_access(monitor,WINDOW))
            self.assertFalse(d.check_input_access(monitor,(20,88,WINDOW[2])))
        self.assertEqual(check.call_count,2)
        self.assertEqual(monitor.reason,"权限不符")
        self.assertEqual(d.note,monitor.reason)

    def test_check_before_model_and_only_in_play_mode(self):
        for play in (True,False):
            desk = Mock()
            desk.check_input_access.return_value = False
            args = SimpleNamespace(play=play,record=True,foreground_only=True)
            with patch("automation.desktop.Desktop",return_value=desk),patch("automation.status.Monitor"), \
                    patch("automation.__main__.run_batch") as run:
                collect(args,Mock())
            self.assertEqual(desk.check_input_access.call_count,int(play))
            self.assertEqual(run.call_count,int(not play))
            desk.enable_game_capture.assert_not_called()
            desk.click.assert_not_called()


class CursorTests(TestCase):
    def setUp(self):
        d = self.desk = Desktop.__new__(Desktop)
        d.foreground = Mock(return_value=WINDOW)
        d.abort = Mock()
        d.abort.is_set.return_value = False
        d.user = self.u = Mock()
        self.u.WindowFromPoint.return_value = WINDOW[0]
        self.u.GetAsyncKeyState.return_value = 0
        self.u.SetCursorPos.return_value = True
        def read_position(out):
            out._obj.x,out._obj.y = self.u.SetCursorPos.call_args.args
            return True
        self.u.GetCursorPos.side_effect = read_position

    def press(self):
        with patch("automation.desktop.time.monotonic",return_value=10):
            return self.desk.click(WINDOW,Action("开始匹配",1153,726,50000),10)

    def test_refused_motion_or_query_never_sends_button(self):
        for method, code in [("SetCursorPos",5),("SetCursorPos",0),("GetCursorPos",6)]:
            f = getattr(self.u,method)
            f.side_effect = None
            f.return_value = False
            with patch.object(ct,"get_last_error",create=True,return_value=code):
                self.assertFalse(self.press())
            self.assertIn(method,self.desk.note)
            self.assertIn(f"WinError {code}" if code else "未提供错误码",self.desk.note)
            self.u.mouse_event.assert_not_called()
            f.return_value = True

    def test_wrong_position_never_clicks(self):
        self.u.GetCursorPos.side_effect = None
        self.u.GetCursorPos.return_value = True
        self.assertFalse(self.press())
        self.assertIn("位置复核失败",self.desk.note)
        self.u.mouse_event.assert_not_called()

    def test_holds_briefly_and_releases_even_on_interruption(self):
        for interrupted in (False,True):
            self.u.mouse_event.reset_mock()
            self.desk.abort.wait.side_effect = KeyboardInterrupt if interrupted else None
            if interrupted:
                with self.assertRaises(KeyboardInterrupt):
                    self.press()
            else:
                self.assertTrue(self.press())
            self.desk.abort.wait.assert_called_with(.075)
            self.assertEqual([call.args[0] for call in self.u.mouse_event.call_args_list],[2,4])
