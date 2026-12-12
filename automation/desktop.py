"""Narrow Win32 interface for a foreground game client. No background clicks."""
import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path
from threading import Event, Thread
import time


class Desktop:
    def __init__(self):
        self.user = u = ct.WinDLL("user32", use_last_error=True)
        self.kernel = k = ct.WinDLL("kernel32", use_last_error=True)
        u.GetForegroundWindow.restype = wt.HWND
        u.FindWindowW.restype = wt.HWND
        u.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
        u.IsIconic.argtypes = u.IsWindowVisible.argtypes = [wt.HWND]
        u.GetWindowRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]
        u.GetWindowThreadProcessId.argtypes = [wt.HWND, ct.POINTER(wt.DWORD)]
        u.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ct.c_int]
        u.GetClientRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]
        u.ClientToScreen.argtypes = [wt.HWND, ct.POINTER(wt.POINT)]
        u.WindowFromPoint.argtypes = [wt.POINT]
        u.WindowFromPoint.restype = wt.HWND
        u.GetAsyncKeyState.restype = wt.SHORT
        k.OpenProcess.restype = wt.HANDLE
        k.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD)]
        k.CloseHandle.argtypes = [wt.HANDLE]
        u.SetThreadDpiAwarenessContext(ct.c_void_p(-4))
        self.abort = Event()
        Thread(target=self._stop_key, daemon=True).start()

    def _stop_key(self):
        while not self.abort.wait(.02):
            if self.user.GetAsyncKeyState(0x77) & 0x8000:  # F8
                self.abort.set()

    def foreground(self):
        return self.window(self.user.GetForegroundWindow())

    def find_game(self):
        for name in ("绝区零", "ZenlessZoneZero", "Zenless Zone Zero"):
            target = self.window(self.user.FindWindowW(None,name))
            if target:
                return target

    def window(self, hwnd):
        u, k = self.user, self.kernel
        title = ct.create_unicode_buffer(256)
        if not hwnd or not u.IsWindowVisible(hwnd) or not u.GetWindowTextW(hwnd, title, 256):
            return
        if title.value.strip() not in {"绝区零", "ZenlessZoneZero", "Zenless Zone Zero"}:
            return
        pid = wt.DWORD()
        u.GetWindowThreadProcessId(hwnd, ct.byref(pid))
        handle = k.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return
        try:
            path, size = ct.create_unicode_buffer(4096), wt.DWORD(4096)
            if not k.QueryFullProcessImageNameW(handle, 0, path, ct.byref(size)):
                return
            if Path(path.value).name.lower() != "zenlesszonezero.exe":
                return
        finally:
            k.CloseHandle(handle)
        rect, p = wt.RECT(), wt.POINT(0, 0)
        if not u.GetClientRect(hwnd, ct.byref(rect)) or not u.ClientToScreen(hwnd, ct.byref(p)):
            return
        w, h = rect.right, rect.bottom
        if w < 1280 or h < 720 or abs(w * 9 / 16 - h) > 2:
            return
        return hwnd, pid.value, (p.x, p.y, p.x+w, p.y+h)

    def capture(self, window, reader):
        from PIL import ImageGrab
        if self.abort.is_set() or self.foreground() != window:
            return {}
        with ImageGrab.grab(bbox=window[2], all_screens=True) as image:
            return reader.read(image) if self.foreground() == window else {}

    def click(self, window, action, read_at):
        if not action.automatable:
            return False
        u = self.user
        left, top, right, bottom = window[2]
        x = left + round(action.x * (right-left) / 1280)
        y = top + round((action.y-40) * (bottom-top) / 720)
        if not (left < x < right and top < y < bottom):
            return False

        def safe():
            return (not self.abort.is_set() and self.foreground() == window
                    and u.WindowFromPoint(wt.POINT(x, y)) == window[0]
                    and time.monotonic() - read_at < 1.25
                    and not any(u.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 16, 17, 18, 0x77)))

        if not safe() or not u.SetCursorPos(x, y):
            return False
        p = wt.POINT()
        if not u.GetCursorPos(ct.byref(p)) or (p.x, p.y) != (x, y) or not safe():
            return False
        try:
            u.mouse_event(2, 0, 0, 0, 0)  # left button down
        finally:
            u.mouse_event(4, 0, 0, 0, 0)
        return True
