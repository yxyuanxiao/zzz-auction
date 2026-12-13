"""Narrow Win32 interface for a foreground game client. No background clicks."""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
from pathlib import Path
import struct
from threading import Event, Thread
import time

from .window import BoundGame, LOW_MEMORY, READER_SIZE, reader_crop
from .input_access import check_access


@dataclass(frozen=True)
class ForegroundChange:
    """A capture invalidated by a change before or during the read."""
    current: tuple | None


def window_change(desk, window, current):
    """Only the original process and HWND can ever resume during startup."""
    if current:
        if current[1] != window[1]:
            return "游戏进程 PID 已改变", False
        if current[0] != window[0]:
            return "游戏窗口句柄 HWND 已改变", False
        return "游戏客户区位置或尺寸变化", True
    if not desk.original_alive(window):
        return "原游戏窗口已关闭或所属进程已改变", False
    if desk.user.IsIconic(window[0]):
        return "游戏窗口已最小化，失去前台", True
    if desk.user.GetForegroundWindow() == window[0]:
        return "游戏前台窗口暂未通过客户区或身份校验", True
    return "游戏失去前台", True


def _graphics(user):
    """Pointer-sized handles are required on 64-bit Windows."""
    gdi = ct.WinDLL("gdi32", use_last_error=True)
    user.GetDC.argtypes, user.GetDC.restype = [wt.HWND], wt.HDC
    user.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
    gdi.CreateCompatibleDC.argtypes, gdi.CreateCompatibleDC.restype = [wt.HDC], wt.HDC
    gdi.CreateDIBSection.argtypes = [wt.HDC, wt.LPVOID, wt.UINT, ct.POINTER(wt.LPVOID),
                                     wt.HANDLE, wt.DWORD]
    gdi.CreateDIBSection.restype = wt.HBITMAP
    gdi.SelectObject.argtypes, gdi.SelectObject.restype = [wt.HDC, wt.HGDIOBJ], wt.HGDIOBJ
    gdi.SetStretchBltMode.argtypes = [wt.HDC, ct.c_int]
    gdi.SetBrushOrgEx.argtypes = [wt.HDC, ct.c_int, ct.c_int, ct.POINTER(wt.POINT)]
    gdi.StretchBlt.argtypes = [wt.HDC, *([ct.c_int]*4), wt.HDC, *([ct.c_int]*4), wt.DWORD]
    gdi.DeleteObject.argtypes, gdi.DeleteDC.argtypes = [wt.HGDIOBJ], [wt.HDC]
    return gdi


def _read_client(user, gdi, area, dst):
    """Scale only the game viewport. Never allocate a virtual-desktop bitmap."""
    x, y, x2, y2 = reader_crop(area)
    left, top, width, height = (user.GetSystemMetrics(i) for i in range(76, 80))
    if not (left <= x < x2 <= left+width and top <= y < y2 <= top+height):
        raise ValueError("游戏客户区超出屏幕，请完整显示游戏窗口")
    w, h = READER_SIZE
    # Top-down 24-bit BI_RGB is BGR, with no row padding at 1280 pixels.
    info = struct.pack("<IiiHH24x", 40, w, -h, 1, 24)
    bits = wt.LPVOID()
    target = bitmap = old = None
    ct.set_last_error(0)
    source = user.GetDC(None)
    try:
        if source:
            target = gdi.CreateCompatibleDC(source)
        if target:
            bitmap = gdi.CreateDIBSection(source, info, 0, ct.byref(bits), None, 0)
        if bitmap and bits.value:
            old = gdi.SelectObject(target, bitmap)
        if not (old and gdi.SetStretchBltMode(target, 4)  # HALFTONE
                and gdi.SetBrushOrgEx(target, 0, 0, None)
                and gdi.StretchBlt(target, 0, 0, w, h, source, x, y, x2-x, y2-y, 0x00CC0020)
                and gdi.GdiFlush()):
            raise ct.WinError(ct.get_last_error())
        if dst.nbytes != w*h*3 or not dst.flags.c_contiguous:
            raise ValueError("前台读屏缓冲区尺寸不匹配")
        ct.memmove(dst.ctypes.data, bits, dst.nbytes)
    finally:
        if old:
            gdi.SelectObject(target, old)
        if bitmap:
            gdi.DeleteObject(bitmap)
        if target:
            gdi.DeleteDC(target)
        if source:
            user.ReleaseDC(None, source)


class Desktop:
    _game_capture = None
    _access_identity = None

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
        u.SetCursorPos.argtypes, u.SetCursorPos.restype = [ct.c_int,ct.c_int], wt.BOOL
        u.GetCursorPos.argtypes, u.GetCursorPos.restype = [ct.POINTER(wt.POINT)], wt.BOOL
        u.mouse_event.argtypes = [wt.DWORD,wt.DWORD,wt.DWORD,wt.DWORD,ct.c_size_t]
        u.mouse_event.restype = None
        k.OpenProcess.restype = wt.HANDLE
        k.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD)]
        k.CloseHandle.argtypes = [wt.HANDLE]
        u.SetThreadDpiAwarenessContext(ct.c_void_p(-4))
        self.gdi = self._bgr = None
        self.note = ""
        self.failures = 0
        self.abort = Event()
        Thread(target=self._stop_key, daemon=True).start()

    def _stop_key(self):
        while not self.abort.wait(.02):
            if self.user.GetAsyncKeyState(0x77) & 0x8000:  # F8
                self.abort.set()

    def foreground(self):
        hwnd = self.user.GetForegroundWindow()
        if hwnd and not self.user.IsIconic(hwnd):
            return self.window(hwnd)

    def check_input_access(self, monitor, window=None):
        """Check a verified game before loading OCR and again for a new target."""
        target = window or self.find_game()
        if not target or target[:2]==self._access_identity:
            return True
        allowed, info = check_access(target[1])
        print(info,flush=True)
        if monitor:
            monitor.trace("输入权限",info)
        if allowed is False:
            self.note = info
            if monitor:
                monitor.reason = info
            return False
        self._access_identity = target[:2]
        return True

    def enable_game_capture(self, report=None):
        """Use unobscured game pixels. Foreground and click guards still apply."""
        self.close_capture()
        self._game_capture = BoundGame(self)
        self._game_identity = None
        self._capture_report = report

    def _capture_notice(self, text, fallback=False):
        if self._capture_report:
            self._capture_report(text, fallback)
        else:
            print(text, flush=True)

    def close_capture(self):
        stream, self._game_capture = self._game_capture, None
        if stream is not None:
            stream.close()

    def _bind_foreground(self, window):
        # Never enumerate windows to acquire or replace the foreground target.
        if self._game_identity and window[:2] != self._game_identity:
            raise RuntimeError("原游戏窗口或进程已改变，拒绝切换采集目标")
        stream = self._game_capture
        if stream.identity is not None:
            return
        try:
            stream.bind(window, minimum_update_interval=80)
        except Exception as exc:
            stream.detach()
            if self._game_identity or isinstance(exc, MemoryError):
                raise
            if 'memory' in str(exc).lower() or getattr(exc, 'winerror', None) in (8, 14, 1455):
                raise MemoryError from exc
            # Initial startup on systems without Windows Graphics Capture.
            # Do not switch sources after an auction has been observed.
            self.close_capture()
            self._capture_notice(f"游戏窗口采集启动失败（{type(exc).__name__}），改用前台截图，请移开置顶窗口",
                                 fallback=True)
            return
        self._game_identity = window[:2]
        self._capture_notice("已绑定游戏原画面 · 仍须保持游戏前台，请勿遮挡点击位置")

    def _fresh_game_frame(self, window, reader):
        stream = self._game_capture
        # Discard even a very recent cached frame. A third read before a
        # payment must not reuse an image captured during the calculation.
        after = time.monotonic()
        while not self.abort.is_set():
            current = self.foreground()
            if current != window:
                return ForegroundChange(current)
            if stream.closed or stream.control.is_finished():
                stream.detach()
                reader.reset_match()
                self.note = "游戏画面采集中断，等待原窗口重连"
                return None
            if time.monotonic() - after >= .4:
                self.note = "等待原游戏窗口更新画面"
                return None
            frame = stream.capture(window[:2], reader, newer_than=after)
            if frame is not None:
                return frame
            if stream.note == LOW_MEMORY and time.monotonic() < stream.retry_at:
                self.note = stream.note
                return None
            if self.abort.wait(.02):
                break
        return {}

    def original_alive(self, window):
        pid = wt.DWORD()
        return bool(self.user.GetWindowThreadProcessId(window[0], ct.byref(pid))
                    and pid.value == window[1])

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
        import cv2
        import numpy as np
        if self.abort.is_set():
            return {}
        current = self.foreground()
        if current != window:
            return ForegroundChange(current)
        try:
            if self._game_capture is not None:
                self._bind_foreground(window)
                if self.abort.is_set():
                    return {}
                current = self.foreground()
                if current != window:
                    return ForegroundChange(current)
            if self._game_capture is not None:
                frame = self._fresh_game_frame(window, reader)
                if frame is None or isinstance(frame, ForegroundChange):
                    return frame
            else:
                if self.gdi is None:
                    self.gdi = _graphics(self.user)
                if self._bgr is None:
                    self._bgr = np.empty((*reversed(READER_SIZE), 3), np.uint8)
                _read_client(self.user, self.gdi, window[2], self._bgr)
                if self.abort.is_set():
                    return {}
                current = self.foreground()
                if current != window:
                    return ForegroundChange(current)
                frame = reader.read_bgr(self._bgr)
        except (MemoryError, cv2.error, OSError) as exc:
            if isinstance(exc, cv2.error) and exc.code != -4:
                raise
            if isinstance(exc, OSError) and getattr(exc, "winerror", None) not in (8, 14, 1455):
                raise
            self._bgr = None
            self.failures += 1
            if self.failures >= 3:
                raise
            reader.reset_match()
            self.note = LOW_MEMORY
            print(self.note, flush=True)
            self.abort.wait(1)
            return None
        self.failures, self.note = 0, ""
        if self.abort.is_set():
            return {}
        current = self.foreground()
        return frame if current == window else ForegroundChange(current)

    def click(self, window, action, read_at):
        if not action.automatable:
            return False
        self.note = ""
        u = self.user
        left, top, right, bottom = window[2]
        x = left + round(action.x * (right-left) / 1280)
        y = top + round((action.y-40) * (bottom-top) / 720)
        if not (left < x < right and top < y < bottom):
            self.note = "点击位置超出游戏客户区"
            return False
        max_age = .6 if action.name in ("线索竞价", "最低出价", "关闭撞价提示") else 1.25

        def safe():
            if self.abort.is_set() or u.GetAsyncKeyState(0x77) & 0x8000:
                self.abort.set()
                self.note = "F8 已停止"
            elif (current := self.foreground()) != window:
                self.note = "点击前" + window_change(self, window, current)[0]
            elif u.WindowFromPoint(wt.POINT(x, y)) != window[0]:
                self.note = "点击位置被其他窗口遮挡"
            elif time.monotonic() >= read_at + max_age:
                self.note = f"点击前复核超过 {max_age} 秒，画面已过期"
            elif any(u.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 16, 17, 18)):
                self.note = "鼠标按键或 Shift、Ctrl、Alt 正被按住"
            elif self.abort.is_set() or u.GetAsyncKeyState(0x77) & 0x8000:
                self.abort.set()
                self.note = "F8 已停止"
            else:
                return True
            return False

        if not safe():
            return False
        if hasattr(ct,"set_last_error"):
            ct.set_last_error(0)
        if not u.SetCursorPos(x, y):
            error = ct.get_last_error() if hasattr(ct,"get_last_error") else 0
            self.note = _cursor_error("系统拒绝移动鼠标", "SetCursorPos", error)
            return False
        p = wt.POINT()
        if hasattr(ct,"set_last_error"):
            ct.set_last_error(0)
        if not u.GetCursorPos(ct.byref(p)):
            error = ct.get_last_error() if hasattr(ct,"get_last_error") else 0
            self.note = _cursor_error("无法读取鼠标位置", "GetCursorPos", error)
            return False
        if (p.x, p.y) != (x, y):
            self.note = "鼠标位置复核失败，可能被移动或限制"
            return False
        if not safe():
            return False
        try:
            u.mouse_event(2, 0, 0, 0, 0)  # left button down
            # Let the game poll the down state on a render tick. Always
            # release immediately if F8 interrupts the short hold.
            self.abort.wait(.075)
        finally:
            u.mouse_event(4, 0, 0, 0, 0)
        return True


def _cursor_error(message, function, error):
    code = f"WinError {error}" if error else "系统未提供错误码"
    hint = ("请检查脚本与游戏的运行权限" if error==5 else
            "请确认桌面已解锁，游戏为前台窗口且无系统弹窗")
    return f"{message}（{function} · {code}），未点击。{hint}"
