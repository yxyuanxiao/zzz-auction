"""Read-only Windows Graphics Capture. No desktop capture or input fallback."""
import ctypes as ct
from ctypes import wintypes as wt
from threading import Lock
import time

READER_SIZE = (1280,720)
LOW_MEMORY = '内存紧张，暂停读屏并自动重试'


def client_crop(client, size, bounds):
    left,top,right,bottom = client
    width,height = right-left,bottom-top
    if (width,height)==size:
        return (0,0,width,height)
    for x,y,x2,y2 in bounds:
        if (x2-x,y2-y)==size and x<=left<right<=x2 and y<=top<bottom<=y2:
            return left-x,top-y,right-x,bottom-y
    return None


def reader_crop(area):
    """Match the centered 16:9 viewport used by the pinned OCR reader."""
    left,top,right,bottom = area
    w,h = right-left,bottom-top
    aw,ah = min(w,round(h*16/9)),min(h,round(w*9/16))
    x,y = left+(w-aw)//2,top+(h-ah)//2
    return x,y,x+aw,y+ah


class BoundGame:
    """Bind once by HWND and PID. Consume each arriving frame at most once."""
    def __init__(self, desk):
        self.desk = desk
        self.abort = desk.abort
        self.lock = Lock()
        self._reset()

    def _reset(self):
        self.identity = self.control = self.latest = self.last_ts = None
        self._token = self._geometry = self._scaled = self._bgr = None
        self.retry_at = 0.
        self.closed = False
        self.note = '等待游戏窗口'
        self.last_frame = 0.

    def bind(self, target, *, minimum_update_interval=160):
        from windows_capture import WindowsCapture
        import cv2
        self.identity = target[:2]
        self._geometry = (target[2],tuple(self.bounds(target[0])))
        token = self._token = object()
        capture = WindowsCapture(window_hwnd=target[0],cursor_capture=False,
                                 minimum_update_interval=minimum_update_interval)

        @capture.event
        def on_frame_arrived(frame, capture_control):
            # An earlier callback delayed by the consumer's lock must not count
            # as a fresh confirmation of a foreground action.
            now = time.monotonic()
            with self.lock:
                if token is not self._token or self.closed or self.abort.is_set():
                    capture_control.stop()
                    return
                if now < self.retry_at or (self.last_ts is not None and frame.timespan <= self.last_ts):
                    return
                self.last_ts = frame.timespan
                # WGC owns this mapped surface. Downsample while it is valid,
                # using only geometry verified on the DPI-aware main thread.
                pixels = frame.frame_buffer
                h,w = pixels.shape[:2]
                client,bounds = self._geometry
                area = client_crop(client,(w,h),bounds)
                self.latest = None
                if not area:
                    self.note = '等待游戏客户区尺寸稳定'
                    return
                x,y,x2,y2 = reader_crop(area)
                try:
                    self._scaled = cv2.resize(pixels[y:y2,x:x2],READER_SIZE,
                                              dst=self._scaled,interpolation=cv2.INTER_AREA)
                    self.latest = (now,(w,h),area)
                except (MemoryError,cv2.error) as exc:
                    if isinstance(exc,cv2.error) and exc.code != -4:
                        raise
                    self._pause()

        @capture.event
        def on_closed():
            with self.lock:
                if token is self._token:
                    self.closed = True

        self.control = capture.start_free_threaded()
        self.note = '已绑定游戏，等待新画面'

    def target(self):
        if self.identity is None:
            if time.monotonic() < self.retry_at:
                return None
            found = self.desk.find_game()
            if found:
                try:
                    self.bind(found)
                except Exception as exc:
                    self.detach()
                    if not isinstance(exc,MemoryError) and 'memory' not in str(exc).lower():
                        raise
                    self._pause()
                    return None
        if self.identity and not self.closed and not self.control.is_finished():
            return self.identity
        if self.identity:
            self.note = '游戏窗口已关闭或捕获中断'
        return None

    def reconnect(self, identity):
        """Retry a short capture failure only on the very same live game."""
        if (self.identity != identity or self.abort.is_set() or not self.last_frame
                or time.monotonic()-self.last_frame > 5):
            return False
        self.detach()
        target = self.desk.window(identity[0])
        if not target or target[:2]!=identity or self.abort.is_set():
            return False
        try:
            self.bind(target)
        except Exception as exc:
            self.detach()
            self.note = f'重新绑定采集失败（{exc}）'
            self.retry_at = time.monotonic()+1
            return False
        self.note = '已重新绑定原游戏，等待新画面'
        return True

    def bounds(self, hwnd):
        rect = wt.RECT()
        if ct.windll.dwmapi.DwmGetWindowAttribute(wt.HWND(hwnd),9,ct.byref(rect),ct.sizeof(rect))==0:
            yield rect.left,rect.top,rect.right,rect.bottom
        if self.desk.user.GetWindowRect(hwnd,ct.byref(rect)):
            yield rect.left,rect.top,rect.right,rect.bottom

    def capture(self, identity, reader, *, newer_than=None):
        import cv2
        hwnd = identity[0]
        window = self.desk.window(hwnd)
        try:
            with self.lock:
                packet,self.latest = self.latest,None
                if self.desk.user.IsIconic(hwnd):
                    self.note = '游戏已最小化，恢复后继续'
                    return None
                if (self.closed or identity!=self.identity or not window
                        or window[:2]!=identity or self.abort.is_set()):
                    self.note = '请检查原游戏窗口和 16:9 分辨率'
                    return None
                self._geometry = window[2],tuple(self.bounds(hwnd))
                now = time.monotonic()
                if now < self.retry_at:
                    return None
                if (not packet or now-packet[0]>1.5
                        or newer_than is not None and packet[0]<=newer_than):
                    if now-self.last_frame>2:
                        self.note = '等待游戏更新画面'
                    return None
                _,size,area = packet
                if area!=client_crop(window[2],size,self._geometry[1]):
                    self.note = '等待游戏客户区尺寸稳定'
                    return None
                # Only the consumer writes BGR. Release the lock before OCR.
                self._bgr = cv2.cvtColor(self._scaled,cv2.COLOR_BGRA2BGR,dst=self._bgr)
                bgr = self._bgr
                self.last_frame = now
                self.note = ''
            return reader.read_bgr(bgr)
        except (MemoryError,cv2.error) as exc:
            if isinstance(exc,cv2.error) and exc.code != -4:
                raise
            with self.lock:
                self._pause()
            reader.reset_match()
            return None

    def _pause(self):
        self._scaled = self._bgr = self.latest = None
        self.retry_at = time.monotonic()+1
        if self.note != LOW_MEMORY:
            print(LOW_MEMORY,flush=True)
        self.note = LOW_MEMORY

    def close(self):
        # stop() joins the native thread and may re-raise a callback failure.
        # Revoke ownership first, never join while holding the callback lock.
        with self.lock:
            self.closed = True
            control,self.control = self.control,None
            self._token = self.latest = self._scaled = self._bgr = self._geometry = None
        if control is not None:
            try:
                control.stop()
            except Exception as exc:
                print(f'采集线程退出时报告异常，已清理本次绑定（{exc}）',flush=True)

    def detach(self):
        """Dispose of a closed game before looking for a new verified PID."""
        self.close()
        self._reset()
