"""Run one live session off the GUI thread. Importing this module needs no OCR or Tk."""
from collections import deque
from copy import copy, deepcopy
from threading import Lock, Thread


class Runner:
    """Only the UI thread consumes events. No Tk objects cross the thread boundary."""

    def __init__(self):
        self._lock = Lock()
        # Never block a click guard on a slow UI or retain an unlimited replay.
        self._events = deque(maxlen=256)
        self._running = self._stopping = False
        self._abort = None

    @property
    def running(self):
        with self._lock:
            return self._running

    def start(self, args):
        worker = Thread(target=self._run, args=(copy(args),), name="auction-live", daemon=False)
        with self._lock:
            if self._running:
                raise RuntimeError("上次运行尚未结束，请稍候")
            self._events.clear()
            self._events.append(("status", "正在加载读屏组件"))
            self._running, self._stopping = True, False
            try:
                worker.start()
            except BaseException:
                self._running = False
                self._events.clear()
                raise

    def stop(self):
        """Request cancellation without waiting for OCR, mouse-up or dataset export."""
        with self._lock:
            if self._running:
                self._stopping = True
                if self._abort is not None:
                    self._abort.set()

    def _bind_stop(self, abort):
        # Share Desktop's actual F8 flag, even when Stop preceded its creation.
        with self._lock:
            self._abort = abort
            if self._stopping:
                abort.set()

    def poll(self):
        with self._lock:
            batch = list(self._events)
            self._events.clear()
            return batch

    def _emit(self, kind, payload):
        if kind == "row":
            # Collector's return value can share nested objects with Match.
            # The panel must never be able to change a live payment decision.
            payload = deepcopy(payload)
        with self._lock:
            if self._stopping and payload == "F8 已停止":
                payload = "已停止"
            self._events.append((kind, payload))

    def _run(self, args):
        reason, error = "已停止", None
        try:
            from auction import predict
            from automation.__main__ import collect
            with self._lock:
                if self._stopping:
                    return
            reason = collect(args, predict, emit=self._emit, bind_stop=self._bind_stop) or reason
        except Exception as exc:
            detail = str(exc).strip() or type(exc).__name__
            error = f"运行失败 · {detail}"
        finally:
            # Publish completion only after the writer, window capture and
            # process mutex have all been released, including on exceptions.
            with self._lock:
                if error:
                    self._events.append(("error", error))
                    reason = error
                elif self._stopping and reason == "F8 已停止":
                    reason = "已停止"
                self._events.append(("done", reason))
                self._abort = None
                self._running = False
