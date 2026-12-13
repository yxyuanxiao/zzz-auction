"""Small status channel for the panel. Never writes screenshots or OCR text."""
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
import time

from app_paths import APP_ROOT


def _stop_reason(reason):
    # The role name can be an unverified string from the screen reader.
    if reason.startswith("1P 为"):
        return "1P 与指定角色不符"
    if reason.startswith("结算箱值 "):
        return "已配对结算" if "已配对" in reason else "结算缺拍前快照"
    return reason


def _failure(exc):
    """Keep an error code and source location, never paths or exception text."""
    if isinstance(exc, KeyboardInterrupt):
        return "用户中断"
    source = exc.__cause__ or exc
    kind = type(source).__name__
    code = getattr(source, 'winerror', None)
    if isinstance(source, MemoryError) or code in (8, 14, 1455) or getattr(source, 'code', None) == -4:
        kind = f"内存不足，{kind}"
    if isinstance(code, int):
        kind += f" WinError {code}"
    tb = source.__traceback__
    if tb:
        while tb.tb_next:
            tb = tb.tb_next
        kind += f" {Path(tb.tb_frame.f_code.co_filename).name}:{tb.tb_lineno}"
    return f"采集中断（{kind}）"


class Monitor:
    def __init__(self, play, recording, path=None):
        self.play,self.recording = play,recording
        self.emit = None
        self.last_display = None
        self.capture_warning = ''
        self.path = path or APP_ROOT/'local'/'collector_status.json'
        self.last = None
        self.updated = 0.
        self.reason = '采集结束'
        self.mutex = None
        self.stage = None

    def _message(self, text):
        if self.emit:
            self.emit('log', text)
        else:
            print(text, flush=True)

    def capture_notice(self, text, fallback):
        self._message(text)
        self.capture_warning = '前台截图，请移开置顶窗口' if fallback else ''
        if self.emit and fallback:
            self.emit('status', text)

    def trace(self, event, detail=''):
        """Low-volume, local automatic-play diagnostics independent of snapshots."""
        if self.emit:
            if event in ('线索核验', '终拍核验', '暂不点击', '暂停自动付款', '恢复付款核验', '复核取消',
                         '点击取消', '跳过旧报价', '已尝试点击'):
                self.emit('decision', f'{event} · {detail}')
            elif event in ('加载识别模型', '输入权限', '本局预算'):
                self.emit('log', f'{event} · {detail}' if detail else event)
        if not (self.play and self.recording):
            return
        try:
            self.path.parent.mkdir(exist_ok=True)
            path = self.path.with_name('automation_diagnostics.jsonl')
            row = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), pid=os.getpid(),
                       event=event, detail=detail)
            with path.open('a', encoding='utf8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        except (OSError, MemoryError):
            self._message("无法写入自动操作诊断")

    def observe_stage(self, stage):
        if stage != self.stage and stage in ('选场', '角色选择', '匹配中', '匹配成功', '线索购买',
                                             '线索拍卖','查看盘面','公共线索','抢拍公示','最终拍卖','终拍出价过低','线索出价过低',
                                             '线索记录','表格','结算'):
            self.trace('界面', stage)
            self.stage = stage

    def __enter__(self):
        self.trace('启动')
        try:
            self._lock()
        except Exception as exc:
            self.trace('启动失败', '已有采集脚本运行' if isinstance(exc, ValueError) else _failure(exc))
            raise
        self.update('启动读屏')
        return self

    def _lock(self):
        api = self.api = ct.WinDLL('kernel32',use_last_error=True)
        api.CreateMutexW.restype = wt.HANDLE
        api.CloseHandle.argtypes = [wt.HANDLE]
        ct.set_last_error(0)
        self.mutex = api.CreateMutexW(None,False,r'Local\ZZZAuctionCapture341')
        if not self.mutex:
            raise ct.WinError(ct.get_last_error())
        if ct.get_last_error()==183:
            api.CloseHandle(self.mutex)
            raise ValueError('已有采集脚本运行，请勿重复启动。F8 停止上一进程。')

    def update(self, text, match_id=None, active=True):
        if self.emit:
            # Keep the warning visible while the live stage changes underneath.
            display = f'{self.capture_warning} · {text}' if active and self.capture_warning else text
            if display != self.last_display:
                self.emit('status', display)
                self.last_display = display
        if not self.recording:
            return
        now = time.time()
        token = (text,match_id,active)
        if token==self.last and now-self.updated<2:
            return
        payload = dict(ts=now,pid=os.getpid(),status=text,active=active,play=self.play,
                       recording=self.recording,match_id=match_id)
        tmp = self.path.with_suffix('.tmp')
        try:
            self.path.parent.mkdir(exist_ok=True)
            tmp.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
            tmp.replace(self.path)
            self.last,self.updated = token,now
        except (OSError, MemoryError) as exc:
            self._message(f'面板状态更新失败，{exc}')

    def __exit__(self, kind, exc, tb):
        try:
            reason = _failure(exc) if kind else self.reason
            self.trace('异常' if kind else '结束', _stop_reason(reason))
            self.update(reason, active=False)
        finally:
            self.api.CloseHandle(self.mutex)
