"""Small status channel for the panel. Never writes screenshots or OCR text."""
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
import time


class Monitor:
    def __init__(self, play, recording, path=None):
        self.play,self.recording = play,recording
        self.path = path or Path(__file__).resolve().parents[1]/'local'/'collector_status.json'
        self.last = None
        self.updated = 0.
        self.reason = '采集结束'
        self.mutex = None

    def __enter__(self):
        api = self.api = ct.WinDLL('kernel32',use_last_error=True)
        api.CreateMutexW.restype = wt.HANDLE
        api.CloseHandle.argtypes = [wt.HANDLE]
        self.mutex = api.CreateMutexW(None,False,r'Local\ZZZAuctionCapture341')
        if not self.mutex:
            raise ct.WinError(ct.get_last_error())
        if ct.get_last_error()==183:
            api.CloseHandle(self.mutex)
            raise ValueError('已有采集脚本运行，请勿重复启动。F8 停止上一进程。')
        self.update('启动读屏')
        return self

    def update(self, text, match_id=None, active=True):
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
        except OSError as exc:
            print(f'面板状态更新失败，{exc}',flush=True)

    def __exit__(self, kind, exc, tb):
        try:
            self.update(self.reason if not kind else f'采集中断（{kind.__name__}）',active=False)
        finally:
            self.api.CloseHandle(self.mutex)
