"""Reproducible OCR -> math -> paired export on a public archive, no mouse or live log."""
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
import json

from auction import predict
from auction.catalog import ROOT, REF
from auction.collection import Collector
from automation.__main__ import offline
from automation.session import Match
from automation.vision import ScreenReader


def main():
    from tempfile import TemporaryDirectory
    archive = REF/'ZenlessZoneZero-Auction/data/replays/2ddce6fc86814a402eb0817c.zip'
    dest = ROOT/'reports/demo'
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory() as temp:
        recorder = Collector(path=Path(temp)/'matches.jsonl')
        match = Match(partial(predict,use_ai=False),recorder,'富豪场')
        with redirect_stdout(StringIO()):
            offline([archive],ScreenReader(),match)
        print(recorder.close(match.status))
        dataset = recorder.path.parent/'dataset'
        summary = json.loads((dataset/'summary.json').read_bytes())
        assert summary['complete']==1 and summary['samples']>0 and summary['decisions']>0
        for file in dataset.glob('*.jsonl'):
            with (dest/file.name).open('w',encoding='utf8') as f:
                for line in file.read_bytes().splitlines():
                    obj = json.loads(line)
                    obj.update(source='offline-demo',match_id=archive.stem)
                    f.write(json.dumps(obj,ensure_ascii=False)+'\n')
        print(json.dumps(summary,ensure_ascii=False,indent=2))
        print('离线示例已写入',dest)


if __name__=='__main__':
    main()
