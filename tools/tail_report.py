"""Summarize the offline replay. No settlement label is passed to the indicator."""
from pathlib import Path
from statistics import mean
import argparse
import json

import numpy as np

from auction.metadata import LOG
from auction.tail_signal import CUT, scenario


def decision(run, turn):
    base = run['m']
    if 'grid' not in run:
        return [base, base, base, base, base, base]
    upper = run['grid'][75]
    usable = not run['warn'] and run['lo'] < base < run['hi']
    proposed = scenario(turn, run['p'], upper, run['lo'], base, run['hi'], run['warn'])
    return [base, run['joint'], run['mean'], upper if usable else base,
            upper if usable and turn == 2 else base, proposed or base]


def values(game):
    entry = game['frames'][0]
    turn = entry['turn']
    runs = game['pred'][entry['index']]
    estimates = np.array([decision(r, turn) for r in runs])
    # A late bid can only annotate that specific frame, never the arrival estimate.
    late = None
    for frame in game['frames']:
        quote = frame['quote']
        live = game['pred'][frame['index']][0]
        if (quote and quote >= CUT and quote > live['hi'] and not live['warn']
                and live['mode'] != '算术锁价'):
            late = [quote, frame['sec']]
            break
    first = runs[0]
    truth = game['actual']
    bounds = game['label'].get('bounds')
    split = None
    if bounds and bounds[1]-bounds[0] <= .02*truth and all('hidden_mean' in r for r in runs):
        hidden = round(mean(bounds)-mean(r['hidden_mean'] for r in runs))
        split = [hidden, truth-round(mean(r['mean'] for r in runs))-hidden]
    err = np.abs(estimates-truth)
    info = dict(time=game['settled'][:16].replace('T',' '), turn=turn, actual=truth,
                base=first['m'], p=first.get('p'), upper=first.get('grid',[None]*101)[75],
                hi=first['hi'], shown=int(estimates[0,-1]), late=late, warn=first['warn'],
                cost=round(float((err[:,0]-err[:,-1]).mean())), split=split,
                times=int((estimates[:,0]!=estimates[:,-1]).sum()))
    return info, err


def summary(data, split=65):
    games = data['games']
    if not games:
        raise ValueError('没有可用的终拍回放')
    if any(len(g['pred'][0]) != len(data['seeds']) for g in games):
        raise ValueError('每局必须使用相同种子')
    rows, errors = zip(*(values(g) for g in games))
    actual = np.array([r['actual'] for r in rows])
    err = np.stack(errors)
    ids = np.arange(len(rows))
    flags = np.array([r['base'] != r['shown'] for r in rows])
    def metric(mask):
        e = err[mask]
        y = actual[mask]
        gain = e[:,:,0]-e[:,:,-1]
        delta = gain.mean(1)
        boot = np.random.default_rng(33).choice(delta,(10000,len(delta))).mean(1)
        return dict(n=len(y), mae=np.rint(e.mean((0,1))).astype(int).tolist(),
                    hits=(e <= .2*y[:,None,None]).mean((0,1)).round(5).tolist(),
                    gain=round(float(delta.mean())), seedgain=np.rint(gain.mean(0)).astype(int).tolist(),
                    interval=np.rint(np.quantile(boot,[.025,.975])).astype(int).tolist(),
                    high=int((y>=CUT).sum()), triggers=int(flags[mask].sum()),
                    caught=int((flags[mask] & (y>=CUT)).sum()))
    groups = [("全部",ids>=0),("前段",ids<split),("后段",ids>=split),("最近 6 局",ids>=len(rows)-6),
              ("高价箱",actual>=CUT),("普通箱",actual<CUT)]
    sections = {k:metric(v) for k,v in groups if v.any()}
    breakdown = []
    for high in (True,False):
        matched = [r['split'] for r in rows if r['split'] and (r['actual']>=CUT)==high]
        if matched:
            breakdown.append(['高价箱' if high else '普通箱',len(matched),
                              *[round(mean(col)) for col in zip(*matched)]])
    return dict(rows=rows, groups=sections, breakdown=breakdown, seeds=data['seeds'], split=split)


def main():
    p = argparse.ArgumentParser(description='生成不联网的高价箱诊断报告')
    p.add_argument('--input', type=Path, default=LOG.parent/'tail-replay.json')
    p.add_argument('--output', type=Path, default=LOG.parent/'tail-report.html')
    args = p.parse_args()
    data = summary(json.loads(args.input.read_bytes()))
    raw = json.dumps(data, ensure_ascii=False, separators=(',',':')).replace('<', r'\u003c')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    template = Path(__file__).with_name('tail_report.html').read_text(encoding='utf8')
    args.output.write_text(template.replace('/*DATA*/null',raw), encoding='utf8')
    print(data['groups'])
    print(data['breakdown'])


if __name__ == '__main__':
    main()
