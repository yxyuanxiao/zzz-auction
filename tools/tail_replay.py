"""Recompute only observable terminal boards. Keep settlement labels separate."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path

from auction import predict
from auction.collection import read_rows
from auction.metadata import LOG, DATA, GRADES
from auction.opponent_beta import _final_evidence
from auction.partial_labels import hidden_bounds
from auction.rush import PHASES
from auction.tail_signal import CUT

import numpy as np

SEEDS = (341, 541, 741)


class Observer:
    """Collect per-draw diagnostics after the normal estimate; no RNG or labels."""
    def estimate(self, state, result, evidence, board, parts):
        from auction.catalog import Q
        if board is None:
            return {}
        n = len(state['items'])
        hidden = parts['hidden_value']
        counts = np.column_stack([(Q[board] == i).sum(1) for i in range(len(GRADES))])
        return dict(hidden_mean=round(hidden.mean()), hidden=round(np.median(hidden)),
                    grades=counts.mean(0).round(4).tolist(),
                    hidden_z=float((Q[board[:, n:]] == 4).any(1).mean()),
                    red=float((counts[:, -1] > 0).mean()))


def measure(task):
    state, seed = task
    import auction.sampling as sampling
    from unittest.mock import patch
    original = sampling.sample
    dist = {}

    def observe(*args, **kwargs):
        ret = original(*args, **kwargs)
        y = ret[1]
        dist.update(p=float((y >= CUT).mean()), max=round(y.max()),
                    grid=np.quantile(y, np.arange(101)/100).round().astype(int).tolist())
        return ret

    with patch.object(sampling, 'sample', observe):
        r = predict(state, seed=seed, beta=Observer())
    if 'upper_tail' in r:
        if (r['upper_tail']['share'] != dist['p'] or r['upper_tail']['p75'] != dist['grid'][75]):
            raise AssertionError('模拟分位数与面板不一致')
    return dict(m=r['median'], mean=r['mean'], lo=r['low'], hi=r['high'],
                mode=r['mode'], warn=bool(r['warnings']), ess=r['effective_samples'],
                joint=r.get('refined', {}).get('median', r['median']), **r['beta'], **dist)


def observed(events):
    """Follow actual receipt order. Only carry the last clue seen before arrival."""
    last = None
    arrival = None
    for ev in events:
        if ev.get('event') == 'settlement':
            break
        if ev.get('event') != 'snapshot':
            continue
        state = ev['state']
        if ev.get('stage') in PHASES and arrival is None:
            last = state['round']
        if ev.get('stage') != '最终拍卖' or state['round'] != 5:
            continue
        if arrival is None:
            arrival = ev['ts']
        final = ev.get('final') or {}
        floor = None
        if final.get('leading') is False and final.get('step') == 250000:
            floor, _, _ = _final_evidence(50000, final, ev.get('confirmed_bid'))
        yield state, dict(turn=last, notice=ev.get('rush_closed') == 'notice',
                          quote=floor, sec=final.get('seconds'), at=ev['ts'])


def labels(state, board, actual):
    if not board:
        return {}
    from auction.review_labels import recover
    lab = recover(board, actual, limit=6000)
    if not lab:
        return {}
    result = {}
    bounds = hidden_bounds(state, board, actual)
    if bounds:
        result['bounds'] = bounds
    if all('q' in i for i in lab['items']):
        result['grades'] = [sum(i['q'] == q for i in lab['items']) for q in GRADES]
        placed = {(i['x'], i['y']) for i in state['items']}
        result['hidden_z'] = sum(i['q'] == 'Z' and (i['x'], i['y']) not in placed
                                 for i in lab['items'])
    return result


def collect(log, seeds=SEEDS):
    snapshots = defaultdict(list)
    for _, ev in read_rows(log):
        if ev and ev.get('event') in ('snapshot', 'settlement'):
            snapshots[ev['match_id']].append(ev)
    folder = log.parent / 'dataset'
    def archive(name):
        for _, r in read_rows(folder / (name + '.jsonl')):
            if r and r['version'] == DATA['version'] and r['agent'] == '叶瞬光' and r['room'] == 50000:
                yield r
    boards = {r['match_id']:r['label'] for r in archive('boards')}
    finals = [r for r in archive('samples') if r['round'] == 5 and r['observation']['stage'] == '最终拍卖']
    if len({r['match_id'] for r in finals}) != len(finals) or not finals:
        raise ValueError('终拍样本重复或缺失')
    tasks = []
    games = []
    for r in finals:
        mid = r['match_id']
        events = snapshots[mid]
        if not events or events[-1].get('event') != 'settlement' or events[-1].get('actual') != r['label']['box_value']:
            raise ValueError('采集事件与标签未配对')
        frames = []
        states = []
        for state, data in observed(events):
            if state not in states:
                states.append(state)
                tasks.extend((state, seed) for seed in seeds)
            frames.append(dict(data, index=states.index(state)))
        if not frames or any(datetime.fromisoformat(f['at']) >= datetime.fromisoformat(r['settled_at'])
                            for f in frames):
            raise ValueError('缺少有效的拍前观测或时间顺序异常')
        actual = r['label']['box_value']
        b = boards.get(mid, {})
        target = labels(states[0], b.get('settlement_board'), actual) if b.get('box_value') == actual else {}
        context = [dict(known=s['known'], n=len(s['items']), cells=sum(i['w']*i['h'] for i in s['items']),
                        seen_z=sum(i.get('q')=='Z' for i in s['items'])) for s in states]
        games.append(dict(start=events[0]['ts'], settled=r['settled_at'], frames=frames,
                          context=context, actual=actual, label=target))
    return games, tasks


def main():
    p = argparse.ArgumentParser(description='只读复算新贵场叶瞬光终拍，每种棋盘默认按三个种子试算')
    p.add_argument('--log', type=Path, default=LOG)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--output', type=Path, default=LOG.parent/'tail-replay.json')
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        p.error('种子重复')
    games, tasks = collect(a.log, a.seeds)
    print(len(games), 'games', len(tasks), 'predictions', flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as executor:
        runs = iter(executor.map(measure, tasks))
        for i, game in enumerate(games):
            game['pred'] = [[next(runs) for _ in a.seeds] for _ in game['context']]
            if i % 20 == 0:
                print(i, flush=True)
    games.sort(key=lambda g:datetime.fromisoformat(g['start']))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(games=games, seeds=a.seeds), ensure_ascii=False), encoding='utf8')


if __name__ == '__main__':
    main()
