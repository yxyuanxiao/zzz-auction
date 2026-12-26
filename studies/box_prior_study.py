"""Paired, offline study of the new-rich box price distribution.

Run .venv/Scripts/python.exe -X utf8 -m studies.box_prior_study --all-seeds
from the project root. No model or match writes. Only public grade counts
and box values are used to build the curve. No opponent actions are read.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from unittest.mock import patch

import numpy as np

from auction import predict
from auction.bidding import ceiling
from auction.catalog import DATA, GRADES, LOG, MASK, REF, V, prior
from auction.sampling import sample

ROOM = 50000
SEEDS = (341, 541, 741, 941, 1141)
LEVELS = (.1, .25, .375, .5, .9)
LOCAL = timezone(timedelta(hours=8))
SPLIT = datetime(2026, 12, 13, 17, 32, tzinfo=LOCAL)
FUTURE = datetime(2026, 12, 15, tzinfo=LOCAL)


def public_curve():
    """Estimate public / synthetic frequency, with five pseudo-games per bin."""
    counts, p, _ = prior(ROOM)
    archive = json.loads((REF / 'auction-tycoon-mumu/data/elite.json').read_bytes())
    prices = [g['sample']['value'] for g in archive['matches']
              if g['sample']['value'] > 0 and all(i['rarity'] for i in g['slots'])]
    if len(prices) != len(counts):
        raise ValueError('请核对公开档案与当前场次先验的筛选条件')
    rng = np.random.default_rng(999)
    repeats = 100
    totals = np.zeros(len(counts) * repeats)
    for j, q in enumerate(GRADES):
        mass = p * MASK[q]
        ns = np.tile(counts[:, j], repeats)
        # Chunk the iid draws, keeping a separate RNG from live sampling.
        for start in range(0, len(ns), 2048):
            batch = ns[start:start + 2048]
            ids = rng.choice(len(V), int(batch.sum()), p=mass)
            slots = np.repeat(np.arange(len(batch)), batch)
            totals[start:start + len(batch)] += np.bincount(slots, V[ids], minlength=len(batch))
    edges = np.arange(0, 8_500_001, 500_000)
    real = np.histogram(prices, edges)[0]
    simulated = np.histogram(totals, edges)[0] / repeats
    log_ratio = np.log((real + 5) / (simulated + 5))
    return (edges[:-1] + 250_000, log_ratio), dict(
        matches=len(prices), real=real.tolist(), synthetic=simulated.tolist())


def adjusted(values, curve):
    """Weighted quantiles on the same resampled prices. No new prices or caps."""
    v = np.sort(values)
    if v[0] == v[-1]:
        return np.full(len(LEVELS), v[0])
    weight = np.exp(np.interp(v, *curve))
    mid = weight.cumsum() - .5 * weight
    # Match np.quantile's interpolation exactly for constant weights.
    return np.interp(LEVELS, (mid - mid[0]) / (mid[-1] - mid[0]), v)


def replay(state, curve, seed):
    """Single-process CLI only. Observe the last *successful* live draw.

    This also preserves retry, fallback and packing behaviour. The archived
    result and actual value never enter the forecast.
    """
    values = None

    def capture(*args, **kwargs):
        nonlocal values
        board, values, ess = sample(*args, **kwargs)
        return board, values, ess

    with patch('auction.sampling.sample', capture):
        result = predict(state, seed=seed)
    base = [result[k] for k in ('low', 'p25', 'p37_5', 'median', 'high')]
    trial = base if values is None else list(map(round, adjusted(values, curve)))
    # Simulate P37.5 and the P50 exception. Keep the original permission
    # gate for both sides. These numbers are never passed to the live bidder.
    low = 'low_sample_caps' in result
    def quote(q):
        if result['warnings'] and not low:
            return 0
        return ceiling(q[3 if low else 2], ROOM, state.get('spent', 0))
    return dict(base=base, trial=trial, caps=[quote(base), quote(trial)],
                low_sample=low, warnings=result['warnings'])


def load_finals(path):
    matches = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if (row['room'] != ROOM or row['agent'] != '叶瞬光' or row['version'] != DATA['version']
                or row['round'] != 5 or row['observation']['stage'] != '最终拍卖'):
            continue
        key = row['match_id']
        if key in matches:
            raise ValueError('样本中同一局出现多次终拍，请重新整理采集数据')
        state = row['observation']['state']
        if (state['room'], state['agent'], state['round']) != (ROOM, '叶瞬光', 5):
            raise ValueError('终拍场次、代理人或轮次不一致')
        matches[key] = row
    return sorted(matches.values(), key=lambda r: datetime.fromisoformat(r['settled_at']))


def summarize(rows):
    """Average errors across seeds first. Resample whole matches, not seeds."""
    y = np.array([r['actual'] for r in rows])[:, None]
    out = dict(matches=len(rows))
    errors = {}
    for name in ('base', 'trial'):
        q = np.array([[d[name] for d in r['runs']] for r in rows])
        err = q[:, :, 3] - y
        errors[name] = np.abs(err)
        hits = (q[:, :, 0] <= y) & (y <= q[:, :, 4])
        out[name] = dict(mae=round(float(np.abs(err).mean())), bias=round(float(err.mean())),
                         mae_by_seed=np.rint(np.abs(err).mean(0)).astype(int).tolist(),
                         hits_by_seed=hits.sum(0).tolist(),
                         width=round(float((q[:, :, 4] - q[:, :, 0]).mean())))
    gain = (errors['base'] - errors['trial']).mean(1)
    boot = np.random.default_rng(55).choice(gain, (10000, len(gain))).mean(1)
    out.update(gain=round(float(gain.mean())),
               ci95=list(map(round, np.quantile(boot, [.025, .975]))))
    caps = np.array([r['runs'][0]['caps'] for r in rows])
    out['first_seed_cap'] = dict(up=int(sum(caps[:, 1] > caps[:, 0])),
                                 down=int(sum(caps[:, 1] < caps[:, 0])),
                                 above_value=(caps > y).sum(0).tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description='新贵场终拍的箱价分布对照试验，仅读取拍前信息估价')
    parser.add_argument('--all-seeds', action='store_true', help='每局使用五组固定随机种子')
    args = parser.parse_args()
    seeds = SEEDS if args.all_seeds else SEEDS[:1]
    curve, profile = public_curve()
    rows = []
    for s in load_finals(LOG.parent / 'dataset' / 'samples.jsonl'):
        ts = datetime.fromisoformat(s['settled_at'])
        group = 'early' if ts < SPLIT else ('recent' if ts < FUTURE else 'future')
        obs = s['observation']
        runs = [replay(obs['state'], curve, seed) for seed in seeds]
        rows.append(dict(group=group, settled_at=s['settled_at'], actual=s['label']['box_value'],
                         archived=obs['result']['median'], runs=runs))
    if not rows:
        parser.error('没有本版图鉴下可用的新贵场叶瞬光终拍样本')
    summary = {}
    for group in ('early', 'recent', 'future', 'all'):
        subset = [r for r in rows if group == 'all' or r['group'] == group]
        if subset:
            summary[group] = summarize(subset)
            print(group, summary[group])
    path = LOG.parent / 'box-prior-study.json'
    path.write_text(json.dumps(dict(seeds=seeds, profile=profile, summary=summary, rows=rows),
                               ensure_ascii=False, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
