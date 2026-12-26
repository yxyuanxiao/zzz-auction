"""Offline, paired experiments for the new-rich room. No game or model writes.

Run with python -X utf8 -m studies.math_review from the project root.
Only pre-auction information enters the forecasts. Keep this separate from
the live bidder until a prospective sample confirms the effects.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from math import ceil
import argparse
import json
import statistics

import numpy as np

from auction.boards import geometry
from auction.catalog import A, CATS, ITEMS, LOG, MASK, Q, ROOT, V
from auction.evidence import Evidence
from auction.packing import prepare
from auction.rush import references
from auction.sampling import sample


SPLIT = '2026-12-13'


def load_games(folder):
    rows = defaultdict(list)
    for line in (folder / 'samples.jsonl').read_bytes().splitlines():
        row = json.loads(line)
        if row['room'] == 50000 and row['agent'] == '叶瞬光':
            rows[row['match_id']].append(row)
    for group in rows.values():
        group.sort(key=lambda r: r['observation']['seq'])
        final = next((s for s in group if s['round'] == 5 and
                      s['observation']['stage'] == '最终拍卖'), None)
        if not final:
            continue
        turn = [s['round'] for s in group if s['observation']['seq'] < final['observation']['seq']]
        yield final, turn


def rush_curve(rows):
    """Estimate P(round-2 rush | value) / P(round-2 rush) from reference matches."""
    values = np.array([r[0] for r in rows])
    early = np.array([r[1] == 2 for r in rows])
    base = early.mean()
    bins = np.minimum(7, values // 1_000_000).astype(int)
    n = np.bincount(bins, minlength=8)
    m = np.bincount(bins, weights=early, minlength=8)
    return (m + 15 * base) / ((n + 15) * base)


def preview_rush(state, turns, notice):
    # Distinguish missing capture, personal rush costs and public notice.
    return (state.get('room') == 50000 and state.get('round') == 5 and
            turns == [1, 2] and notice == 'notice' and
            type(state.get('spent')) is int and 0 <= state['spent'] < 150000)


def earlier_attributes(state, earlier):
    """Join earlier observations to surviving rectangles only, never labels."""
    history = defaultdict(lambda: defaultdict(Counter))
    for snapshot in earlier:
        for item in snapshot.get('items', ()):
            for key in ('q', 'cat', 'id', 'price'):
                if item.get(key):
                    history[geometry(item)][key][item[key]] += 1
    result = deepcopy(state)
    updates = []
    for item in result.get('items', ()):
        seen = history[geometry(item)]
        if any(len(v) > 1 or (k in item and item[k] not in v) for k, v in seen.items()):
            continue
        fields = {k: next(iter(v)) for k, v in seen.items() if k not in item and
                  (sum(v.values()) >= 2 or ('id' in seen and 'price' in seen))}
        if not fields:
            continue
        candidate = dict(item, **fields)
        if not any(all(t[k] == v for k, v in candidate.items() if k in ('q','cat','id','price','w','h'))
                   for t in ITEMS):
            continue
        item.update(fields)
        updates.append((geometry(item), fields))
    return result, updates


def calibration(rows, coverage=.8):
    """Split-conformal additive correction, fixed before reviewing later labels."""
    scores = sorted(max(r['base_low'] - r['actual'], r['actual'] - r['base_high'], 0)
                    for r in rows if not r['exact'])
    k = ceil((len(scores)+1) * coverage)
    if not 1 <= k <= len(scores):
        raise ValueError('旧批次样本不足以校准区间')
    return scores[k-1]


def corrected(row, margin):
    lo, hi = row['base_low'], row['base_high']
    if row['exact']:
        return lo, hi
    return max(row['floor'], lo - margin), min(row['ceiling'], hi + margin)


def apparent_groups(state):
    """Scenario only. Preserve unlabelled outlines and known categories."""
    items = state.get('items', [])
    named = Counter(i.get('cat') for i in items)
    graded = Counter(i.get('cat') for i in items if i.get('q'))
    partial = {i.get('cat') for i in state.get('partial', [])}
    return [c for c in CATS if c not in state.get('complete_cats', []) and
            c not in partial and named[c] >= 4 and named[c] == graded[c]]


def take(e, seed, restricted=()):
    """The alternative branch excludes extra hidden copies only."""
    for cat in restricted:
        e.hidden = e.hidden & ~MASK[cat]
    prepare(e)
    if e.floor == e.ceiling or len(e.targets) == 1:
        return None, np.array([next(iter(e.targets.values()), e.floor)]), None
    result = sample(e, 50000, np.random.default_rng(seed), 4096, legacy_witness=True)
    if result[2] < 40:
        result = sample(e, 50000, np.random.default_rng(seed + 1), 12288, guide=True, legacy_witness=True)
    return result


def weighted(values, w):
    """Median with ties consistent with numpy's usual unweighted median."""
    if np.ptp(w) == 0:
        return round(float(np.median(values)))
    order = np.argsort(values)
    cdf = w[order].cumsum()
    return int(round(values[order[np.searchsorted(cdf, cdf[-1] / 2)]]))


def witness_weight(e, b):
    """Compare v3.3 smoothing with conditioning on exact random witnesses."""
    weight = np.ones(len(b))
    for key in (8106, 8401, 8402):
        if key in e.known:
            rank = A[b] if key == 8402 else Q[b]
            top = rank == rank.max(1)[:, None]
            hit = (A if key == 8106 else V)[b] == e.known[key]
            rate = (top & hit).sum(1) / top.sum(1)
            weight *= rate / (.002 + rate)
    return weight


def forecast(state, turns, notice, curve, seed=341, *, secondary=True):
    e = Evidence(state)
    b, values, eff = take(e, seed)
    mid = round(float(np.median(values)))
    lo, hi = map(round, np.quantile(values, [.1, .9]))
    output = dict(math=mid, rush=mid, category=mid, witness=mid, tail=mid,
                  base_low=lo, base_high=hi, exact=b is None, floor=e.floor, ceiling=e.ceiling,
                  combined=mid, ess=round(eff, 2) if eff is not None else None,
                  early=preview_rush(state, turns, notice), groups=[], rejected=False,
                  invalid=0., fallback=False)
    if b is None:
        return output
    weights = np.ones(len(b))
    if output['early']:
        weights = np.interp(values, (np.arange(8) + .5) * 1e6, curve)
        output['rush'] = weighted(values, weights)
    exact = witness_weight(e, b)
    output['invalid'] = round(float((exact == 0).mean()), 5)
    if exact.sum() > 0:
        output['witness'] = weighted(values, exact)
    else:
        output['fallback'] = True
        exact = np.ones(len(values))
    output['combined'] = weighted(values, weights * exact)
    # Stress test the endpoint assumption without requiring a full board.
    if secondary and e.grid.placed and e.lo < e.hi:
        endpoint = max(e.lo, e.grid.cell_min)
        output['tail'] = weighted(values, .1 + np.exp(-np.abs(A[b].sum(1)-endpoint) / 2))
    cats = apparent_groups(state)
    if secondary and cats:
        output['groups'] = cats
        alternative = Evidence(state)
        try:
            _, other, other_eff = take(alternative, seed, cats)
        except ValueError:
            output['rejected'] = True
        else:
            if other_eff is not None and other_eff >= 40 and (alternative.packing or {}).get('feasible') != 0:
                # Equal probabilities for the two hypotheses. A larger
                # retry sample must not give one of them extra influence.
                mixture = np.concatenate([values, other])
                mass = np.concatenate([np.full(len(x), 1 / len(x)) for x in (values, other)])
                output['category'] = weighted(mixture, mass)
            else:
                output['rejected'] = True
    return output


def evaluate(folder, seed, *, focused=False):
    curve = rush_curve(references(50000))
    history = defaultdict(list)
    if not focused and LOG.is_file():
        with LOG.open(encoding='utf8') as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get('event') == 'snapshot' and type(row.get('seq')) is int:
                    history[row['match_id']].append((row['seq'], row['state']))
    results = []
    for game, turns in load_games(folder):
        obs = game['observation']
        if focused:
            if game['settled_at'][:10] < SPLIT:
                continue
            if not (preview_rush(obs['state'], turns, obs.get('rush_closed')) or
                    set(map(str, obs['state'].get('known', {}))) & {'8106', '8401', '8402'}):
                continue
        output = forecast(obs['state'], turns, obs.get('rush_closed'), curve, seed,
                          secondary=not focused)
        if not focused:
            previous = [s for seq, s in history[game['match_id']] if seq < obs['seq']]
            revised, changes = earlier_attributes(obs['state'], previous)
            output.update(history=output['math'], changes=changes)
            if changes:
                try:
                    _, values, _ = take(Evidence(revised), seed)
                except ValueError:
                    output['history_conflict'] = True
                else:
                    output['history'] = round(float(np.median(values)))
        output.update(time=game['settled_at'][:19].replace('T', ' '), turns=turns,
                      actual=game['label']['box_value'], recorded=obs['result']['median'],
                      low=obs['result']['low'], high=obs['result']['high'])
        results.append(output)
        if len(results) % 10 == 0:
            print(f'已回放 {len(results)} 局', flush=True)
    return results


def summary(rows, field):
    errors = [abs(r[field] - r['actual']) for r in rows]
    base = [abs(r['math'] - r['actual']) for r in rows]
    return (round(statistics.mean(errors)), round(statistics.median(errors)),
            sum(x < y for x, y in zip(errors, base)), sum(x > y for x, y in zip(errors, base)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=341)
    parser.add_argument('--focused', action='store_true', help='只复核新批次涉及抢拍或单件约束的终拍')
    args = parser.parse_args()
    data = evaluate(ROOT / 'local' / 'dataset', args.seed, focused=args.focused)
    prefix = 'focused' if args.focused else 'review'
    path = ROOT / 'local' / f'math-{prefix}-{args.seed}.json'
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
    for period in (False, True):
        subset = [r for r in data if (r['time'][:10] >= SPLIT) == period]
        if subset:
            print(len(subset), '局')
            metrics = ['math', 'rush', 'witness', 'combined']
            if not args.focused:
                metrics.extend(['tail', 'category', 'history'])
            for metric in metrics:
                print(metric, *summary(subset, metric))
    if not args.focused:
        earlier = [r for r in data if r['time'][:10] < SPLIT]
        later = [r for r in data if r['time'][:10] >= SPLIT]
        if len(earlier) >= 5 and later:
            margin = calibration(earlier)
            intervals = [corrected(r, margin) for r in later]
            hits = sum(a <= r['actual'] <= b for (a,b),r in zip(intervals,later))
            print(f'区间每侧扩展 {margin:,}，新批次覆盖 {hits}/{len(later)} 局')
