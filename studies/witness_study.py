"""Offline conditional sampling for hidden single-item clues.

Run with python -X utf8 -m studies.witness_study. Reads local round samples without
changing the live estimator, bids, saved state or any model files.
"""
import json

import numpy as np

from auction import packing, sampling
from auction.catalog import A, ITEMS, MASK, Q, ROOT, V
from auction.evidence import Evidence
from auction.witness import _area_table, _condition, _witness, forced, Miss


def _stats(witnesses, board, values, ess):
    hit = np.ones(len(board), dtype=bool)
    area = hit.copy()
    for witness in witnesses:
        rank = A[board] if witness.key == 8402 else Q[board]
        match = (A if witness.key == 8106 else V)[board] == witness.price
        hit &= (match & (rank == rank.max(1)[:, None])).any(1)
        if witness.total_area:
            area &= (MASK[witness.grade][board] * A[board]).sum(1) == witness.total_area
    return dict(median=round(float(np.median(values))), ess=float(ess),
                violation=float(np.mean(~(hit & area))),
                single_violation=float(np.mean(~hit)), area_violation=float(np.mean(~area)))


def evaluate(state, seed=341, samples=4096, *, all_keys=False):
    """Return paired diagnostics or None if the offline rule is inapplicable."""
    if not set(map(str, state.get('known', {}))) & {'8401','8402','8106'}:
        return None
    e = Evidence(state)
    packing.prepare(e)
    witnesses = forced(e) if all_keys else [_witness(e)]
    if not witnesses or not witnesses[0]:
        return None
    room = state.get('room', 50000)
    base = sampling.sample(e, room, np.random.default_rng(seed), samples, legacy_witness=True)
    if base[2] < 40:
        base = sampling.sample(e, room, np.random.default_rng(seed+1), samples*3,
                               guide=True, legacy_witness=True)
    try:
        trial = sampling.sample(e, room, np.random.default_rng(seed), samples)
        if trial[2] < 40:
            trial = sampling.sample(e, room, np.random.default_rng(seed+1), samples*3, guide=True)
    except Miss:
        return None
    original = _stats(witnesses, *base)
    return dict(witness=[ITEMS[i]['name'] for w in witnesses for i in w.ids],
                keys=[w.key for w in witnesses],
                remaining_area=witnesses[0].remaining_area, total_area=witnesses[0].total_area,
                **{'base_' + key: value for key, value in original.items()},
                **_stats(witnesses, *trial))


def main():
    path = ROOT / 'local' / 'dataset' / 'samples.jsonl'
    checked = matched = 0
    with path.open(encoding='utf8') as data:
        for line in data:
            row = json.loads(line)
            if row['round'] != 5:
                continue
            checked += 1
            result = evaluate(row['observation']['state'], all_keys=True)
            if result:
                matched += 1
                print(row['settled_at'][:16], json.dumps(result, ensure_ascii=False),
                      '结算', row['label']['box_value'])
    print(f'复核 {checked} 局终拍，符合条件且成功抽样 {matched} 局。')


if __name__ == '__main__':
    main()
