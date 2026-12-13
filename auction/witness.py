"""Conditional proposals and likelihoods for random highest-tier/area draws."""
from dataclasses import dataclass

import numpy as np

from .catalog import A, GRADES, MASK, Q, V


KEYS = (8106, 8401, 8402)


class Miss(ValueError):
    """None of the sampled boards could explain the random reveal."""


@dataclass(frozen=True)
class Witness:
    ids: tuple
    price: int
    total_area: int
    remaining_area: int
    key: int = 8401
    grade: str = 'S'


def _witness(e):
    """Prefer the joint price/area solver for a forced hidden S witness."""
    price = e.known.get(8401)
    total = e.groups.get('S', {}).get('area')
    if not (price and total and e.known.get(8001) == 'S'):
        return None
    # Do not disturb other conditional draws or previously locked prices.
    if e.red or e.max_price_at or e.floor == e.ceiling or len(e.targets) == 1:
        return None
    eligible = MASK['S'] & (V == price)
    ids = np.flatnonzero(e.hidden & eligible)
    if not len(ids) or np.ptp(A[ids]):
        return None
    remaining = total - int(A[ids[0]])
    for pool in e.pools:
        pool = pool & e.allowed
        if (pool & eligible).any():
            return None
        if (pool & MASK['S']).any():
            if (pool & ~MASK['S']).any() or np.ptp(A[pool]):
                return None
            remaining -= int(A[pool][0])
    if remaining < 0:
        return None
    return Witness(tuple(map(int, ids)), price, total, remaining)


def forced(e):
    """Other forced hidden witnesses. Keep tied choices and all matching IDs.

    Only combine independent draws from disjoint grades. Two clues about
    the same grade could refer to the same item and must not count it twice.
    """
    if not any(k in e.known for k in KEYS):
        return []
    if e.red or e.max_price_at or e.floor == e.ceiling or len(e.targets) == 1:
        return []
    joint = _witness(e)
    selected = [joint] if joint else []
    floor = max((A[p & e.allowed].min() for p in e.pools), default=1)
    for key in (8402, 8401, 8106):
        if key not in e.known:
            continue
        value = e.known[key]
        if key == 8402:
            # The largest item cannot be smaller than an observed rectangle.
            eligible = (A >= floor) & (V == value)
        else:
            top = e.known.get(8001)
            if not top:
                continue
            eligible = MASK[top] & ((A if key == 8106 else V) == value)
        if any((p & eligible & e.allowed).any() for p in e.pools):
            continue
        ids = np.flatnonzero(e.hidden & eligible)
        if not len(ids) or np.ptp(Q[ids]):
            continue
        grade = GRADES[Q[ids[0]]]
        if not any(w.grade == grade for w in selected):
            selected.append(Witness(tuple(map(int, ids)), value, 0, 0, key, grade))
    return selected


def _area_table(sizes, chances, count, target):
    """Entry (m,a) is the probability of m iid hidden S items using a cells."""
    table = np.zeros((count + 1, target + 1))
    table[0, 0] = 1.
    for n in range(1, count + 1):
        for a, chance in zip(sizes, chances):
            if a <= target:
                table[n, a:] += table[n - 1, :target + 1 - a] * chance
    return table


def _condition(e, witness, board, w, p, rng):
    """Reserve one hidden witness, optionally filling a specified S area.

    Given h hidden slots among t top-tier slots, the chance that the game
    picks a hidden one is h/t. Hidden slots are exchangeable, so we can use
    the first one. Repeated copies of the witness remain eligible throughout.
    """
    start = len(e.pools)
    grade = MASK[witness.grade]
    hidden_s = grade[board[:, start:]]
    h = hidden_s.sum(1)
    rows = np.flatnonzero(h)
    w[h == 0] = -np.inf
    if not len(rows):
        return
    pool = e.hidden & grade
    mass = p[pool].sum()
    ids = np.asarray(witness.ids)
    weight = p[ids].sum()
    cols = hidden_s[rows].argmax(1)
    chosen = ids[0] if len(ids) == 1 else rng.choice(ids, len(rows), p=p[ids] / weight)
    board[rows, start + cols] = chosen
    # The number of tied largest items is only known after all redraws.
    # In that case the caller applies the denominator later.
    denominator = 1 if witness.key == 8402 else grade[board[rows]].sum(1)
    w[rows] += np.log((h[rows] / denominator) * (weight / mass))
    if not witness.total_area:
        return
    hidden_s[rows, cols] = False
    h[rows] -= 1

    target = witness.remaining_area
    sizes = np.unique(A[pool])
    choices = [np.flatnonzero(pool & (A == a)) for a in sizes]
    chances = np.array([p[ii].sum() / mass for ii in choices])
    table = _area_table(sizes, chances, int(h.max()), target)
    probability = table[h, target]
    w[probability <= 0] = -np.inf
    valid = np.flatnonzero(np.isfinite(w))
    w[valid] += np.log(probability[valid])
    for n in np.unique(h[valid]):
        if not n:
            continue
        take = valid[h[valid] == n]
        columns = start + np.nonzero(hidden_s[take])[1].reshape(-1, n)
        remaining = np.full(len(take), target)
        for t in range(n):
            rest = remaining[:, None] - sizes
            prob = chances * np.where(rest >= 0, table[n-1-t, np.maximum(0, rest)], 0)
            cdf = prob.cumsum(1)
            cdf /= cdf[:, -1:]
            selected = (rng.random((len(take), 1)) >= cdf).sum(1)
            remaining -= sizes[selected]
            for index, ii in enumerate(choices):
                match = selected == index
                if match.any():
                    board[take[match], columns[match, t]] = rng.choice(
                        ii, match.sum(), p=p[ii] / p[ii].sum())


def condition(e, plans, board, w, p, rng):
    """Apply each proposal once, before final price and geometry checks."""
    for plan in plans:
        _condition(e, plan, board, w, p, rng)
    for plan in plans:
        if plan.key != 8402 or not np.isfinite(w).any():
            continue
        # A different redraw can have changed the maximum and its multiplicity.
        start = len(e.pools)
        first = start + MASK[plan.grade][board[:, start:]].argmax(axis=1)
        area = A[board]
        largest = area.max(1)
        w[area[np.arange(len(w)), first] != largest] = -np.inf
        w -= np.log((area == largest[:, None]).sum(1))
    if not np.isfinite(w).any():
        raise Miss('没有采到同时满足单件和占格线索的组合')


def score(e, board, w, area, money, locked, plans, legacy):
    """Unlocated random reveals have likelihood matches / tied candidates.

    For a conditional proposal that ratio is already in the weights. Protect
    one matching price during subtotal fitting, leaving other ties adjustable.
    """
    for key in KEYS:
        if key not in e.known:
            continue
        rank = area if key == 8402 else Q[board]
        peak = rank == rank.max(1)[:, None]
        match = peak & ((area if key == 8106 else money) == e.known[key])
        hits = match.sum(1)
        if legacy:
            w += np.log(.002 + hits / peak.sum(1))
            continue
        w[hits == 0] = -np.inf
        if not any(plan.key == key for plan in plans):
            w += np.log(np.maximum(hits, 1) / peak.sum(1))
        if key != 8106:
            rows = np.flatnonzero(hits)
            locked[rows, match[rows].argmax(axis=1)] = True


def describe(plans):
    for plan in plans:
        name = {8106: '最高品质单件占格', 8401: '最高品质单价', 8402: '最大占格单价'}[plan.key]
        note = f'{name}需由未揭示的 {plan.grade} 级藏品满足'
        if plan.total_area:
            note += f'，其余未揭示的 S 级合计 {plan.remaining_area} 格'
        yield note
