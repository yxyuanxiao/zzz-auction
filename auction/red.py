"""Exact Z-tier price and footprint support, followed by conditional draws.

No empirical cut-off on the number of Z items. Items can repeat. Only the Z
constraints are exact here; geometry and intersecting groups belong to the
joint model.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import gcd, log
from typing import Optional

import numpy as np

from .catalog import A, MASK, V
from .averages import rounded_total

RED = MASK["Z"]
UNIT = gcd(*map(int, V[RED]))  # 50,000 for the 3.4 catalogue
PRICE = (V / UNIT).astype(int)


@dataclass
class Support:
    counts: list
    targets: dict  # count -> price in UNITs or None for an unconstrained price
    area: Optional[int]
    areas_by_count: dict


def _target(facts, count):
    total = facts.get("total")
    if "avg" in facts:
        candidate = rounded_total(facts["avg"],count,UNIT)
        if candidate is None:
            return -1
        if total is not None and candidate != total:
            return -1
        total = candidate
    if total is None:
        return None
    return total // UNIT if total % UNIT == 0 else -1


def _choices(mask):
    return {(int(a), int(v)) for a, v in zip(A[mask & RED], PRICE[mask & RED])}


def prepare(e):
    """Bit b in states[n, area] indicates an attainable price b * UNIT."""
    facts = e.groups.get("Z", {})
    if not facts:
        return None
    visible = [mask & e.allowed for mask in e.pools]
    if any(not mask.any() for mask in visible):
        raise ValueError("已见藏品与允许的候选冲突")
    hidden = e.hidden & e.allowed
    cap = e.hi - sum(int(A[m].min()) for m in visible if not (m & RED).any())
    cells = min(cap, facts.get("area", cap))
    nmax = min(cells, facts.get("count", cells))
    if "total" in facts:
        nmax = min(nmax, facts["total"] // int(V[RED].min()))
    total_count = e.known.get(8201, e.hi)
    unseen = total_count - len(visible)
    if unseen < 0:
        raise ValueError("已见藏品多于总件数")
    targets = {n: _target(facts, n) for n in range(nmax+1)}
    states = {(0, 0): 1}

    def step(before, choices, optional=False):
        after = before.copy() if optional else {}
        for (n, a), bits in before.items():
            if n >= nmax:
                continue
            for size, price in choices:
                if a + size <= cells:
                    key = n+1, a+size
                    after[key] = after.get(key, 0) | (bits << price)
        return after

    # A visible slot that might be non-red contributes a no-op branch.
    for mask in visible:
        if (mask & RED).any():
            states = step(states, _choices(mask), bool((mask & ~RED).any()))
    hidden_choices = _choices(hidden)
    counts, areas, totals = set(), set(), 0
    areas_by_count = defaultdict(int)
    work = 0
    for extra in range(min(unseen, nmax)+1):
        if not states:
            break
        if 8201 not in e.known or extra == unseen or (hidden & ~RED).any():
            for (n, a), bits in states.items():
                if n != facts.get("count", n) or a != facts.get("area", a):
                    continue
                if n == 0 and e.known.get(8001) == "Z":
                    continue
                # At least one cell per non-red item when the overall count is known.
                if 8201 in e.known and a + total_count - n > e.hi:
                    continue
                goal = targets[n]
                if 'per_cell' in facts:
                    value = rounded_total(facts['per_cell'],a,UNIT)
                    if value is None or (goal is not None and value!=goal*UNIT):
                        continue
                    goal = value//UNIT
                if goal is not None:
                    if goal < 0 or goal >= bits.bit_length():
                        continue
                    bits &= 1 << goal
                if bits:
                    counts.add(n)
                    areas.add(a)
                    areas_by_count[n] |= 1 << a
                    totals |= bits
        if not hidden_choices or extra == unseen or extra == nmax:
            break
        work += len(states) * len(hidden_choices)
        if work > 1_000_000:
            e.deductions.append("红色候选组合过多，本次仅做线性约束与近似采样")
            return None
        states = step(states, hidden_choices)
    if not counts:
        raise ValueError("Z 级件数、占格和价格无法由图鉴组合得到，请核对红色线索")
    inferred = {}
    if len(counts) == 1:
        inferred["count"] = min(counts)
    if len(areas) == 1:
        inferred["area"] = min(areas)
    if totals & (totals-1) == 0:
        inferred["total"] = (totals.bit_length()-1) * UNIT
    names = {"count": "件数", "area": "占格", "total": "总价"}
    for key, value in inferred.items():
        if key not in facts:
            facts[key] = value
            e.deductions.append(f"红色图鉴组合唯一确定{names[key]}为 {value:,}")
    if len(counts) > 1:
        span = "、".join(map(str, sorted(counts))) if len(counts) <= 8 else f"{min(counts)} 至 {max(counts)}"
        e.deductions.append(f"红色可行件数范围为 {span}")
    return Support(sorted(counts), {n: _target(facts, n) for n in counts}, facts.get("area"),
                   dict(areas_by_count))


def _draw_slots(board, rows, cols, pools, price, area, w, p, rng):
    """Group equal (price, area) outcomes, sample paths by suffix probability."""
    slots = []
    for pool in pools:
        ids = np.flatnonzero(pool & RED & (p > 0))
        if not len(ids):
            w[rows] = -np.inf
            return
        prices = PRICE[ids] if price is not None else np.zeros_like(ids)
        areas = A[ids] if area is not None else np.zeros_like(ids)
        slots.append((ids, prices, areas, p[ids] / p[ids].sum()))

    # suffix[i][v, a] is the probability that slots i..end jointly contribute
    # v price units and a cells. Unconstrained dimensions collapse to length 1.
    vgoal, agoal = price or 0, area or 0
    # For extreme manual inputs, keep the exact support check but use the
    # original independent draws as rejection sampling instead of allocating
    # an unbounded probability table. No inexact row receives positive mass.
    if len(slots) * (vgoal+1) * (agoal+1) > 4_000_000:
        chosen = board[rows[:, None], cols]
        if price is not None:
            w[rows[PRICE[chosen].sum(axis=1) != price]] = -np.inf
        if area is not None:
            w[rows[A[chosen].sum(axis=1) != area]] = -np.inf
        return
    suffix = [None] * (len(slots) + 1)
    suffix[-1] = np.ones((1, 1))
    for i in reversed(range(len(slots))):
        _, prices, areas, prob = slots[i]
        grouped = defaultdict(float)
        for v, a, chance in zip(prices, areas, prob):
            grouped[v, a] += chance
        rest = suffix[i+1]
        nv = min(vgoal + 1, rest.shape[0] + prices.max())
        na = min(agoal + 1, rest.shape[1] + areas.max())
        table = np.zeros((nv, na))
        for (v, a), chance in grouped.items():
            if v >= nv or a >= na:
                continue
            dest = table[v:v+rest.shape[0], a:a+rest.shape[1]]
            dest += chance * rest[:dest.shape[0], :dest.shape[1]]
        suffix[i] = table
    if (vgoal >= suffix[0].shape[0] or agoal >= suffix[0].shape[1]
            or suffix[0][vgoal, agoal] <= 0):
        w[rows] = -np.inf
        return
    w[rows] += log(suffix[0][vgoal, agoal])

    # Rows with the same outstanding subtotal use the same conditional CDF.
    remaining = np.full(len(rows), vgoal * (agoal+1) + agoal)
    for i, (ids, prices, areas, prob) in enumerate(slots):
        states, inverse = np.unique(remaining, return_inverse=True)
        v, a = np.divmod(states[:, None], agoal+1)
        dv, da = v-prices, a-areas
        rest = suffix[i+1]
        valid = (dv >= 0) & (da >= 0) & (dv < rest.shape[0]) & (da < rest.shape[1])
        weights = np.zeros(dv.shape)
        weights[valid] = rest[dv[valid], da[valid]]
        cdf = np.cumsum(weights * prob, axis=1)
        cdf /= cdf[:, -1:]
        sample = (cdf[inverse.ravel()] <= rng.random((len(rows), 1))).sum(axis=1)
        board[rows, cols[:, i]] = ids[sample]
        remaining -= prices[sample] * (agoal+1) + areas[sample]


def condition(e, board, w, p, rng):
    """Redraw only Z items, preserving grade, visible slots and category exclusions."""
    support = e.red
    if support is None:
        return
    red = RED[board]
    count = red.sum(axis=1)
    w[~np.isin(count, support.counts)] = -np.inf
    size = len(e.pools)
    for n in np.unique(count[np.isfinite(w)]):
        price = support.targets[n]
        if not n or (price is None and support.area is None):
            continue
        rows = np.flatnonzero((count == n) & np.isfinite(w))
        cols = np.nonzero(red[rows])[1].reshape(len(rows), n)
        # Anonymous hidden slots share one pool, independently of their absolute column.
        patterns, inverse = np.unique(np.minimum(cols, size), axis=0, return_inverse=True)
        for group, pattern in enumerate(patterns):
            take = inverse.ravel() == group
            pools = [(e.pools[j] if j < size else e.hidden) & e.allowed for j in pattern]
            _draw_slots(board, rows[take], cols[take], pools, price, support.area, w, p, rng)
