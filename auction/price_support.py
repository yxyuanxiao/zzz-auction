"""Price deductions from pre-auction evidence only.

For a fixed count/total, every compulsory outline has a price domain.
Unknown slots can reuse the union of all eligible prices. This relaxation
may admit impossible solutions, but cannot discard a valid assignment.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import gcd

import numpy as np

from .catalog import A, GRADES, ITEMS, MASK, Q, SHAPE, V
from .redundancy import label


@lru_cache(maxsize=1024)
def _prices(key):
    return tuple(sorted(set(map(int, V[np.frombuffer(key, dtype=bool)]))))


def _support(options, total, budget=3_000_000):
    """Return supported prices and unique prefix sums, or None if impossible.

    options contains sorted, nonempty price tuples. If the work bound is
    exceeded, retain all prices allowed by interval arithmetic.
    """
    low = sum(vals[0] for vals in options)
    high = sum(vals[-1] for vals in options)
    if not low <= total <= high:
        return None
    residual = total - low
    # Repeated hidden slots usually share hundreds of possible prices.
    # Restrict their identical domain once per branch.
    clipped = {}
    bounded = []
    for vals in options:
        if vals not in clipped:
            clipped[vals] = tuple(v for v in vals if v - vals[0] <= residual and
                                  vals[-1] - v <= high - total)
        bounded.append(clipped[vals])
    if not all(bounded):
        return None
    bases = [vals[0] for vals in bounded]
    residual = total - sum(bases)
    if residual < 0:
        return None
    unit = gcd(*(v - vals[0] for vals in clipped.values() for v in vals))
    if residual and (not unit or residual % unit):
        return None
    goal = residual // (unit or 1)
    unique = {0: 0, len(bounded): total}
    if (goal + 1) * sum(map(len, bounded)) > budget:
        return bounded, unique, False
    # Bit k means that the first i slots can cost sum(bases[:i]) + k * unit.
    cap = (1 << (goal + 1)) - 1
    prefix = [1]
    shifts = []
    for vals in bounded:
        steps = [(v, (v - vals[0]) // (unit or 1)) for v in vals if v - vals[0] <= residual]
        bits = 0
        for _, offset in steps:
            bits |= prefix[-1] << offset
        shifts.append(steps)
        prefix.append(bits & cap)
    need = 1 << goal
    if not prefix[-1] & need:
        return None
    subtotal = sum(bases)
    for i in reversed(range(len(bounded))):
        before = 0
        keep = []
        for price, offset in shifts[i]:
            viable = prefix[i] & (need >> offset)
            if viable:
                before |= viable
                keep.append(price)
        bounded[i] = tuple(keep)
        need = before
        subtotal -= bases[i]
        if not need & (need - 1):
            unique[i] = subtotal + (need.bit_length() - 1) * unit
    return bounded, unique, True


@dataclass
class Branch:
    count: int
    total: int
    visible: dict
    extra: tuple
    subtotals: dict
    exact_sum: bool


def _targets(e, scope):
    facts = e.groups[scope]
    for count in e.counts[scope]:
        if scope in e.domains and count not in e.domains[scope]:
            continue
        total = e.domains.get(scope, {}).get(count, facts.get('total'))
        if scope in e.cell_domains:
            areas = e.areas_by_count[scope][count]
            for cells, price in e.cell_domains[scope].items():
                if (areas >> cells) & 1 and (total is None or total == price):
                    yield count, price
        elif total is not None:
            yield count, total


def _branches(e, scope, pools, hidden, cuts, targets):
    group = MASK[scope]
    room = e.known.get(8201, e.hi) - len(pools)
    extra = hidden & group if room else np.zeros_like(group)
    capacity = room if extra.any() else 0
    fixed = {}
    for i, p in enumerate(pools):
        if not (p & ~group).any():
            fixed[i] = _prices(p.tobytes())
        elif (p & group).any():
            extra |= p & group
            capacity += 1
    more = _prices(extra.tobytes())
    # A known subtotal shared by a category and a grade is charged once.
    # Apply only disjoint cuts, and never remove the corresponding outlines
    # from the original number of mandatory items.
    covered, debit = set(), 0
    for indices, price in cuts.items():
        if indices <= fixed.keys() and not covered.intersection(indices):
            covered.update(indices)
            debit += price
    order = [i for i in fixed if i not in covered]
    grades = {i: int(Q[pools[i]][0]) if np.ptp(Q[pools[i]]) == 0 else -1 for i in order}
    order.sort(key=grades.get)
    for n, total in targets:
        missing = n - len(fixed)
        if not 0 <= missing <= capacity:
            continue
        budget = min(3_000_000, 24_000_000 // len(targets))
        support = _support([fixed[i] for i in order] + [more] * missing, total - debit, budget)
        if support is None:
            continue
        kept, prefix, exact = support
        visible = {**fixed, **dict(zip(order, kept))}
        subtotals = {}
        if not missing and not covered and scope not in tuple(GRADES):
            for j, q in enumerate(GRADES):
                indices = [k for k, i in enumerate(order) if grades[i] == j]
                if not indices:
                    continue
                a, b = indices[0], indices[-1] + 1
                if a in prefix and b in prefix:
                    subtotals[q] = (frozenset(order[a:b]), prefix[b] - prefix[a])
        yield Branch(n, total, visible, kept[-1] if missing else (), subtotals, exact)


@dataclass
class Deductions:
    pools: list
    hidden: np.ndarray
    branches: dict


def deduce(e, passes=3):
    """Narrow copies of Evidence masks without changing the live solver.

    Within a scope take the UNION across count/total branches. Intersect
    across scopes, then revisit groups whose membership may have changed.
    A finite pass limit only weakens propagation.
    """
    pools = [p & e.allowed for p in e.pools]
    hidden = e.hidden & e.allowed
    targets = {s: sorted(set(_targets(e, s))) for s, f in e.groups.items()
               if f.keys() & {'avg', 'total', 'per_cell'}}
    # An unconstrained whole-box per-cell average may have thousands of
    # pairs. Keep its existing joint domain instead of truncating branches.
    groups = [s for s, pairs in targets.items() if len(pairs) <= 160]
    cuts = {q: {} for q in GRADES}
    groups.sort(key=lambda s: s in cuts)
    branches = {}
    for _ in range(passes):
        changed = False
        for scope in groups:
            rows = list(_branches(e, scope, pools, hidden, cuts.get(scope, {}), targets[scope]))
            if not rows:
                raise ValueError(f'{scope} 没有可行的逐件价格组合')
            branches[scope] = rows
            for q, pair in rows[0].subtotals.items():
                indices, amount = pair
                if all(row.subtotals.get(q) == pair for row in rows) and indices not in cuts[q]:
                    cuts[q][indices] = amount
                    changed = True
            optional = {v for row in rows for v in row.extra}
            allow = ~MASK[scope] | np.isin(V, list(optional))
            if (hidden & ~allow).any():
                hidden &= allow
                changed = True
            for i, p in enumerate(pools):
                if not (p & MASK[scope]).any():
                    continue
                mask = allow
                if i in rows[0].visible:
                    mask = np.isin(V, list({v for row in rows for v in row.visible[i]}))
                if (p & ~mask).any():
                    p &= mask
                    changed = True
                    if not p.any():
                        raise ValueError(f'{scope} 排除了第 {i+1} 件的所有候选')
        if not changed:
            break
    return Deductions(pools, hidden, branches)


def _project(e, scope, branches, between, idx):
    """Intersect count, count/area and average tables with surviving branches."""
    counts = sorted({b.count for b in branches})
    totals = {b.total for b in branches}
    facts = e.groups[scope]
    if e.counts[scope] != counts:
        removed = sorted(set(e.counts[scope]) - set(counts))
        detail = '、'.join(map(str, removed)) if len(removed) <= 6 else f'{len(removed)} 种取值'
        e.deductions.append(f'{label(scope)}逐件配价排除件数 {detail}，剩余 {counts[0]} 至 {counts[-1]} 件')
        e.counts[scope] = counts
        between(MASK[scope][idx].astype(int), counts[0], counts[-1])
    if len(counts) == 1:
        facts['count'] = counts[0]
    if len(totals) == 1 and 'total' not in facts:
        amount = facts['total'] = next(iter(totals))
        between(V[idx] * MASK[scope][idx], amount, amount)
        e.deductions.append(f'{label(scope)}逐件配价确定总价 {amount:,}')
    if scope in e.domains:
        e.domains[scope] = {n: e.domains[scope][n] for n in counts}
    by_count = e.areas_by_count[scope]
    e.areas_by_count[scope] = {n: by_count[n] for n in counts}
    if scope in e.cell_domains:
        cells = {a: price for a, price in e.cell_domains[scope].items() if price in totals}
        e.cell_domains[scope] = cells
        valid = {n: 0 for n in counts}
        for b in branches:
            valid[b.count] |= sum(1 << a for a, v in cells.items() if v == b.total)
        e.areas_by_count[scope] = {n: by_count[n] & valid[n] for n in counts}
        between(A[idx] * MASK[scope][idx], min(cells), max(cells))
        if len(cells) == 1:
            facts['area'] = next(iter(cells))


def apply(e, parts, idx, between):
    """Propagate exact consequences to the LP, proposals and clue ranking."""
    d = deduce(e)
    for i, (before, after) in enumerate(zip(e.pools, d.pools)):
        if not (before & e.allowed & ~after).any():
            continue
        item = e.state['items'][i]
        loc = f"({item['x']},{item['y']})" if i in e.grid.placed else f'第 {i+1} 件'
        prices = _prices(after.tobytes())
        if len(prices) == 1 and np.ptp(V[before & e.allowed]):
            e.deductions.append(f'逐件配价确定 {loc} 价值 {prices[0]:,} 币')
        elif (before & MASK['Z']).any() and not (after & MASK['Z']).any():
            e.deductions.append(f'逐件配价排除 {loc} 为 Z 级')
    removed = e.hidden & ~d.hidden
    sizes = [str(a) for a in sorted(set(A[removed & MASK['Z']]))
             if not (d.hidden & MASK['Z'] & (A == a)).any()]
    if sizes:
        e.deductions.append('根据分组金额，暗区排除 ' + '、'.join(sizes) + ' 格 Z 级藏品')
    e.pools, e.hidden = d.pools, d.hidden
    offsets = np.cumsum(list(map(len, parts)))
    for scope, rows in d.branches.items():
        _project(e, scope, rows, between, idx)
        for q, pair in rows[0].subtotals.items():
            indices, price = pair
            if len(indices) < 2 or not all(r.subtotals.get(q) == pair for r in rows):
                continue
            if all(np.ptp(V[e.pools[i]]) == 0 for i in indices):
                continue
            row = np.zeros(len(idx))
            for i in indices:
                sl = slice(offsets[i], offsets[i+1])
                row[sl] = V[idx[sl]]
            between(row, price, price)
            e.deductions.append(f'{label(scope)}中已知的 {len(indices)} 件 {q} 级合计 {price:,} 币')
        total = e.groups[scope].get('total')
        if total and scope in tuple(GRADES):
            odd = MASK[scope] & (V % 100 == 50)
            if odd.sum() == 1:
                name = ITEMS[int(np.flatnonzero(odd)[0])]['name']
                parity = '奇数' if total % 100 else '偶数'
                absent = not d.hidden[odd].any() and not any(p[odd].any() for p in d.pools)
                text = '已排除' if absent else f'件数为{parity}'
                e.deductions.append(f'{scope} 级总价尾数约束，{name}{text}')
    if e.red:
        e.red.counts = e.counts['Z']
    if '全箱' in e.groups and 'count' in e.groups['全箱']:
        e.known[8201] = e.groups['全箱']['count']


def reserve(e):
    """Reserve a proved unseen item once, never assigning a board position.

    The new slot is only used for sampling and packing. A candidate that
    might belong to an existing ambiguous outline must not be added.
    """
    for scope, facts in e.groups.items():
        if not facts.get('total') or not facts.get('count'):
            continue
        group = MASK[scope]
        members = [p for p in e.pools if (p & group).any()]
        if len(members) + 1 != facts['count'] or any((p & ~group).any() for p in members):
            continue
        pool = e.hidden & group
        if not pool.any() or any(np.ptp(arr[pool]) for arr in (V, Q, SHAPE)):
            continue
        i = int(np.flatnonzero(pool)[0])
        item = ITEMS[i]
        e.pools.append(pool)
        e.hidden &= ~group
        e.deductions.append(f"{label(scope)}另有 1 件未定位藏品，{item['q']} 级 "
                            f"{item['w']}×{item['h']}，价值 {item['price']:,} 币")


def plans(e):
    """Plan disjoint, affordable joint draws for fully accounted groups.

    Subtract the minimum of each slot and divide by the common step. Only
    variable-price slots need to be drawn together. Shared constants can
    occur in several groups. Never disturb the dedicated exact Z sampler.
    """
    used = set()
    for scope, facts in e.groups.items():
        if not facts.get('total') or not facts.get('count'):
            continue
        group = MASK[scope]
        members = [i for i, p in enumerate(e.pools) if (p & group).any()]
        if len(members) != facts['count'] or any((e.pools[i] & ~group).any() for i in members):
            continue
        indices = [i for i in members if np.ptp(V[e.pools[i]])]
        if not indices or used.intersection(indices):
            continue
        if e.red and any((e.pools[i] & MASK['Z']).any() for i in indices):
            continue
        residual = facts['total'] - sum(int(V[e.pools[i]].min()) for i in members)
        ids = [np.flatnonzero(e.pools[i]) for i in indices]
        diffs = [(V[j] - V[j].min()).astype(int) for j in ids]
        unit = gcd(*(int(v) for delta in diffs for v in delta))
        if residual < 0 or residual % unit:
            raise ValueError(f'{label(scope)}逐件价格与总价冲突')
        goal = residual // unit
        if (goal + 1) * sum(map(len, ids)) > 1_000_000:
            continue
        used.update(indices)
        yield indices, ids, [d // unit for d in diffs], goal


def draw_joint(plans, fixed, mass, rng):
    """Condition independent catalogue draws on exact subtotals.

    The suffix table gives the probability of completing each remainder.
    Use probabilities per ID so equally priced items keep their prior odds.
    """
    for indices, ids, shifts, goal in plans:
        probs = [mass[j] / mass[j].sum() for j in ids]
        suffix = [None] * (len(ids) + 1)
        suffix[-1] = np.ones(1)
        for i in reversed(range(len(ids))):
            rest = suffix[i+1]
            table = np.zeros(min(goal + 1, len(rest) + int(shifts[i].max())))
            for k, chance in zip(shifts[i], probs[i]):
                if k < len(table):
                    dest = table[k:k+len(rest)]
                    dest += chance * rest[:len(dest)]
            suffix[i] = table
        if goal >= len(suffix[0]) or not suffix[0][goal]:
            raise ValueError('已见藏品无法组成给定总价，请核对线索')
        remaining = np.full(len(fixed), goal)
        for i, col in enumerate(indices):
            rest = suffix[i+1]
            # Bound scratch memory independently of the live retry size.
            batch = max(1, 200_000 // len(ids[i]))
            for start in range(0, len(fixed), batch):
                part = slice(start, start + batch)
                left = remaining[part]
                values, inverse = np.unique(left, return_inverse=True)
                delta = values[:, None] - shifts[i]
                weights = np.zeros(delta.shape)
                valid = (delta >= 0) & (delta < len(rest))
                weights[valid] = rest[delta[valid]]
                cdf = np.cumsum(weights * probs[i], axis=1)
                cdf /= cdf[:, -1:]
                take = (cdf[inverse.ravel()] <= rng.random((len(left), 1))).sum(axis=1)
                fixed[part, col] = ids[i][take]
                left -= shifts[i][take]


def parity(e, board, w):
    """For exact grade subtotals, an odd number of 50-ending prices adds 50."""
    for q in ('C', 'B'):
        target = e.groups.get(q, {}).get('total')
        if not target:
            continue
        odd = MASK[q] & (V % 100 == 50)
        matches = odd[board].sum(1) % 2 == (target // 50) % 2
        w[~matches] = -np.inf
        if not np.isfinite(w).any():
            raise ValueError(f'未采到符合 {q} 级总价尾数的组合，请复核线索')
