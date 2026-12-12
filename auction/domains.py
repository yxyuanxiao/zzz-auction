"""Necessary discrete constraints on non-Z groups before the LP relaxation.

The bit at position a in a count's mask denotes a reachable area. A visible
slot forced into a group contributes its own catalogue choices exactly once.
Ambiguous slots share a union pool with the hidden items. This relaxes their
multiplicity, so pruning can never depend on the observed drop frequencies.
"""
from functools import lru_cache
from math import gcd

import numpy as np

from .catalog import A, CATS, GRADES, MASK, SIZES, V
from .averages import price_step, rounded_total


def _bits(x):
    while x:
        bit = x & -x
        yield bit.bit_length() - 1
        x -= bit


def possible_areas(by_count):
    bits = 0
    for areas in by_count.values():
        bits |= areas
    return _bits(bits)


def _span(lo, hi):
    return (1 << (hi + 1)) - (1 << lo) if lo <= hi else 0


def _extend(bits, shifts):
    out = 0
    for shift in shifts:
        out |= bits << shift
    return out


@lru_cache(maxsize=2048)
def _slot(key):
    mask = np.frombuffer(key, dtype=np.bool_)
    pairs = tuple(set(zip(map(int, V[mask]), map(int, A[mask]))))
    prices = sorted({p for p, _ in pairs})
    diffs = tuple(p - prices[0] for p in prices)
    return pairs, tuple({a for _, a in pairs}), prices[0], prices[-1], gcd(*diffs), diffs


def _small(slots, total, area):
    """Exact joint price/area support using halves of at most two items."""
    def half(parts):
        sums = {(0, 0)}
        for slot in parts:
            sums = {(p + v, a + b) for p, a in sums for v, b in slot[0]}
        return sums

    mid = len(slots) // 2
    left, right = half(slots[:mid]), half(slots[mid:])
    if total is not None:
        by_price = {}
        for value, size in right:
            by_price[value] = by_price.get(value, 0) | (1 << size)
        cells = 0
        for value, size in left:
            cells |= by_price.get(total - value, 0) << size
        return cells, total
    bounds = {}
    for value, size in right:
        lo, hi = bounds.get(size, (value, value))
        bounds[size] = min(lo, value), max(hi, value)
    prices = set()
    for value, size in left:
        prices.update(value + v for v in bounds.get(area - size, ()))
        if len(prices) > 1:
            break
    return (1 << area if prices else 0), next(iter(prices)) if len(prices) == 1 else None


def _price_support(slots, targets, domain):
    """Check joint sums when compact, then marginal sums, then gcd bounds."""
    if not targets:
        return
    slots = slots[:max(targets)]
    unit = gcd(*(s[4] for s in slots))
    if not unit:
        return
    limit = max(max(options) for options in targets.values()) // unit
    # Pack all attainable areas of each price in one block. No carry between
    # prices: even the sum of all maximal item sizes fits in one block.
    width = 1 + sum(max(slot[1]) for slot in slots)
    budget = 60_000_000
    joint = (limit + 1) * width * sum(len(slot[0]) for slot in slots) <= budget
    if not joint:
        width = 1
    # Bound bitset work, never the number or value of admissible items.
    if (limit + 1) * sum(len(slot[5]) for slot in slots) > budget:
        return
    cap = (1 << ((limit + 1) * width)) - 1
    block = (1 << width) - 1
    reachable = 1
    for n, slot in enumerate(slots, 1):
        if joint:
            shifts = ((v - slot[2]) // unit * width + a for v, a in slot[0] if v - slot[2] <= limit * unit)
        else:
            shifts = (v // unit for v in slot[5] if v <= limit * unit)
        reachable = _extend(reachable, shifts) & cap
        if n not in targets:
            continue
        cells, total = domain[n]
        keep = 0
        for delta,areas in targets[n].items():
            hits = (reachable >> (delta // unit * width)) & block
            if hits:
                keep |= (areas & hits) if joint else areas
        if not keep:
            del domain[n]
        else:
            domain[n] = (cells & keep, total)


def _label(scope):
    if scope is None:
        return "其余藏品"
    if isinstance(scope, int):
        return f"{scope} 格藏品"
    return f"{scope} 级藏品" if scope in GRADES else scope


def _group(e, scope, mask, visible, hidden, free_count):
    facts = e.groups.get(scope, {})
    fixed, optional = [], 0
    extra = (hidden & mask) if free_count else np.zeros_like(mask)
    for pool in visible:
        if not (pool & ~mask).any():
            fixed.append(_slot(pool.tobytes()))
        elif (pool & mask).any():
            optional += 1
            extra |= pool & mask
    if free_count and (hidden & mask).any():
        if 8201 in e.known and not (hidden & ~mask).any():
            fixed.extend([_slot(hidden.tobytes())] * free_count)
        else:
            optional += free_count
    required = len(fixed)
    top = min(required + optional, facts.get("count", e.hi), facts.get("area", e.hi), e.hi)
    slots = fixed + ([_slot(extra.tobytes())] * (top - required) if top > required else [])
    area = int(facts["area"]) if "area" in facts else None
    area_mask = cap = _span(0, e.hi)
    if area is not None:
        area_mask = 1 << area if 0 <= area <= e.hi else 0
    if scope=='全箱':
        area_mask &= _span(e.lo,e.hi)
    avg = facts.get("avg")
    red_counts = getattr(getattr(e, "red", None), "counts", None) if scope == "Z" else None
    unit = price_step(scope) if scope is not None else 50
    cell_prices = None
    if 'per_cell' in facts:
        cell_prices = [rounded_total(facts['per_cell'],a,unit) for a in range(e.hi+1)]
    domain, targets = {}, {}
    possible = 1
    lower = upper = step = 0
    for n in range(top + 1):
        if n:
            _, sizes, minimum, maximum, diff, _ = slots[n - 1]
            possible = _extend(possible, sizes) & cap
            if not possible:
                break
            lower += minimum
            upper += maximum
            step = gcd(step, diff)
        if n < required or n != facts.get("count", n) or (red_counts and n not in red_counts):
            continue
        if not n and scope is not None and scope == e.known.get(8001):
            continue
        cells = possible & area_mask
        if red_counts:
            cells &= e.red.areas_by_count[n]
        if not cells:
            continue
        total = facts.get("total")
        if avg is not None:
            t = rounded_total(avg,n,unit)
            if t is None or (total is not None and t != total):
                continue
            total = t
        if cell_prices is not None:
            # Current n must support a single pair (area, price) consistent
            # with both displayed averages, when both are available.
            prices = {}
            valid_cells = 0
            for a in _bits(cells):
                v = cell_prices[a]
                if v is None or (total is not None and v!=total):
                    continue
                if lower<=v<=upper and (not step or (v-lower)%step==0):
                    if 0<n<=4 and not (_small(slots[:n],v,a)[0] & (1<<a)):
                        continue
                    valid_cells |= 1 << a
                    prices[v-lower] = 1 << a
            if not valid_cells:
                continue
            cells = valid_cells
            if len(prices)==1:
                total = next(iter(prices))+lower
            if n>4 and step and scope!='Z':
                targets[n] = prices
        if total is not None:
            if not lower <= total <= upper or (step and (total - lower) % step):
                continue
        elif lower == upper:
            total = lower
        if cell_prices is None and scope not in (None, "Z") and n and (total is not None or area is not None):
            if n <= 4:
                exact, total = _small(slots[:n], total, area)
                cells &= exact
                if not cells:
                    continue
            elif total is not None and step:
                targets[n] = {total-lower:cells}
        domain[n] = (cells, total)
    _price_support(slots, targets, domain)
    if not domain:
        raise ValueError(f"{_label(scope)}的件数、占格和价格无法由已见藏品与图鉴组合得到")
    return domain


def _project(domain, axis):
    if axis == "count":
        return sum(1 << n for n in domain)
    bits = 0
    for n, (areas, _) in domain.items():
        bits |= areas >> n if axis == "slack" else areas
    return bits


def _combine(masks, cap):
    sums = 1
    for mask in masks:
        sums = _extend(sums, _bits(mask)) & cap
    return sums


def _prune(groups, axis, totals, cap):
    """Enforce additive support across disjoint siblings, never across axes."""
    changed = False
    masks = [_project(d, axis) for d in groups]
    for i, domain in enumerate(groups):
        rest = _combine(masks[:i] + masks[i + 1:], cap)
        valid = sum(1 << k for k in _bits(masks[i]) if (rest << k) & totals)
        if not valid:
            raise ValueError("分组件数与总件数、占格或已见藏品不相容")
        if valid == masks[i]:
            continue
        changed = True
        for n, (areas, value) in list(domain.items()):
            if axis == "count":
                if not (valid >> n) & 1:
                    del domain[n]
            else:
                keep = areas & (valid << n if axis == "slack" else valid)
                if keep:
                    domain[n] = (keep, value)
                else:
                    del domain[n]
    return changed


def tighten(e):
    """Return sorted count candidates, adding only consequences common to all."""
    if not e.groups:
        return {}
    allowed = e.allowed & (A > 0)
    for scope, facts in e.groups.items():
        if any(facts.get(k) == 0 for k in ("avg", "count", "total", "area")):
            allowed &= ~MASK[scope]
    visible = [p & allowed for p in e.pools]
    hidden = e.hidden & allowed
    count = int(e.known[8201]) if 8201 in e.known else None
    if any(not p.any() for p in visible) or (count is not None and not len(visible) <= count <= e.hi):
        raise ValueError("已见藏品与可用图鉴或全箱件数冲突")
    free_count = (count if count is not None else e.hi) - len(visible)
    if free_count < 0 or (count is not None and free_count and not hidden.any()):
        raise ValueError("剩余空间不支持给定件数")
    domains, families = {}, []
    if '全箱' in e.groups:
        whole = _group(e,'全箱',MASK['全箱'],visible,hidden,free_count)
        domains['全箱'] = whole
        families.append([whole])
    for family in (GRADES, CATS, SIZES):
        groups, other = [], allowed.copy()
        for scope in family:
            if scope not in e.groups:
                continue
            d = _group(e, scope, MASK[scope], visible, hidden, free_count)
            groups.append(d)
            domains[scope] = d
            other &= ~MASK[scope]
        if groups:
            if other.any():
                groups.append(_group(e, None, other, visible, hidden, free_count))
            families.append(groups)

    # The complementary area minus count captures the space left after
    # assigning one cell per object, even when neither marginal alone suffices.
    cap = _span(0, e.hi)
    axes = {"count": 1 << count if count is not None else _span(max(1, len(visible)), e.hi),
            "area": _span(e.lo, e.hi)}
    if 8002 in e.known:
        axes["area"] = sum(1 << a for a in _bits(axes["area"])
                           if rounded_total(e.known[8002], a) is not None)
    if count is not None:
        axes["slack"] = _span(max(0, e.lo - count), e.hi - count)
    for _ in range(5):
        changed = False
        for axis, limits in axes.items():
            for groups in families:
                limits &= _combine([_project(d, axis) for d in groups], cap)
            for groups in families:
                changed |= _prune(groups, axis, limits, cap)
        if not changed:
            break

    e.areas_by_count = {}
    for scope, domain in domains.items():
        facts = e.groups[scope]
        areas = _project(domain, "area")
        e.areas_by_count[scope] = {n:bits for n,(bits,_) in domain.items()}
        if 'per_cell' in facts:
            values = {rounded_total(facts['per_cell'],a,price_step(scope)) for a in _bits(areas)}
        else:
            values = {value for _, value in domain.values()}
        derived = {}
        if len(domain) == 1:
            derived["count"] = next(iter(domain))
        if len(values) == 1 and None not in values:
            derived["total"] = values.pop()
        if not areas & (areas - 1):
            derived["area"] = areas.bit_length() - 1
        names = {"count": "件数", "total": "总价", "area": "占格"}
        notes = [f"{names[k]} {v:,}" for k, v in derived.items() if k not in facts and v]
        facts.update(derived)
        if notes:
            e.deductions.append(f"{_label(scope)}可确定" + "、".join(notes))
        if 1 < len(domain) <= 6 and "total" in facts and "avg" not in facts:
            e.deductions.append(f"{_label(scope)}候选件数为 " + "、".join(map(str, sorted(domain))))
    return {key: sorted(domain) for key, domain in domains.items()}
