"""Exact geometric witnesses for a partially revealed 12×10 auction board.

The search obeys the catalogue orientations. A failed search and an exhausted
node budget have different meanings, including when conditioning the sampler.
"""
from functools import lru_cache

import numpy as np

from .catalog import GRADES, SHAPE


# Largest first resolves ties. Only the final 1×1 shape is implicit in DFS.
CODES = (43, 34, 33, 32, 23, 22, 12, 21, 11)
SIZES = tuple(divmod(code, 10) for code in CODES)
AREAS = tuple(w*h for w,h in SIZES)
FOOTPRINT = tuple(sum(((1 << w)-1) << (12*y) for y in range(h)) for w,h in SIZES)
RIGHT = sum(1 << i for i in range(11, 120, 12))
LEFT = RIGHT >> 11
BLACK = sum(1 << i for i in range(120) if (i//12+i%12)%2)
if hasattr(int, "bit_count"):
    pop = int.bit_count
else:
    # On Python 3.9 the fallback allocates a binary string. Search repeatedly
    # visits the same origin masks across distinct shape multisets.
    @lru_cache(16384)
    def pop(bits):  # Python 3.9
        return bin(bits).count("1")


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


@lru_cache(8192)
def origins(free):
    """One bit per valid top-left corner, with no horizontal wraparound."""
    horizontal = free & (free >> 1) & ~RIGHT
    vertical = free & (free >> 12)
    square = horizontal & (horizontal >> 12)
    wide = square & (square >> 1)
    tall = square & (square >> 12)
    nine = wide & (wide >> 12)
    return (nine & (nine >> 1), nine & (nine >> 12), nine,
            wide, tall, square, vertical, horizontal, free)


@lru_cache(256)
def prefix_minimum(used, low, high, budget=2500):
    """Lower bound on non-fixed pieces needed to cover the occupied prefix.

    Use every catalogue shape, ignoring identity, grade and unlocated items.
    A solution may extend past low, or leave holes after low. This relaxation
    can only *reduce* the minimum. A budget stop is never a proof.
    """
    required = (1 << low) - 1
    memo = {}

    def visit(free):
        nonlocal budget
        if not free & required:
            return 0
        if free in memo:
            return memo[free]
        if budget <= 0:
            return None
        budget -= 1
        # The first uncovered cell must start a new rectangle. Any earlier
        # origin is already occupied. A 1x1 always fits in this relaxation.
        first = free & -free
        pos = first.bit_length() - 1
        best = pop(free & required)
        for starts, shape in zip(origins(free), FOOTPRINT):
            if starts & first:
                rest = visit(free ^ (shape << pos))
                if rest is None:
                    return None
                best = min(best, 1 + rest)
                if best == 1:
                    break
        memo[free] = best
        return best

    return visit(((1 << high) - 1) & ~used)


def describe_minimum(e):
    """Show a conditional count bound without changing sampling or payments."""
    if not e.grid.placed or 8201 in e.known:
        return
    known = {q: e.counts[q][0] for q in GRADES
             if q in e.counts and len(e.counts[q]) == 1}
    if len(known) < 2:
        return
    extra = prefix_minimum(e.grid.used, e.lo, e.hi)
    if extra is None:
        return
    minimum = len(e.grid.placed) + extra
    remaining = [q for q in GRADES if q not in known]
    need = minimum - sum(known.values())
    if minimum <= len(e.pools) or need <= 0:
        return
    note = (f'若前 {e.lo} 格连续铺放，已定位 {len(e.grid.placed)} 件，'
            f'至少还要 {extra} 件，全箱至少 {minimum} 件')
    if remaining:
        unit = '合计' if len(remaining) > 1 else ''
        note += (f'。{"、".join(known)} 共 {sum(known.values())} 件，'
                 f'{"、".join(remaining)} {unit}至少 {need} 件')
    else:
        note += '。各品质件数之和不足，请核对读数'
    if note not in e.deductions:
        e.deductions.append(note)


def solve(free, counts, budget=600):
    """Return (list of (code, top-left index), visited nodes).

    False in place of the list proves infeasibility. None means undecided.
    'free' contains precisely the cells to fill and 'counts' follows CODES.
    """
    free = int(free)
    counts = list(counts)
    if len(counts)!=len(CODES) or min(counts)<0:
        raise ValueError("每种尺寸需要非负件数")
    if free < 0 or free >> 120 or sum(n*a for n,a in zip(counts,AREAS)) != pop(free):
        return False, 0
    # Only odd × odd rectangles can absorb a black/white imbalance.
    if abs(2*pop(free & BLACK)-pop(free)) > counts[2]+counts[-1]:
        return False, 0
    vertical, horizontal = origins(free)[6:8]
    isolated = free & ~(vertical | vertical << 12 | horizontal | horizontal << 1)
    if pop(isolated) > counts[-1]:
        return False, 0
    original = counts
    nodes = 0

    def visit(space):
        nonlocal nodes
        if not order:
            # Exact area conservation guarantees the right number of singles.
            placed.extend((11,pos) for pos in bits(space))
            return True
        if nodes >= stop:
            return None
        nodes += 1
        legal = origins(space)
        best = 121
        for i in order:
            choices = legal[i] & after[i]
            slack = pop(choices)-counts[i]
            if slack < 0:
                return False
            if slack < best:
                best, key, moves = slack, i, choices
        if mode or order[0]>=6:
            a,b = legal[6:8]
            if order[0]>=6:  # Only dominoes and singles remain.
                a = (a & after[6]) if counts[6] else 0
                b = (b & after[7]) if counts[7] else 0
            alone = space & ~(a | a<<12 | b | b<<1)
            if alone and pop(alone)>counts[-1]:
                return False
        # For identical pieces, ban all already tried origins along this
        # path. This is valid even when the next shape changes mid-search.
        old = after[key]
        counts[key] -= 1
        if not counts[key]:
            order.remove(key)
        if mode>=2:
            a = legal[key]
            l,r = a & ~((a<<1) & ~LEFT), a & ~((a>>1) & ~RIGHT)
            t,b = a & ~(a<<12), a & ~(a>>12)
            corners = (l|r) & (t|b)
            tight = ((l&r) | (t&b)) & corners
        for _ in range(best+1):
            candidates = ((moves&tight) or (moves&corners) or moves) if mode>=2 else moves
            if mode%2:
                pos = candidates.bit_length()-1
                bit = 1 << pos
            else:
                bit = candidates & -candidates
                pos = bit.bit_length()-1
            moves ^= bit
            after[key] = moves
            placed.append((CODES[key],pos))
            result = visit(space ^ (FOOTPRINT[key] << pos))
            if result is not False:
                return result
            placed.pop()
        if not counts[key]:
            order.append(key)
            order.sort()
        counts[key] += 1
        after[key] = old
        return False

    # A single bad early choice can consume the entire budget. Restart
    # from the opposite end, then prefer tightly constrained corners.
    modes = range(4) if budget//4 >= sum(counts[:-1]) else range(1)
    for mode in modes:
        stop = (mode+1)*budget//len(modes)
        counts = original.copy()
        order = [i for i,n in enumerate(counts[:-1]) if n]
        after = [-1]*len(CODES)
        placed = []
        result = visit(free)
        if result is not None:
            return (placed if result else False), nodes
    return None, nodes


def layout(e, cells, solution):
    rects = []
    for i in sorted(e.grid.placed):
        item = e.state["items"][i]
        rects.append(dict(fixed=True, **{k:int(item[k]) for k in ("x","y","w","h")}))
    for code,pos in solution:
        y,x = divmod(pos,12)
        rects.append(dict(x=x+1,y=y+1,w=code//10,h=code%10,fixed=False))
    return dict(cells=int(cells),rects=rects)


def complete(free, mandatory, hidden, extra, budget):
    """Allow any extra hidden rectangles from 'hidden', with optional count.

    For the first empty cell, every covering rectangle must start exactly
    there. A mandatory shape can always be consumed before an identical
    anonymous one. The cache is local to this set of permitted shapes.
    """
    area = sum(n*a for n,a in zip(mandatory,AREAS))
    if extra == 0 or area == pop(free) or not hidden:
        if extra and extra > 0:
            return False, 0
        return solve(free, mandatory, budget)
    best = max(AREAS[i] for i in hidden)
    least = min(AREAS[i] for i in hidden)
    nodes = 0

    @lru_cache(None)
    def visit(space, needs, remaining, spare):
        nonlocal nodes
        if spare < 0 or (remaining is not None and
                         not least*remaining <= spare <= best*remaining):
            return False
        if not space:
            return []
        if nodes >= budget:
            return None
        nodes += 1
        first = space & -space
        pos = first.bit_length()-1
        # When the remaining count is known, try sizes near the needed
        # average first. This changes only search order.
        options = [i for i,m in enumerate(origins(space))
                   if m & first and (needs[i] or i in hidden)]
        if remaining:
            options.sort(key=lambda i: (not needs[i],abs(AREAS[i]*remaining-spare)))
        for i in options:
            left = remaining
            pending = needs
            rest = spare
            if needs[i]:
                pending = needs[:i]+(needs[i]-1,)+needs[i+1:]
            else:
                if left == 0:
                    continue
                if left is not None:
                    left -= 1
                rest -= AREAS[i]
            result = visit(space ^ (FOOTPRINT[i] << pos),pending,left,rest)
            if result is None:
                return None
            if result is not False:
                return [(CODES[i],pos)] + result
        return False

    solution = visit(free,tuple(mandatory),extra,pop(free)-area)
    return solution,nodes


def prepare(e):
    """Check prefix lengths independently of the finite catalogue draws."""
    e.layout = e.packing = None
    e.prefixes = None
    describe_minimum(e)
    extra = e.known.get(8201)
    if extra is not None:
        extra -= len(e.pools)
    if not (e.grid.placed or "cells" in e.known or (extra==0 and e.lo>=90)):
        return
    mandatory = [0]*len(CODES)
    for i,p in enumerate(e.pools):
        if i in e.grid.placed:
            continue
        choices = np.unique(SHAPE[p & e.allowed])
        if len(choices)!=1:
            # Ambiguous unlocated items will be checked as sampled shapes.
            return
        mandatory[CODES.index(choices[0])] += 1
    hidden = {CODES.index(s) for s in np.unique(SHAPE[e.hidden & e.allowed])}
    total = pop(e.grid.used) + sum(a*n for a,n in zip(AREAS,mandatory))
    if extra==0 or not hidden:
        sizes = [total] if e.lo<=total<=e.hi and (not e.targets or total in e.targets) else []
    elif e.targets:
        sizes = sorted(e.targets)
    else:
        start = max(e.lo, min(90,e.hi))
        sizes = list(range(start, max(start,min(118,e.hi))+1))
    if extra is None and not any(mandatory) and len(sizes)>1 and 8 in hidden:
        # Every suffix can be filled with singles. Wait for real proposals.
        return
    valid, unknown, nodes = [], [], 0
    for n in sizes:
        free = ((1 << n)-1) ^ e.grid.used
        solution, work = complete(free,mandatory,hidden,extra,min(6000,18000-nodes))
        nodes += work
        if solution is None:
            unknown.append(n)
        elif solution is not False:
            valid.append(n)
            if e.layout is None:
                e.layout = layout(e,n,solution)
    if not valid and not unknown:
        raise ValueError("完整棋盘无法逐行铺满，请复核位置、方向、件数和占格")
    e.prefixes = sorted(valid+unknown)
    e.packing = dict(prefixes=e.prefixes, unresolved_prefixes=unknown, prefix_nodes=nodes)
    if len(e.prefixes)<len(sizes):
        e.deductions.append(f"整盘铺放排除 {len(sizes)-len(e.prefixes)} 种占格数")
    if e.targets:
        e.targets = {n:e.targets[n] for n in e.prefixes}


# Seven bits per shape count, no carries for any candidate of <=120 cells.
SIGNATURE = np.array([1 << (7*CODES.index(s)) if s else 0 for s in SHAPE],dtype=np.int64)


def position_likelihood(e, cells, weights):
    """Approximate the likelihood of observing k specific anchored origins.

    A long unseen suffix can accommodate many random shapes. But it also
    gives each revealed rectangle more possible origins. Treat those draws
    as independent only for this soft correction, never for feasibility.
    """
    if not e.grid.placed or e.lo==e.hi:
        return weights
    freq = [0]*len(CODES)
    for i in e.grid.placed:
        item = e.state["items"][i]
        freq[CODES.index(10*item["w"]+item["h"])] += 1
    start = max(e.lo, min(90,e.hi))
    table = np.zeros(e.hi+1)
    for n in range(start,e.hi+1):
        choices = origins((1<<n)-1)
        table[n] = -sum(k*np.log(pop(m)) for k,m in zip(freq,choices) if k)
    table[start:] -= table[start]
    adjusted = weights * np.exp(table[np.clip(cells,start,e.hi)])
    return adjusted / adjusted.sum()


def condition(e,board,cells,weights):
    """Test distinct shape multisets once and regularise sparse acceptances."""
    if not (e.grid.placed or 'cells' in e.known) or e.known.get(8201)==len(e.grid.placed):
        return weights
    weights = position_likelihood(e,cells,weights)
    valid = (cells>=e.lo) & (cells<=e.hi) & (weights>0)
    if e.prefixes or e.targets:
        valid &= np.isin(cells,e.prefixes or list(e.targets))
    if 8201 in e.known:
        valid &= (SHAPE[board]!=0).sum(1)==e.known[8201]
    indices = np.flatnonzero(valid)
    pending = [i for i in range(board.shape[1]) if i not in e.grid.placed]
    signatures = SIGNATURE[board[np.ix_(indices,pending)]].sum(1)
    names,first,inverse = np.unique(signatures,return_index=True,return_inverse=True)
    mass = np.bincount(inverse,weights[indices],minlength=len(names))
    status = np.zeros(len(names),dtype=np.int8)
    witness = None
    nodes = 0
    for i in np.argsort(-mass,kind="stable"):
        if nodes>=24000:
            break
        n = int(cells[indices[first[i]]])
        free = ((1 << n)-1) ^ e.grid.used
        key = int(names[i])
        counts = [(key >> j)&127 for j in range(0,63,7)]
        solution, work = solve(free,counts,min(180,24000-nodes))
        nodes += work
        if solution is None:
            continue
        if solution is False:
            status[i] = -1
        else:
            status[i] = 1
            if witness is None:
                witness = layout(e,n,solution)
    if witness is not None:
        e.layout = witness
    ok = status==1
    verified = np.zeros_like(weights)
    verified[indices] = weights[indices]*ok[inverse]
    total = float(verified.sum())
    ess = 0.
    if total:
        verified /= total
        ess = 1/float(verified@verified)
    # Do not mistake a non-exhaustive search for the true posterior. Blend
    # back towards the soft model on sparse boards or incomplete coverage.
    coverage = 1-float(mass[status==0].sum())/max(float(mass.sum()),1e-15)
    blend = coverage*ess/(ess+80)
    e.packing = dict(e.packing or {}, feasible=int(ok.sum()), rejected=int((status<0).sum()),
                     unknown=int((status==0).sum()), nodes=nodes,verified_ess=round(ess,2),
                     blend=round(blend,4), verified_mass=round(total,5))
    return (1-blend)*weights + blend*verified
