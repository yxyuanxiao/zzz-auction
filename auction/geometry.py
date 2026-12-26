"""Necessary grid constraints and conditional support from dashed cells."""
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np

from .catalog import A, SHAPE, GRADES, CATS, MASK, normalize_cat


# Every catalogue item of the same oriented shape has identical capacity
# costs. Padding is its own group with zero cost.
_SHAPES, _FIRST, _INDEX = np.unique(SHAPE, return_index=True, return_inverse=True)
_INDEX = _INDEX.ravel()


@lru_cache(None)
def rectangles(code):
    w,h = divmod(int(code),10)
    offsets = [j*12+i for j in range(h) for i in range(w)]
    bits = sum(1 << i for i in offsets)
    return tuple(bits << (12*y+x) for y in range(11-h) for x in range(13-w))


def tile(x, y):
    if type(x)!=int or type(y)!=int or not (1<=x<=12 and 1<=y<=10):
        raise ValueError('位置从左上角 1,1 起，列 1–12，行 1–10')
    return 12*(y-1)+x-1


def capacity(placements, w, h):
    # In each independent region a w×h rectangle consumes exactly one
    # cell of every (column mod w, row mod h) class. The rarest class
    # bounds the number that can fit, even on irregular free islands.
    regions = []
    for footprint in placements:
        if not regions:
            regions.append(footprint)
            continue
        for i in range(len(regions)-1,-1,-1):
            if footprint & regions[i]:
                footprint |= regions.pop(i)
        regions.append(footprint)
    limit = 0
    for bits in regions:
        bins = [0]*(w*h)
        while bits:
            bit = bits & -bits
            y,x = divmod(bit.bit_length()-1,12)
            bins[x%w + w*(y%h)] += 1
            bits ^= bit
        limit += min(bins)
    return limit


@dataclass
class _Hint:
    q: Optional[str]
    cat: Optional[str]
    pool: np.ndarray
    rectangles: set
    low: int
    high: int


def _hints(marks, used, free, eligible, limit):
    """Allow the marked cell anywhere in a catalogue rectangle, including ties."""
    points = {}
    for mark in marks:
        if not isinstance(mark, dict) or not mark.get('confirmed_dashed', True):
            continue
        try:
            pos = 1 << tile(mark.get('x'), mark.get('y'))
        except ValueError:
            continue
        q, cat = mark.get('q'), mark.get('cat')
        cat = normalize_cat(cat) if isinstance(cat, str) else None
        if q not in tuple(GRADES):
            q = None
        if cat not in CATS:
            cat = None
        if pos & used or not (q or cat):
            continue
        # Contradictory reads at a single position have no reliable identity.
        pair = q, cat
        points[pos] = pair if points.get(pos, pair) == pair else None
    for pos, pair in sorted(points.items()):
        if pair is None:
            continue
        q, cat = pair
        pool = eligible.copy()
        if q:
            pool &= MASK[q]
        if cat:
            pool &= MASK[cat]
        choices, shapes = set(), []
        for code in np.unique(SHAPE[pool]):
            fits = [r for r in free[code] if r & pos and r.bit_length() <= limit]
            if fits:
                shapes.append(code)
                choices.update(fits)
        if choices:
            pool &= np.isin(SHAPE, shapes)
            yield _Hint(q, cat, pool, choices, int(A[pool].min()), int(A[pool].max()))


def _separate(hints):
    """A greedy set of pairwise incompatible hints is a safe lower bound.

    A pair can belong to one item only if both its attributes and at least
    one full placement are compatible. Pick the most constrained hints first.
    """
    chosen = []
    for h in sorted(hints, key=lambda h: (h.high, len(h.rectangles))):
        if any((not h.q or not c.q or h.q == c.q) and
               (not h.cat or not c.cat or h.cat == c.cat) and
               not h.rectangles.isdisjoint(c.rectangles) for c in chosen):
            continue
        chosen.append(h)
    return chosen


def _bound(e, scope, marked):
    """Compulsory solids + separate hints + items needed to fill residual area."""
    mask = MASK[scope]
    fixed, other = [], []
    for pool in e.pools:
        pool = pool & e.allowed
        if (pool & mask).any():
            (fixed if mask[pool].all() else other).append(int(A[pool].max()))
    area = e.groups.get(scope, {}).get('area')
    if area is not None and sum(fixed) + sum(h.low for h in marked) > area:
        return None
    remainder = max(0, (area or 0) - sum(fixed) - sum(h.high for h in marked))
    biggest = max([int(A[e.hidden & e.allowed & mask].max())] + other)
    need = len(fixed) + len(marked) + (remainder + biggest - 1) // biggest
    if scope in e.counts and need > max(e.counts[scope]):
        return None
    # A solid with uncertain membership could still provide the extra area.
    return need, max(len(marked), need - len(fixed) - len(other))


class Grid:
    def __init__(self, state, pools, notes):
        self.placed = set()
        self.cuts = []
        self.witnesses = []
        self._required = []
        self.grade_min = {}
        self.hidden_min = {}
        self.cell_min = self.count_min = 0
        self._cell_base = 0
        self._bounds = {}
        self._free = {}
        self.hidden = SHAPE>0
        self.end = 0
        self.used = 0
        items = state.get('items',[])
        for i,m in enumerate(items):
            if not ('x' in m or 'y' in m):
                continue
            first = tile(m.get('x'),m.get('y'))
            w,h = m.get('w'),m.get('h')
            if type(w)!=int or type(h)!=int or w<=0 or h<=0:
                raise ValueError('录入位置时必须同时填写宽高')
            tile(m['x']+w-1,m['y']+h-1)
            shape = sum(1 << (first+j*12+x) for j in range(h) for x in range(w))
            if shape & self.used:
                raise ValueError(f'第 {i+1} 件与其他藏品位置重叠')
            self.used |= shape
            self.placed.add(i)
        self.end = self.used.bit_length()
        self.min_single = 0
        if not self.used and not state.get('partial'):
            return
        free = {code: [b for b in rectangles(code) if not b & self.used]
                for code in sorted(set(SHAPE[:-1]))}
        self.hidden = np.isin(SHAPE,[k for k,v in free.items() if v])
        forbidden = [f'{k//10}×{k%10}' for k,v in free.items() if not v]
        if self.placed:
            occupied = bin(self.used).count('1')
            notes.append(f'定位 {len(self.placed)} 件，已占 {occupied} 格，最远第 {self.end} 格')
        if forbidden:
            notes.append('剩余空间放不下 ' + '、'.join(forbidden))
        for i,pool in enumerate(pools):
            if i not in self.placed:
                pool &= self.hidden
                if not pool.any():
                    raise ValueError('未定位藏品无法放入剩余空间')
        for code,choices in free.items():
            if code==11 or not choices:
                continue
            w,h = divmod(code,10)
            # A larger rectangle contains floor(W/w)*floor(H/h) disjoint
            # w×h rectangles, so capacities apply to mixed sizes as well.
            cost = ((SHAPE//10)//w)*((SHAPE%10)//h)
            self.cuts.append((cost,capacity(choices,w,h)))
        if self.cuts:
            self._costs = np.stack([cost[_FIRST] for cost,_ in self.cuts], axis=1)
            self._caps = np.array([cap for _,cap in self.cuts])
        # A single isolated cell can only be occupied by a 1x1 object.
        connected = self.used
        for code in (12,21):
            for b in free[code]:
                connected |= b
        self.min_single = 120-bin(connected).count('1')
        if self.min_single:
            notes.append(f'剩余 {self.min_single} 个孤立格，只能留空或放 1×1 藏品')
        if state.get('partial'):
            self._free = free

    def finish(self, e):
        """Use final masks after price pruning. Never change observed facts."""
        if not self._free:
            return
        eligible = e.hidden & e.allowed
        for i, pool in enumerate(e.pools):
            if i not in self.placed:
                eligible |= pool & e.allowed
        hints = list(_hints(e.state['partial'], self.used, self._free, eligible, e.hi))
        if not hints:
            return
        witnesses = {h.pool.tobytes(): h.pool for h in hints}
        if len(self.placed) != len(e.pools):
            # A manually entered unlocated item might already be the witness.
            self.witnesses = list(witnesses.values())
            self._required = [1] * len(self.witnesses)
            return
        separate = _separate(hints)
        occupied = bin(self.used).count('1')
        minimum = max(occupied + len(hints), occupied + sum(h.low for h in separate),
                      max(min(r.bit_length() for r in h.rectangles) for h in hints))
        bounds = {}
        for scope in (*GRADES, *CATS):
            marked = _separate(h for h in hints if scope in (h.q, h.cat))
            if not marked:
                continue
            bound = _bound(e, scope, marked)
            if bound is None:
                e.deductions.append('虚线提示与已知件数或占格冲突，忽略虚线')
                return
            bounds[scope] = bound
        hidden = len(separate)
        for family in (GRADES, CATS):
            hidden = max(hidden, sum(bounds[s][1] for s in family if s in bounds))
        count = len(self.placed) + hidden
        minimum = max(minimum, occupied + hidden)
        if minimum > e.hi or count > e.known.get(8201, e.hi):
            e.deductions.append('虚线提示超出剩余容量，忽略虚线')
            return
        self.witnesses = list(witnesses.values())
        # If three independent marks only admit 1x1 S items, having one
        # such item and three larger S items cannot explain all three.
        self._required = [max(1, sum(not (h.pool & ~mask).any() for h in separate))
                          for mask in self.witnesses]
        self._bounds = bounds
        self.grade_min = {q: bounds[q][0] for q in GRADES if q in bounds}
        self.hidden_min = {q: bounds[q][1] for q in self.grade_min}
        self._cell_base = max(e.lo, min(90, e.hi))
        self.cell_min = max(minimum, e.lo)
        self.count_min = count
        notes = [f'未揭示轮廓至少 {hidden} 件']
        notes.extend(f'{q} 至少 {n} 件' for q, n in self.grade_min.items())
        if minimum > e.lo:
            notes.append(f'全箱至少 {minimum} 格')
        e.deductions.append('若虚线提示可信，' + '、'.join(notes))

    def constrain(self, e, parts, idx, rows, rhs):
        if not self.placed:
            return
        # The LP contains a column for every unobserved catalogue item
        # followed by one block per known item.
        free = np.repeat([True]+[i not in self.placed for i in range(len(e.pools))],
                         [len(p) for p in parts])
        for cost,cap in self.cuts:
            rows.append(cost[idx]*free)
            rhs.append(cap)
        if self.min_single:
            rows.append((A[idx]-(SHAPE[idx]==11))*free)
            rhs.append(120-bin(self.used).count('1')-self.min_single)

    def weight(self,board,logw):
        if not self.placed and not self.witnesses:
            return
        unplaced = board[:,[i for i in range(board.shape[1]) if i not in self.placed]]
        if self.cuts:
            # Histogram once per row rather than scanning the whole board
            # for each capacity inequality. Preserve exact integer counts.
            width = len(_SHAPES)
            keys = _INDEX[unplaced] + np.arange(len(board))[:,None]*width
            hist = np.bincount(keys.ravel(), minlength=len(board)*width).reshape(-1,width)
            overflow = (hist @ self._costs - self._caps).max(axis=1).clip(min=0)
            # This is an approximate proposal. Penalise the worst violation
            # once instead of multiplying penalties on nested shape families.
            logw -= 1.5*overflow
        if not self.witnesses:
            return
        # Count the same deficit only once across shape, grade and category
        # evidence. All penalties stay finite for imperfect screen readings.
        missing = np.zeros(len(board), dtype=int)
        for mask, required in zip(self.witnesses, self._required):
            np.maximum(missing, required - mask[unplaced].sum(1), out=missing)
        if self._bounds:
            for family in (GRADES, CATS):
                deficit = np.zeros_like(missing)
                for scope in family:
                    if scope not in self._bounds:
                        continue
                    total, extra = self._bounds[scope]
                    mask = MASK[scope]
                    deficit += np.maximum(0, np.maximum(total - mask[board].sum(1),
                                                       extra - mask[unplaced].sum(1)))
                np.maximum(missing, deficit, out=missing)
            np.maximum(missing, self.count_min - (SHAPE[board] > 0).sum(1), out=missing)
            if self.cell_min > self._cell_base:
                # Sampling already scores the distance to its lower bound.
                cells = A[board].sum(1)
                gap = np.maximum(0, self.cell_min - cells)
                previous = np.maximum(0, self._cell_base - cells)
                logw -= np.minimum(6., (gap**2 - previous**2) / 18.)
        logw -= 1.4 * np.minimum(missing, 6)
