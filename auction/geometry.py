"""Necessary grid constraints, independent of assumed item drop rates."""
from functools import lru_cache

import numpy as np

from .catalog import SHAPE, Q, C, GRADES, CATS, normalize_cat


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


class Grid:
    def __init__(self, state, pools, notes):
        self.placed = set()
        self.cuts = []
        self.witnesses = []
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
        # A single isolated cell can only be occupied by a 1x1 object.
        connected = self.used
        for code in (12,21):
            for b in free[code]:
                connected |= b
        self.min_single = 120-bin(connected).count('1')
        if self.min_single:
            notes.append(f'剩余 {self.min_single} 个孤立格，只能留空或放 1×1 藏品')
        # Dashed observations need not be distinct objects. Only use their
        # support as soft evidence and never add them to the item count.
        anchors = set()
        for mark in state.get('partial',[]):
            if not self.used and not mark:
                continue
            try:
                pos = tile(mark.get('x'),mark.get('y'))
            except ValueError:
                continue
            if (1 << pos) & self.used:
                continue
            possible = np.isin(SHAPE,[code for code,choices in free.items()
                                     if any(b & (1<<pos) for b in choices)])
            q,cat = mark.get('q'), normalize_cat(mark.get('cat'))
            if q in list(GRADES):
                possible &= Q==GRADES.index(q)
            if cat in CATS:
                possible &= C==CATS.index(cat)
            if possible.any() and possible.tobytes() not in anchors and (q or cat):
                anchors.add(possible.tobytes())
                self.witnesses.append(possible)
        if self.witnesses:
            notes.append(f'虚线提示按 {len(self.witnesses)} 组相容条件加权，不逐格计件')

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
            from .catalog import A
            rows.append((A[idx]-(SHAPE[idx]==11))*free)
            rhs.append(120-bin(self.used).count('1')-self.min_single)

    def weight(self,board,logw):
        if not self.placed and not self.witnesses:
            return
        unplaced = board[:,[i for i in range(board.shape[1]) if i not in self.placed]]
        if self.cuts:
            overflow = np.zeros(len(board))
            for cost,cap in self.cuts:
                np.maximum(overflow,cost[unplaced].sum(1)-cap,out=overflow)
            # This is an approximate proposal. Penalise the worst violation
            # once instead of multiplying penalties on nested shape families.
            logw -= 1.5*overflow
        for mask in self.witnesses:
            logw -= 1.4*~mask[unplaced].any(1)
