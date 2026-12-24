"""Ordered interior completion weights. No inferred cell is an observation."""
from functools import lru_cache
from math import comb

import numpy as np

from .catalog import MASK, Q, SHAPE, prior, normalize_cat
from .geometry import tile
from .packing import CODES, FOOTPRINT, origins, pop


class TooWide(Exception):
    pass


@lru_cache(128)
def partitions(used, end, high, mix, markers, budget=3500):
    """Index by the number of rectangles needed up to the last required cell.

    A path always starts at the first uncovered cell. Beyond end, the tail is
    unspecified. This is a proposal likelihood, not an exact packing proof.
    """
    required=(1<<end)-1
    points=dict(markers)
    marked=sum(points)
    memo={}

    def visit(free):
        if not free & required:
            return (1.,)
        if free in memo:
            return memo[free]
        if len(memo)>=budget:
            raise TooWide
        memo[free]=None
        first=free & -free
        offset=first.bit_length()-1
        out=[0.]
        for i,(starts,foot) in enumerate(zip(origins(free),FOOTPRINT)):
            if not starts & first or not mix[i]:
                continue
            bits=foot<<offset
            hits=bits & marked
            # A soft hypothesis about confirmed dashes, restricted to this
            # branch. The ordinary geometric sampler permits other origins.
            if hits and (hits!=first or not points[first] & (1<<i)):
                continue
            rest=visit(free ^ bits)
            if len(out)<=len(rest):
                out.extend([0.]*(1+len(rest)-len(out)))
            for j,p in enumerate(rest):
                out[j+1]+=mix[i]*p
        memo[free]=tuple(out)
        return memo[free]

    free=((1<<high)-1) & ~used
    if marked & ~free or end>high:
        return (),0
    return visit(free),len(memo)


def model(e,room):
    if not e.grid.placed or len(e.grid.placed)!=len(e.pools):
        return None
    used=e.grid.used
    valid=e.hidden & e.allowed
    marks={}
    for hint in e.state.get('partial',()):
        if not isinstance(hint,dict) or not hint.get('confirmed_dashed',True):
            continue
        try:
            bit=1<<tile(hint.get('x'),hint.get('y'))
        except ValueError:
            continue
        if bit & used or bit in marks:
            return None
        choices=valid.copy()
        for k in ('q','cat'):
            tag=hint.get(k)
            if isinstance(tag,str) and normalize_cat(tag) in MASK:
                choices &= MASK[normalize_cat(tag)]
        codes=set(SHAPE[choices])
        marks[bit]=sum(1<<i for i,v in enumerate(CODES) if v in codes)
    end=max(e.lo,used.bit_length(),sum(marks).bit_length())
    if end>e.hi or end-pop(used)>72 or not valid.any():
        return None
    counts,mass,_=prior(room)
    odds=mass*counts.mean(0)[Q]*valid
    if not odds.sum():
        return None
    mix=tuple(float(odds[SHAPE==v].sum()/odds.sum()) for v in CODES)
    try:
        dist,nodes=partitions(used,end,e.hi,mix,tuple(sorted(marks.items())))
    except TooWide:
        return None
    possible=np.flatnonzero(dist)
    if not possible.size:
        return None
    n=len(e.grid.placed)
    curve=np.zeros(121)
    for k in range(int(possible[0]),e.hi-pop(used)+1):
        # Account for interleaving observed and hidden starts. Integrate all
        # possible interior lengths, allowing additional objects at the tail.
        curve[k]=sum(dist[max(0,k-(e.hi-end)):k+1])/comb(n+k,k)
    if not curve.any():
        return None
    return curve/curve.max(),dict(min_items=n+int(possible[0]),nodes=nodes,marks=len(marks))
