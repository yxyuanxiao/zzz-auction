"""Joint checks on overlapping pre-auction observations, independent of receipts."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from .catalog import A, C, Q, SHAPE, MASK, V


@lru_cache(1)
def price_limits():
    """Relax unknown identities, retaining oriented shape, grade and category."""
    lo,hi=V.copy(),V.copy()
    for i in range(len(V)):
        same=(Q==Q[i]) & (C==C[i]) & (SHAPE==SHAPE[i])
        lo[i],hi[i]=min(V[same]),max(V[same])
    return lo,hi


def compatible(e,board):
    """A sampled item contributes to all of its groups at the same price.

    Test area and integer denominators jointly. Intersect residual intervals
    on shared slots. Infeasible hypotheses receive a soft discount only.
    """
    groups=[s for s,g in e.groups.items() if s!='全箱' and g]
    if len(groups)<2:
        return None
    ok=np.ones(len(board),bool)
    targets=[]
    for s in groups:
        needs_area = s in e.areas_by_count or s in e.cell_domains
        needs_count = s in e.areas_by_count or s in e.counts or s in e.domains
        mask = MASK[s]
        counts = mask[board].sum(1) if needs_count else None
        cells = (mask*A)[board].sum(1) if needs_area else None
        if s in e.areas_by_count:
            table=np.zeros((121,121),bool)
            for n,bits in e.areas_by_count[s].items():
                if 0<=n<=120:
                    for j in range(121):
                        table[n,j]=bool((bits>>j)&1)
            ok &= (counts<=120)&(cells<=120)&table[counts.clip(max=120),cells.clip(max=120)]
        if s in e.counts:
            ok &= np.isin(counts,e.counts[s])
        value=e.groups[s].get('total')
        target=None if value is None else np.full(len(board),value)
        for values,domain in ((counts,e.domains.get(s)),(cells,e.cell_domains.get(s))):
            if not domain:
                continue
            lookup=np.full(max(int(values.max()),max(domain))+1,-1.)
            for i,v in domain.items():
                lookup[i]=v
            actual=lookup[values]
            ok &= actual>=0
            if target is not None:
                ok &= target==actual
            target=actual
        if target is not None:
            targets.append((mask,target))
        if not ok.any():
            return ok
    if not targets:
        return ok
    # Count and area constraints often rule out most rows. Only surviving
    # boards need per-slot price bounds and an intersection for each pair.
    rows = slice(None) if ok.all() else np.flatnonzero(ok)
    remaining = board[rows]
    valid = np.ones(len(remaining), bool)
    lo,hi=price_limits()
    low,high=lo[remaining],hi[remaining]
    for i,p in enumerate(e.pools):
        if np.ptp(V[p])==0:
            low[:,i]=high[:,i]=V[remaining[:,i]]
    prices=[]
    for membership,values in targets:
        mask = membership[remaining]
        target = values[rows]
        a=(mask*low).sum(1)
        b=(mask*high).sum(1)
        valid &= (a<=target)&(target<=b)
        prices.append((mask,target,a,b))
    for (x,v,a,b),(y,w,c,d) in combinations(prices,2):
        common=x&y
        if not common.any():
            continue
        small=(common*low).sum(1)
        large=(common*high).sum(1)
        # v - maximum outside X∩Y <= shared total <= v - minimum outside
        lower=np.maximum(small,np.maximum(v-b,w-d)+large)
        upper=np.minimum(large,np.minimum(v-a,w-c)+small)
        valid &= lower<=upper
    ok[rows] = valid
    return ok


def overlap_support(pools, equations, budget=16000):
    """Filter prices satisfying all closed subtotals together. None = unfinished.

    Each incidence column denotes one item even if several equations use it.
    States are (column index, vector of outstanding integer amounts).
    """
    if len(equations)<2:
        return None
    indexes=set().union(*(ids for ids,_ in equations))
    incidence={i:tuple(j for j,(ids,_) in enumerate(equations) if i in ids) for i in indexes}
    if not any(len(v)>1 and len(pools[i])>1 for i,v in incidence.items()):
        return None
    order=sorted(indexes,key=lambda i:(-len(incidence[i]),len(pools[i]),i))
    n=len(order)
    lows=[[0]*len(equations) for _ in range(n+1)]
    highs=[[0]*len(equations) for _ in range(n+1)]
    for k in reversed(range(n)):
        i=order[k]
        lows[k][:],highs[k][:]=lows[k+1],highs[k+1]
        for j in incidence[i]:
            lows[k][j]+=min(pools[i])
            highs[k][j]+=max(pools[i])
    allowed={i:set() for i in indexes}
    class Exhausted(Exception):
        pass
    @lru_cache(None)
    def visit(k,rest):
        nonlocal budget
        if any(v<a or v>b for v,a,b in zip(rest,lows[k],highs[k])):
            return False
        if k==n:
            return True
        i=order[k]
        success=False
        for price in pools[i]:
            budget-=1
            if budget<0:
                raise Exhausted
            nxt=list(rest)
            for j in incidence[i]:
                nxt[j]-=price
            if visit(k+1,tuple(nxt)):
                success=True
                allowed[i].add(price)
        return success
    try:
        return allowed if visit(0,tuple(v for _,v in equations)) else {}
    except Exhausted:
        return None
    finally:
        visit.cache_clear()


def propagate(e):
    equations=[]
    for s,f in e.groups.items():
        if not f.get('count') or not f.get('total'):
            continue
        members={i for i,p in enumerate(e.pools) if not (p & ~MASK[s]).any()}
        if len(members)==f['count']:
            equations.append((members,int(f['total'])))
    if len(equations)<2:
        return
    options=[tuple(sorted(set(map(int,V[p])))) for p in e.pools]
    supported=overlap_support(options,equations)
    if supported is None:
        return
    if not supported:
        raise ValueError('多组小计没有共同的逐件价格解，请核对线索')
    removed=0
    for i,values in supported.items():
        removed+=len(options[i])-len(values)
        e.pools[i]=e.pools[i] & np.isin(V,list(values))
    if removed:
        e.deductions.append(f'交叉核对 {len(equations)} 组小计，排除 {removed} 个不兼容的单件价格')
