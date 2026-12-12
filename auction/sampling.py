"""Conditional catalogue sampling with exact arithmetic and soft aggregate evidence."""
import numpy as np
from .catalog import A, Q, V, PAD, MASK, GRADES, prior
from . import red, packing

SCORE_BATCH = 2048


def draw(rng, prob, shape):
    cdf = prob.cumsum()
    if cdf[-1]<=0:
        raise ValueError('没有符合约束的藏品')
    return np.searchsorted(cdf, rng.random(shape)*cdf[-1],side='right')


def _draw_boards(e, room, rng, size):
    counts, p, _ = prior(room)
    k = e.known
    # Retain correlations between grade counts by sampling entire historical
    # count vectors. Observed items are allocated to disjoint slots first.
    n = 2*size
    freq = counts[rng.integers(len(counts), size=n)]
    grade_p = counts.mean(axis=0)+.01
    mass = p*grade_p[Q]*e.allowed
    fixed = np.empty((n,len(e.pools)), dtype=np.int16)
    for i,pool in enumerate(e.pools):
        fixed[:,i] = draw(rng,mass*pool,n)
    seen = np.column_stack([(Q[fixed]==j).sum(1) for j in range(5)])
    w = np.zeros(n)
    total_constraint = k.get(8201)
    fraction = np.minimum(.98,len(e.pools)/np.maximum(1,freq.sum(1)))
    remain_prob = p*e.hidden
    flexible = []
    for j,q in enumerate(GRADES):
        facts = e.groups.get(q,{})
        obs = seen[:,j]
        a = freq[:,j]
        # Unrevealed high grades remain possible even late in the auction.
        if e.pools and q in 'SZ':
            expected = fraction*a
            if e.complete:
                covered = sum(p[MASK[cat] & (Q==j)].sum() for cat in sorted(e.complete))
                expected = a*np.maximum(fraction,covered)
            w -= .5*(obs-expected)**2/(.45+fraction*(1-fraction)*a)
            w -= np.maximum(obs-a,0)*.8
        if 'count' in facts:
            aim = facts['count']
            w -= np.minimum(6., (a-aim)**2/(2+aim))
            a[:] = aim
        elif not np.any(remain_prob[Q==j]):
            a[:] = obs
        else:
            if q in e.counts or q in e.domains:
                d = np.array(sorted(e.counts.get(q) or e.domains[q]))
                distances = np.abs(a[:,None]-d)
                distances[d < obs[:,None]] += 500
                a[:] = d[distances.argmin(1)]
            else:
                flexible.append(j)
            if facts.get('area') or facts.get('total') or k.get(8001)==q:
                np.maximum(a,1,out=a)
            np.maximum(a,obs,out=a)
        w[obs>a] -= 40
    rem = np.maximum(freq-seen,0)
    if total_constraint is not None:
        target = total_constraint-len(e.pools)
        if target < 0:
            raise ValueError('已见藏品多于总件数')
        delta = target-rem.sum(1)
        w -= .5*(delta/4)**2
        for j in flexible:
            change = np.maximum(-rem[:,j],delta)
            rem[:,j] += change
            delta -= change
        w[delta!=0] -= 40
    # Remove impossible grades and sample the remaining catalogue by grade.
    for j in range(5):
        if not np.any(remain_prob[Q==j]):
            rem[:,j] = 0
    width = int(rem.sum(1).max())
    extra = np.full((n,width),PAD,dtype=np.int16)
    start = np.zeros(n,dtype=int)
    for j in range(5):
        if rem[:,j].max():
            rows,offset = np.nonzero(np.arange(rem[:,j].max())<rem[:,j,None])
            extra[rows,start[rows]+offset] = draw(rng,remain_prob*(Q==j),len(rows))
        start += rem[:,j]
    board = np.column_stack((fixed,extra))
    red.condition(e,board,w,p,rng)
    if not np.any(np.isfinite(w)):
        raise ValueError('没有找到兼容的红色组合，请核对线索及完整品类')
    return board,w


def _nearest(mapping,observed):
    """Project to a surviving denominator and use its verified integer total."""
    keys = np.asarray(sorted(mapping))
    values = np.array([mapping[k] for k in keys],dtype=float)
    index = np.abs(observed[:,None]-keys).argmin(1)
    return keys[index],values[index]


def _per_cell(e,scope,cnt,sizes):
    # Area is conditional on the item count. Mixing independent marginal
    # candidates can accidentally give a one-item group the two-item total.
    totals = e.cell_domains[scope]
    pairs = e.areas_by_count[scope]
    counts = np.asarray(sorted(pairs))
    closest_count = counts[np.abs(cnt[:,None]-counts).argmin(1)]
    areas = np.empty_like(sizes)
    target = np.empty(len(cnt))
    for n in np.unique(closest_count):
        match = closest_count==n
        valid = {a:v for a,v in totals.items() if pairs[n] & (1<<a)}
        areas[match],target[match] = _nearest(valid,sizes[match])
    return areas,target


def _score(e,board,w):
    """Apply the same evidence to a bounded slice, updating its log weights."""
    k,n = e.known,len(board)
    e.grid.weight(board,w)
    area = A[board]
    money = V[board]
    cells = area.sum(1)
    # Conditioning by kernels avoids losing all mass on sparse observations.
    lo = max(e.lo,min(90,e.hi))
    hi = max(lo,min(118,e.hi))
    distance = cells - np.clip(cells,lo,hi)
    w -= .5*(distance/3.0)**2
    if 8001 in k:
        w[Q[board].max(1)!=GRADES.index(k[8001])] -= 30
    for key in (8106,8401,8402):
        if key not in k:
            continue
        rank = area if key==8402 else Q[board]
        peak = rank==rank.max(1)[:,None]
        match = (area if key==8106 else money)==k[key]
        w += np.log(.002+(match & peak).sum(1)/peak.sum(1))
    # Every piece of evidence refers to the same sampled board.
    updates = []
    for scope,facts in e.groups.items():
        if scope=='全箱' and (e.targets or scope in e.domains):
            # Apply whole-box totals once, after the overlapping subtotals.
            continue
        mask = MASK[scope][board]
        cnt = mask.sum(1)
        if scope in e.counts and not 'count' in facts:
            w[~np.isin(cnt,e.counts[scope])] -= 6
        if 'area' in facts:
            diff = (mask*area).sum(1)-facts['area']
            w -= .5*(diff/(.65+.12*facts['area']))**2
        if 'count' in facts:
            w[cnt!=facts['count']] -= 12
        if 'avg' not in facts and 'total' not in facts and 'per_cell' not in facts:
            continue
        current = (mask*money).sum(1)
        if 'total' in facts:
            target = np.full(n, facts['total'])
        elif 'per_cell' in facts:
            sizes = (mask*area).sum(1)
            closest,target = _per_cell(e,scope,cnt,sizes)
            w -= np.minimum(12,2*(sizes-closest)**2)
        else:
            closest,target = _nearest(e.domains[scope],cnt)
            w -= np.minimum(12,2*(cnt-closest)**2)
        scale = np.maximum(2000, .22*target+.22*current)
        w -= np.minimum(14, .5*((current-target)/scale)**2)
        updates.append((mask,target))
    # For intersecting known totals use iterative proportional fitting.
    # Hold catalogue-identified items fixed while fitting the residual.
    locked = np.zeros_like(board,dtype=bool)
    if e.red and any(v is not None for v in e.red.targets.values()):
        locked |= Q[board]==4
    for i,mask in enumerate(e.pools):
        if np.ptp(V[mask])==0:
            locked[:,i] = True
    adjustable = []
    for mask,target in updates:
        fixed_sum = (money*(mask & locked)).sum(1)
        adjustable.append((mask & ~locked, np.maximum(0,target-fixed_sum)))
        w[fixed_sum>target] -= 20
    for _ in range(4 if len(updates)>1 else 1):
        for mask,target in adjustable:
            now = (money*mask).sum(1)
            factor = target/np.maximum(now,1)
            money *= np.where(mask,factor[:,None],1.)
            w[(now==0)&(target>0)] -= 4
    y = money.sum(1)
    if e.targets or '全箱' in e.domains:
        observed = cells if e.targets else (area>0).sum(1)
        closest,tgt = _nearest(e.targets or e.domains['全箱'],observed)
        w -= .5*((y-tgt)/np.maximum(10000,tgt*.25))**2
        w -= .5*((observed-closest)/3.)**2
        if e.targets and '全箱' in e.domains:
            by_total = {price:n for n,price in e.domains['全箱'].items()}
            wanted = np.array([by_total[price] for price in tgt])
            w -= np.minimum(12,2*((area>0).sum(1)-wanted)**2)
        y = tgt
    return cells,np.clip(y,e.floor,e.ceiling)


def sample(e, room, rng, size=4096):
    board,w = _draw_boards(e,room,rng,size)
    # Keep the draw order, packing pass and resampling global. Intermediate
    # per-item prices, masks and fitting arrays only need one batch at a time.
    cells = np.empty(len(board),dtype=np.int64)
    y = np.empty(len(board),dtype=float)
    for offset in range(0,len(board),SCORE_BATCH):
        part = slice(offset,offset+SCORE_BATCH)
        cells[part],y[part] = _score(e,board[part],w[part])
    weights = np.exp(w-w.max())
    weights /= weights.sum()
    weights = packing.condition(e,board,cells,weights)
    effective = 1/np.sum(weights**2)
    select = draw(rng,weights,size)
    return board[select], y[select], effective
