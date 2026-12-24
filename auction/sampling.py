"""Conditional catalogue sampling with exact arithmetic and soft aggregate evidence."""
import numpy as np
from .catalog import A, Q, V, PAD, MASK, GRADES, CATS, GROUPS, prior
from . import red, packing, extremes, price_support, witness
from .z_preview import weight_preview

SCORE_BATCH = 2048


def draw(rng, prob, shape):
    cdf = prob.cumsum()
    if cdf[-1]<=0:
        raise ValueError('没有符合约束的藏品')
    return np.searchsorted(cdf, rng.random(shape)*cdf[-1],side='right')


def _category_slots(rng, prob, seen, likelihood, w):
    """Guide independent Bernoulli slots by the likelihood of their final count.

    For a path under the original catalogue distribution P, propose
    q(path) = P(path) * L(count) / Z. Apply log(P/q) here, since _score
    will still evaluate every clue on the actual board. In particular, a
    rare count must not give every grade vector the same posterior weight.
    """
    n, width = prob.shape
    chosen = np.zeros_like(prob, dtype=bool)
    # Bound the triangular table even when there are many unobserved items.
    batch = max(1, 1_000_000 // (width + 1)**2)
    for start in range(0, n, batch):
        part = slice(start, start+batch)
        p = prob[part]
        rows = np.arange(len(p))
        # suffix[i][r,k] is E[L | k matches among slots before i].
        suffix = [None] * (width + 1)
        suffix[width] = likelihood[seen[part,None] + np.arange(width+1)]
        for i in reversed(range(width)):
            rest = suffix[i+1]
            chance = p[:,i,None]
            suffix[i] = (1-chance)*rest[:,:-1] + chance*rest[:,1:]
        count = np.zeros(len(p), dtype=int)
        for i in range(width):
            yes = p[:,i] * suffix[i+1][rows,count+1]
            take = rng.random(len(p)) * suffix[i][rows,count] < yes
            chosen[part,i] = take
            count += take
        w[part] += np.log(suffix[0][:,0]) - np.log(likelihood[seen[part]+count])
    return chosen


def _draw_hidden(e, rng, fixed, rem, mass, w, guide):
    """Allocate the hidden slots by grade and optionally by category."""
    n = len(rem)
    width = int(rem.sum(1).max())
    extra = np.full((n,width), PAD, dtype=np.int16)
    # The exact Z solver redraws slots separately. Do not bias a slot
    # that it can subsequently replace.
    cats = []
    if guide and e.red is None and width:
        cats = [cat for cat in CATS if cat in e.counts and
                ('avg' in e.groups[cat] or 'count' in e.groups[cat])
                and mass[MASK[cat]].any()]
    if cats:
        grades = np.full((n,width), -1, dtype=np.int8)
    start = np.zeros(n,dtype=int)
    for j in range(5):
        if not rem[:,j].any():
            continue
        rows,offset = np.nonzero(np.arange(rem[:,j].max()) < rem[:,j,None])
        if cats:
            grades[rows,start[rows]+offset] = j
        else:
            extra[rows,start[rows]+offset] = draw(rng,mass*(Q==j),len(rows))
        start += rem[:,j]
    if not cats:
        return extra

    # Each item has just one category. Once a slot is allocated, it is
    # unavailable to later categories. Other slots use the remaining mass.
    remaining = mass.copy()
    counts = np.arange(len(e.pools)+width+1)
    for cat in cats:
        pool = remaining * MASK[cat]
        remaining[MASK[cat]] = 0
        chance = np.zeros(len(GRADES)+1)  # -1 is an allocated slot or padding
        for j in range(5):
            yes, no = pool[Q==j].sum(), remaining[Q==j].sum()
            if yes:
                chance[j] = yes/(yes+no)
        seen = MASK[cat][fixed].sum(1)
        # Use a positive kernel so that every path in the original model
        # remains possible, even if a grade vector cannot reach the target.
        distance = np.abs(counts[:,None]-np.asarray(e.counts[cat])).min(1)
        if 'count' in e.groups[cat]:
            penalty = 12.*(distance!=0)
        else:
            penalty = 6.*(distance!=0) + np.minimum(12, 2*distance**2)
        chosen = _category_slots(rng, chance[grades], seen, np.exp(-penalty), w)
        for j in range(5):
            take = chosen & (grades==j)
            if take.any():
                extra[take] = draw(rng, pool*(Q==j), take.sum())
        grades[chosen] = -1
    for j in range(5):
        take = grades==j
        if take.any():
            extra[take] = draw(rng, remaining*(Q==j), take.sum())
    return extra


def _draw_boards(e, room, rng, size, *, guide=False, plans=()):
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
    price_support.draw_joint(e.price_plans, fixed, mass, rng)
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
            if q in e.grid.grade_min and total_constraint is None:
                # Keep a quarter of the original proposals. An uncertain
                # dashed mark must never make a grade mandatory.
                minimum = np.maximum(e.grid.grade_min[q], obs + e.grid.hidden_min[q])
                np.maximum(a, minimum, out=a, where=np.arange(n) % 4 != 0)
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
    # Conditional single-item draws need exchangeable hidden slots by grade.
    extra = _draw_hidden(e, rng, fixed, rem, remain_prob, w, guide and not plans)
    board = np.column_stack((fixed,extra))
    red.condition(e,board,w,p,rng)
    if not np.any(np.isfinite(w)):
        raise ValueError('没有找到兼容的红色组合，请核对线索及完整品类')
    extremes.condition(e,board,w)
    if plans:
        witness.condition(e,plans,board,w,p,rng)
    try:
        price_support.parity(e,board,w)
    except ValueError as exc:
        if plans:
            raise witness.Miss(str(exc)) from exc
        raise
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


def _weight_skill(e, board, w):
    """A tentative reveal can only discount additional hidden items once."""
    cats = e.state.get('likely_complete_cats')
    if not isinstance(cats, (list, tuple)) or e.state.get('agent', '叶瞬光') != '叶瞬光':
        return
    for cat in CATS:
        # Prefer independent numerical evidence or a confirmed reveal.
        if cat not in cats or cat in e.complete or e.groups.get(cat):
            continue
        if sum(item.get('cat') == cat for item in e.state.get('items', ())) < 2:
            continue
        if not (e.hidden & MASK[cat]).any():
            continue
        extra = MASK[cat][board[:,len(e.pools):]].any(axis=1)
        w[extra] -= np.log(1.5)
        note = f'叶瞬光疑似揭示整类{cat}，仅将另有隐藏同类的组合权重降至 2/3'
        if note not in e.deductions:
            e.deductions.append(note)


def _score(e,board,w, *, hidden_value=None, plans=(), legacy_witness=False, subtotals=None):
    """Apply the same evidence to a bounded slice, updating its log weights."""
    k,n = e.known,len(board)
    e.grid.weight(board,w)
    weight_preview(e,board,w)
    _weight_skill(e,board,w)
    area = A[board]
    money = V[board]
    cells = area.sum(1)
    # Conditioning by kernels avoids losing all mass on sparse observations.
    lo = max(e.lo,min(90,e.hi))
    hi = max(lo,min(118,e.hi))
    distance = cells - np.clip(cells,lo,hi)
    w -= .5*(distance/3.0)**2
    if 8001 in k:
        wrong_top = Q[board].max(1) != GRADES.index(k[8001])
        if not legacy_witness and any(key in k for key in witness.KEYS):
            # A matching price at a lower grade is not a valid witness for
            # the observed highest grade, even when every draw missed it.
            w[wrong_top] = -np.inf
        else:
            w[wrong_top] -= 30
    locked = np.zeros_like(board,dtype=bool)
    witness.score(e, board, w, area, money, locked, plans, legacy_witness)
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
    if e.red and any(v is not None for v in e.red.targets.values()):
        locked |= Q[board]==4
    for i,mask in enumerate(e.pools):
        if np.ptp(V[mask])==0:
            locked[:,i] = True
    for indices, *_ in e.price_plans:
        locked[:,indices] = True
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
    y = np.clip(y,e.floor,e.ceiling)
    if hidden_value is not None or subtotals:
        # The prefix is exactly the solid outlines. Split *after* fitting
        # overlapping group totals. Respect known prices when a whole-box
        # target subsequently corrects the sum.
        # price_support.reserve may append a proven but still unlocated
        # item. It belongs to the hidden part despite having a fixed slot.
        n = len(e.state.get("items", ()))
        fixed = (money * locked).sum(1)
        variable = np.maximum(money.sum(1) - fixed, 0)
        if hidden_value is not None:
            free_hidden = (money[:, n:] * ~locked[:, n:]).sum(1)
            share = np.divide(free_hidden, variable, out=np.zeros_like(variable), where=variable > 0)
            hidden_value[:] = ((money[:, n:] * locked[:, n:]).sum(1)
                               + np.maximum(y-fixed, 0) * share)
        # Retain only subtotals actually needed for an offered numerical
        # card. Never export or treat fitted prices as item identities.
        if subtotals:
            factor = np.divide(np.maximum(y-fixed, 0), variable,
                               out=np.zeros_like(variable), where=variable > 0)
            adjusted = money * np.where(locked, 1., factor[:,None])
            for scope, out in subtotals.items():
                out[:] = (adjusted * MASK[scope][board]).sum(1)
    return cells,y


def sample(e, room, rng, size=4096, *, guide=False, parts=None, legacy_witness=False, scoring=None):
    plans = () if legacy_witness else witness.forced(e)
    board,w = _draw_boards(e,room,rng,size,guide=guide,plans=plans)
    # Keep the draw order, packing pass and resampling global. Intermediate
    # per-item prices, masks and fitting arrays only need one batch at a time.
    cells = np.empty(len(board),dtype=np.int64)
    y = np.empty(len(board),dtype=float)
    hidden = np.empty_like(y) if parts is not None else None
    totals = {}
    if scoring is not None:
        for key in e.state['options']:
            scope, metric = GROUPS.get(int(key), (None,None))
            if metric in ('avg','total') and scope not in totals:
                totals[scope] = np.empty_like(y)
    for offset in range(0,len(board),SCORE_BATCH):
        part = slice(offset,offset+SCORE_BATCH)
        cells[part],y[part] = _score(e,board[part],w[part],plans=plans,legacy_witness=legacy_witness,
                                    subtotals={s:arr[part] for s,arr in totals.items()},
                                    hidden_value=None if hidden is None else hidden[part])
    if not np.isfinite(w).any():
        raise witness.Miss('没有采到符合最高品质或最大占格单件线索的组合')
    for note in witness.describe(plans):
        if note not in e.deductions:
            e.deductions.append(note)
    weights = np.exp(w-w.max())
    weights /= weights.sum()
    weights = packing.condition(e,board,cells,weights)
    effective = 1/np.sum(weights**2)
    if getattr(e, 'review_enabled', False):
        from .refinement import forecast
        e.refined = forecast(e,room,board,y,weights)
    select = draw(rng,weights,size)
    if parts is not None:
        parts["hidden_value"] = hidden[select]
    if scoring is not None:
        # A repeatedly selected source must contribute only once to support.
        scoring.update(source=select, subtotals={s:arr[select] for s,arr in totals.items()})
    return board[select], y[select], effective
