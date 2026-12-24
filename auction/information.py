"""Estimate the incremental reduction in P50 error for the current offers."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from .averages import price_step
from .card_order import order_key, reveal
from .card_value import Draws, projected_total
from .catalog import A, C, Q, V, MASK, SHAPE, CATS, GROUPS, CLUES, ROOMS, prior
from .redundancy import ALL, OUTLINES, Redundancy, label
from .ye_skill import SkillPlan


@lru_cache(None)
def proxies(room, fields):
    """Catalogue expectation for attributes a reveal actually displays."""
    counts, p, _ = prior(room)
    key = np.zeros(len(p), int)
    for col in fields:
        key = key*100 + {'品类':C, '品质':Q, '轮廓':SHAPE}[col]
    _, indices = np.unique(key, return_inverse=True)
    w = p*counts.mean(axis=0)[Q]
    return (np.bincount(indices,w*V)/np.maximum(1.e-15,np.bincount(indices,w)))[indices]


def numeric(key, e, proof, board, draws, totals):
    """Reduce equivalent questions to the same observable before scoring."""
    if key == 8001:
        return Q[board].max(1), ''
    if key == 8201:
        return (A[board] > 0).sum(1), ''
    if key == 8002:
        cells = np.clip(A[board].sum(1), e.lo, e.hi)
        if 'area' in proof.data[ALL]:
            return draws.y, '已知总格数，每格均价可反推箱值'
        return projected_total(draws.y, cells, ALL, draws.mass, e.prefixes or None), '按均价小数筛选总格数'
    scope, metric = GROUPS[key]
    info = proof.data[scope]
    mask = MASK[scope][board]
    count = mask.sum(1)
    title = label(scope)
    note = ''
    if metric == 'avg' and 'total' in info:
        return count, f'已知{title}总价，均价可反推件数'
    if metric == 'avg' and 'count' in info:
        metric, note = 'total', f'已知{title}件数，均价可反推总价'
    if metric == 'total' and 'avg' in info:
        return count, f'已知{title}均价，总价可反推件数'
    if metric == 'total' and 'per_cell' in info:
        metric, note = 'area', f'已知{title}每格均价，总价可反推占格'
    if metric == 'count':
        return count, note
    if metric == 'area':
        return (A[board]*mask).sum(1), note
    total = totals.get(scope)
    if total is None:
        total = (V[board]*mask).sum(1)
    if metric == 'total':
        step = price_step(scope)
        return np.rint(total / step) * step, note
    return projected_total(total, count, scope, draws.mass, e.counts.get(scope)), '按均价小数筛选件数和总价'


def gain(x, y):
    """Accept plain independent samples as well as compact posterior draws."""
    if isinstance(y, Draws):
        return y.gain(x)
    draws = Draws(y)
    return draws.gain(np.asarray(x)[draws.indices])


def category_gain(key, room, board, y, evidence, plan=None):
    """Average over possible category draws. A known outcome contributes zero."""
    values = V if key==5004 else proxies(room,('品质','品类'))
    required = {'full'} if key==5004 else {'quality','category'}
    signals = {}
    for cat in CATS:
        if not required <= (evidence.data[cat].keys() | evidence.data[ALL].keys()):
            signals[cat] = (MASK[cat][board]*values[board]).sum(1)
    cache = {(): 0}
    money = {(): 0}
    benefits = []
    def benefit(group):
        if group not in cache:
            cache[group] = gain(sum(signals[c] for c in group), y)
            money[group] = getattr(y,'last_ev',0)
        return cache[group]

    gains = []
    for group in combinations(CATS,2 if key==5002 else 1):
        new = tuple(c for c in group if c in signals)
        current = benefit(new)
        if plan and key != 5004 and current:
            # Both paid categories face the SAME future skill draws. Keep
            # the other category's value when just one overlaps. A coarser
            # answer cannot improve on the original because of binning noise.
            current = sum(p * min(current, benefit(tuple(c for c in new if c not in covered)))
                          for covered, p in plan.scenarios.items())
        if plan and key != 5004 and money[new]:
            expected = 0.
            for covered, p in plan.scenarios.items():
                other = tuple(c for c in new if c not in covered)
                benefit(other)
                expected += p*min(money[new],money[other])
            benefits.append(expected)
        else:
            benefits.append(money[new])
        gains.append(current)
    if isinstance(y,Draws):
        y.last_ev=round(sum(benefits)/len(benefits))
    return round(sum(gains)/len(gains))


def _random_gain(e, board, draws, val, count, fields, plan=None):
    """Uniform subsets without replacement. Balance inclusion across items.

    For k=1 integrate over every item. For larger k take cyclic windows of
    a random permutation, so each item appears in exactly k windows. An
    already identified slot still consumes a draw but earns no new credit.
    """
    present = A[board] > 0
    n = present.sum(1)
    signal = val[board]
    attributes = {'品质':Q, '品类':C, '轮廓':SHAPE}
    for i in e.grid.placed:
        pool = e.pools[i] & e.allowed
        if (pool.sum()==1 or ('单价' not in fields
                              and all(np.ptp(attributes[f][pool]) == 0 for f in fields))):
            signal[:,i] = 0.
    scale = np.maximum(1,n[:,None])
    retained = 1.
    if plan and '单价' not in fields:
        retained -= plan.item_overlap(board, present & (signal != 0), draws.mass, n)
    if count == 1:
        value = draws.gain(signal, (present & (signal != 0)) / scale)
        draws.last_ev = round(retained*draws.last_ev)
        return round(retained*value)
    rng = np.random.default_rng(734)
    permutation = np.argsort(rng.random(board.shape) + ~present, axis=1)
    shuffled = np.take_along_axis(signal, permutation, axis=1)
    slots = np.arange(board.shape[1])
    answer = shuffled.copy()
    for k in range(2, min(count,board.shape[1])+1):
        col = (slots + k-1) % scale
        answer += np.take_along_axis(shuffled,col,axis=1) * (n >= k)[:,None]
    value = draws.gain(answer, ((slots < n[:,None]) & (answer != 0)) / scale)
    draws.last_ev = round(retained*draws.last_ev)
    return round(retained*value)


def reveal_gain(key, room, board, draws, e, plan=None):
    if key in OUTLINES:
        group = OUTLINES[key]
        field = '品质' if key < 7000 else '品类'
        val = proxies(room, ('轮廓', field))
        value = draws.gain((MASK[group][board] * val[board]).sum(1))
        if plan and group in CATS:
            draws.last_ev=round(draws.last_ev*(1-plan.overlap[group]))
            return round(value * (1 - plan.overlap[group]))
        return value
    if key in (1001,1002):
        val = proxies(room, ('轮廓',) if key==1001 else ('品质',))
        return draws.gain(val[board].sum(1))
    family, count, fields = reveal(key)
    if key == 8106:
        val = A
    elif '单价' in fields or key in (8401,8402):
        val = V
    else:
        val = proxies(room, tuple(sorted(fields)))
    if family == 'random':
        return _random_gain(e,board,draws,val,count,fields,plan)
    # The participant does not get to pick a favourable tie. Integrate
    # over all tied items and keep each source board's combined mass at one.
    peak = Q if key in (8106,8401,14001,14002) else (V if key >= 16000 else A)
    ranks = peak[board]
    tied = ranks == ranks.max(1)[:,None]
    return draws.gain(val[board], tied/tied.sum(1)[:,None])


def rank(state,e,board,y,room,*,scoring=None):
    if not state.get('options'):
        return []
    evidence = Redundancy(state,e)
    plan = None
    if (state.get('agent', '叶瞬光') == '叶瞬光' and state.get('round', 1) <= 4
            and (state.get('round', 1) < 3 or state.get('likely_complete_cats')
                 or state.get('skill_categories'))):
        plan = SkillPlan(e)
    rows = []
    varied = bool(np.ptp(y))
    if varied:
        scoring = scoring or {}
        draws = Draws(y, scoring.get('source'))
        if state.get('costs') and not scoring.get('warning'):
            from .card_decision import attach
            attach(draws,room,state.get('round',1))
        board = board[draws.indices]
        totals = {s:arr[draws.indices] for s,arr in scoring.get('subtotals',{}).items()}
    for key in dict.fromkeys(map(int,state.get('options',[]))):
        if key not in CLUES:
            raise ValueError(f'未知或不可购买的线索：{key}')
        card = CLUES[key]
        price = [1000,3000,6000][list(ROOMS).index(room)]
        cost = state.get('costs',{}).get(str(key),price)
        if not isinstance(cost,int) or cost<0:
            raise ValueError('线索价格必须是非负整数')
        reason = evidence.reason(key)
        benefit, note = 0, ''
        if not reason and varied:
            draws.last_ev=0
            if key in GROUPS or key in (8001,8002,8201):
                answer,note = numeric(key,e,evidence,board,draws,totals)
                benefit = draws.gain(answer)
            elif key in (5001,5002,5004):
                benefit = category_gain(key,room,board,draws,evidence,plan)
            elif key in (8106,8401,8402) and key in e.known:
                note = '并列时可能抽到另一件，当前估价仅使用首次读数'
            else:
                benefit = reveal_gain(key,room,board,draws,e,plan)
        preview = {5001:'随机 1 种品类的品质',5002:'随机 2 种品类的品质',
                   5004:'随机 1 种品类的完整信息'}.get(key,card['preview'])
        row = dict(id=key,text=preview,gain=benefit,cost=cost,
                   score=benefit-cost, redundant=bool(reason),reason=reason)
        if (varied and not reason and draws.decision is not None and
                all(str(int(v)) in state['costs'] for v in state['options'])):
            row.update(decision_gain=draws.last_ev,decision_net=draws.last_ev-cost)
        if plan and varied and not reason:
            tag, detail = plan.explain(key, evidence)
            if tag:
                row['skill'] = tag
                note = '。'.join(filter(None, (note, detail)))
        if note:
            row['basis'] = note
        rows.append(row)
    # A richer reveal from the same population includes the poorer one.
    # Preserve both offers: a lower price can still make the latter preferable.
    reveals = [(r, *reveal(r['id'])) for r in rows if not r['redundant']]
    for row, family, count, fields in reveals:
        if family is None:
            continue
        row['gain'] = max(other['gain'] for other, kind, n, attrs in reveals
                          if kind == family and n <= count and attrs <= fields)
        row['score'] = row['gain'] - row['cost']
        if 'decision_gain' in row:
            row['decision_gain'] = max(other['decision_gain'] for other,kind,n,attrs in reveals
                                       if kind==family and n<=count and attrs<=fields)
            row['decision_net'] = row['decision_gain']-row['cost']
    return sorted(rows,key=lambda r:order_key(r['score'],r['cost'],r['id']))
