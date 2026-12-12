"""Estimate value of information for the cards actually offered."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from .catalog import A,C,Q,V,MASK,SHAPE,CATS,GROUPS,CLUES,ROOMS,prior
from .redundancy import OUTLINES, Redundancy


@lru_cache(None)
def proxies(room,fields):
    counts, p, _ = prior(room)
    key = np.zeros(len(p),int)
    for col in fields:
        key = key*100+{'品类':C,'品质':Q,'轮廓':SHAPE}[col]
    _, indices = np.unique(key, return_inverse=True)
    w = p*counts.mean(axis=0)[Q]
    return (np.bincount(indices,w*V)/np.maximum(1.e-15,np.bincount(indices,w)))[indices]


def observation(key, room, board, rng):
    area = A[board]
    n = (area>0).sum(1)
    if key==8001:
        return Q[board].max(1)
    if key==8002:
        return V[board].sum(1)/area.sum(1)
    if key==8201:
        return n
    if key in (5001,5002,5004):
        # Random, distinct categories. 5004 shows complete items.
        selected = np.argsort(rng.random((len(board),len(CATS))),axis=1)
        mask = C[board]==selected[:,0,None]
        if key==5002:
            mask |= C[board]==selected[:,1,None]
        val = V if key==5004 else proxies(room,('品质','品类'))
        return (mask*val[board]).sum(1)
    if key in GROUPS:
        group, metric = GROUPS[key]
        mask = MASK[group][board]
        if metric=='count':
            return mask.sum(1)
        if metric=='area':
            return (area*mask).sum(1)
        total = (V[board]*mask).sum(1)
        if metric=='avg':
            return total/np.maximum(1,mask.sum(1))
        return total
    # Convert partial reveals to their catalogue expectations. The simulated
    # answer uses only the attributes actually exposed by this card.
    text = CLUES[key]['text']
    fields = tuple(f for f in ('轮廓','品质','品类') if f in text.replace('最高品质',''))
    if 3001<=key<=3005:
        fields += ('品质',)
    if 7001<=key<=7006:
        fields += ('品类',)
    if key==8106:
        val = A
    elif '完整信息' in text or key in (8401,8402):
        val = V
    else:
        val = proxies(room,fields)
    if key in (1001,1002):
        return val[board].sum(1)
    if key in OUTLINES:
        return (MASK[OUTLINES[key]][board]*val[board]).sum(1)
    u = rng.random(board.shape)
    if 2001<=key<=2706:
        count = min(board.shape[1],key%10)
        rows = np.argpartition(u+(area==0),count-1,axis=1)[:,:count]
        return np.take_along_axis(val[board],rows,axis=1).sum(1)
    peak = Q if key in (8106,8401,14001,14002) else (V if key>=16000 else A)
    ix = (peak[board]+u).argmax(1)
    return val[board[np.arange(len(board)),ix]]


def gain(x, y):
    """Out-of-fold reduction in MAE, with shrinkage for small answer buckets."""
    # Discrete observations get one bin per distinct value, continuous
    # observations get at most 16 equiprobable bins.
    values = np.unique(x)
    if len(values)<2 or np.ptp(y)==0:
        return 0
    if len(values)>16:
        edges = np.unique(np.quantile(x,np.arange(1,16)/16))
        b = np.searchsorted(edges,x)
    else:
        b = np.searchsorted(values,x)
    delta = 0.
    for train in (np.arange(len(x))%2==0,np.arange(len(x))%2==1):
        base = np.median(y[train])
        estimate = np.full(b.max()+1,base)
        for j in range(len(estimate)):
            part = y[train & (b==j)]
            if len(part):
                estimate[j] += (np.median(part)-base)*len(part)/(len(part)+12)
        delta += (np.abs(y[~train]-base)-np.abs(y[~train]-estimate[b[~train]])).sum()
    return max(0,round(delta/len(x)))


def category_gain(key,room,board,y,evidence):
    """Average over possible category draws. A known outcome contributes zero."""
    values = V if key==5004 else proxies(room,('品质','品类'))
    required = {'full'} if key==5004 else {'quality','category'}
    signals = {}
    for cat in CATS:
        if not required <= (evidence.data[cat].keys() | evidence.data['全箱'].keys()):
            signals[cat] = (MASK[cat][board]*values[board]).sum(1)
    gains = []
    for group in combinations(CATS,2 if key==5002 else 1):
        new = [signals[c] for c in group if c in signals]
        gains.append(gain(sum(new),y) if new else 0)
    return round(sum(gains)/len(gains))


def rank(state,e,board,y,room):
    if not state.get('options'):
        return []
    evidence = Redundancy(state,e)
    rows = []
    for key in dict.fromkeys(map(int,state.get('options',[]))):
        if key not in CLUES:
            raise ValueError(f'未知或不可购买的线索：{key}')
        card = CLUES[key]
        price = [1000,3000,6000][list(ROOMS).index(room)]
        cost = state.get('costs',{}).get(str(key),price)
        if not isinstance(cost,int) or cost<0:
            raise ValueError('线索价格必须是非负整数')
        reason = evidence.reason(key)
        benefit = 0
        if not reason and np.ptp(y):
            if key in (5001,5002,5004):
                benefit = category_gain(key,room,board,y,evidence)
            else:
                answer = observation(key,room,board,np.random.default_rng(73+key))
                benefit = gain(answer,y)
        preview = {5001:'随机 1 种品类的品质',5002:'随机 2 种品类的品质',
                   5004:'随机 1 种品类的完整信息'}.get(key,card['preview'])
        rows.append(dict(id=key,text=preview,gain=benefit,cost=cost,
                         score=benefit-cost, redundant=bool(reason),reason=reason))
    return sorted(rows,key=lambda r:(-r['score'],r['cost'],r['id']))
