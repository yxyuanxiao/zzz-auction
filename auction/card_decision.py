"""Display-only value of information at a one-tick clearing-price proxy."""
from functools import lru_cache

import numpy as np

from .metadata import ROOMS
from .rush import market, WIDTH


@lru_cache(8)
def payoff_table(room,turn):
    m=market(room)
    if m is None:
        return None
    valid=(m.end>=turn)
    if valid.sum()<30:
        return None
    rival=m.rival[valid]
    cost=m.wait_cost[valid]
    required=m.required[valid]
    log=m.centres[valid]
    start,step=ROOMS[room]
    # Policy column zero passes; each subsequent column is a legal ceiling.
    idx=1+(required-start)//step
    n=int(idx.max())+1
    if n>200:
        return None
    grid=np.arange(0,int(np.exp(log.max()))+100001,50000)
    rows=[]
    for value in grid:
        p=np.exp(-.5*((np.log(max(50000,value))-log)/WIDTH)**2)
        # Sparse tails fall back toward the room distribution.
        p+=15/len(log)
        p/=p.sum()
        rebate=np.where(rival, np.maximum(0,cost-value)//4,0)
        net=value-required-rebate
        rows.append(np.bincount(idx,weights=p*net,minlength=n).cumsum())
    return np.asarray(rows)


class Decision:
    """Choose limits on three folds, score on the fourth. Source copies stay together."""
    def __init__(self,draws,table):
        rows=np.clip(np.rint(draws.y/50000).astype(int),0,len(table)-1)
        self.u=table[rows]
        self.mass=draws.mass
        self.fold=np.random.default_rng(327).permutation(len(rows))%4

    def evaluate(self,joint):
        # Subtract the unchanged pass alternative on the same held-out worlds.
        # Omitted draws are already-known answers and contribute no increment.
        raw=np.column_stack((self.mass,joint))
        total=raw.T@self.u
        gain=0.
        for f in range(4):
            hold=self.fold==f
            scored=raw[hold].T@self.u[hold]
            train=total-scored
            control=int(train[0].argmax())
            support=raw[~hold,0].sum()
            if support<.25:
                return 0
            # A rare answer borrows twelve effective observations from the parent.
            regularizer=12*float(self.mass@self.mass)/support
            policy=np.argmax(train[1:]+regularizer*train[0],axis=1)
            gain+=float((scored[np.arange(1,len(raw.T)),policy]-scored[1:,control]).sum())
        return max(0,round(gain))


def attach(draws,room,turn):
    if room!=50000 or turn>4 or float(draws.mass@draws.mass)>1/80:
        return
    table=payoff_table(room,turn)
    if table is not None:
        draws.decision=Decision(draws,table)
