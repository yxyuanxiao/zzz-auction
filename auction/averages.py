"""Invert two-decimal prices using the integer units in the item catalogue."""
from functools import lru_cache
from math import gcd

from .catalog import GRADES, MASK, V


@lru_cache(None)
def price_step(scope):
    return gcd(*map(int, V[MASK[scope]]))


@lru_cache(1024)
def cents(value):
    m = round(value * 100)
    if m / 100 != value:
        raise ValueError('均价请按游戏显示输入，最多两位小数')
    return m


def rounded_total(mean, n, step=50):
    """Return the only possible subtotal for this denominator, or None.

    For n <= 120 the uncertainty in the subtotal is at most 0.60 coins.
    A half-cent can round up, or to the even cent on a ties-to-even client.
    Keep both possibilities where these rules differ.
    """
    if not n or not mean:
        return 0 if not n and not mean else None
    m = cents(mean)
    scaled = int(n) * m
    total = (scaled + 50 * step) // (100 * step) * step
    delta = 2 * (100 * total - scaled)
    if -n <= delta < n or (delta == n and m % 2 == 0):
        return total
    return None


def _describe(scope, mean, unit, mapping):
    label = (f'{scope} 格藏品' if isinstance(scope,int) else
             f'{scope} 级' if scope in GRADES else scope)
    pairs = sorted(mapping.items())
    prefix = f'{label}每{unit}均价 {mean:,.2f}，总价按 {price_step(scope):,} 币的倍数筛选'
    if len(pairs)==1:
        n,total = pairs[0]
        return f'{prefix}，确定 {n} {unit}，总价 {total:,}'
    if len(pairs)>5:
        steps = {(b-a,y-x) for (a,x),(b,y) in zip(pairs,pairs[1:])}
        if len(steps)==1:
            dn,dt = steps.pop()
            n,t = pairs[0]
            last,end = pairs[-1]
            return (f'{prefix}，候选 {n} 至 {last} {unit}，每增加 {dn} {unit}，'
                    f'总价增加 {dt:,}（{t:,} 至 {end:,}）')
    return prefix + '，候选 ' + '、'.join(f'{n} {unit} → {v:,}' for n,v in pairs)


def describe(e, *, whole=False):
    """Show only candidates left after arithmetic, catalogue and packing checks."""
    for kind,unit,domains in [('avg','件',e.domains),('per_cell','格',e.cell_domains)]:
        for scope,mapping in domains.items():
            if (scope=='全箱') != whole:
                continue
            if scope=='全箱' and e.targets:
                totals = set(e.targets.values())
                mapping = {n:v for n,v in mapping.items() if v in totals}
            if mapping:
                yield _describe(scope,e.groups[scope][kind],unit,mapping)
