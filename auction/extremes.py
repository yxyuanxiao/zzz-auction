"""Constraints from a verified, located largest or most valuable reveal."""
import numpy as np

from .catalog import A, V


def locations(e):
    """Only an identified solid rectangle can be a maximum witness."""
    area, price = set(), set()
    fields = ('x', 'y', 'w', 'h')
    found = {tuple(e.state['items'][i][k] for k in fields): i for i in e.grid.placed}
    for card in e.state.get('extremes', ()):
        if not isinstance(card, dict) or any(type(card.get(k)) != int for k in fields):
            continue
        index = found.get(tuple(card[k] for k in fields))
        if index is None:
            continue
        if card.get('kind') == 'area' and card.get('clue') in (15001,15003,15004,15006,15007):
            area.add(index)
        if card.get('kind') == 'price' and card.get('clue') in (16001,16002,16004,16006,16007):
            price.add(index)
    return sorted(area), sorted(price)


def apply(e):
    """All tied witnesses must share the extremal value, not the same ID."""
    for ids, attr, title, unit in ((e.max_area_at, A, '最大占格', ' 格'),
                                   (e.max_price_at, V, '最高单价', ' 币')):
        if not ids:
            continue
        pools = [p & e.allowed for p in e.pools]
        if not all(p.any() for p in pools):
            raise ValueError('极值卡与已见物品冲突，请复核轮廓')
        floor = max(attr[p].min() for p in pools)
        common = set.intersection(*(set(attr[pools[i]]) for i in ids))
        values = sorted(int(v) for v in common if v >= floor)
        if not values:
            raise ValueError(f'{title}卡与其他藏品或并列线索冲突')
        e.allowed &= attr <= values[-1]
        e.hidden &= e.allowed
        for i, pool in enumerate(pools):
            e.pools[i] = pool & (np.isin(attr, values) if i in ids else e.allowed)
        text = f'{title}卡已定位，其他物品最多 {values[-1]:,}{unit}，允许并列'
        if text not in e.deductions:
            e.deductions.append(text)


def condition(e, board, w):
    # The global cap alone cannot enforce the actual price of an uncertain
    # witness. Check against the final catalogue draws, including Z redraws.
    if e.max_price_at:
        maximum = V[board].max(axis=1)
        for i in e.max_price_at:
            w[V[board[:, i]] != maximum] = -np.inf
        if not np.isfinite(w).any():
            raise ValueError('未采到满足最高单价卡的组合，请复核该卡揭示位置')
