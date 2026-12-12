"""3.4 数据接口。只读取本地公开数据文件，不导入第三方项目。"""
import json
from collections import Counter
from functools import lru_cache

import numpy as np

from .metadata import AGENTS, CATS, CLUES, DATA, GRADES, GROUPS, LOG, REF, ROOMS, ROOT, SIZES

# Conservative cross-source deduplication. These three box values also
# occur in the two evaluation archives, including one identical grade vector.
EXCLUDED_PRIOR_MATCHES = {
    '5ff546233dc941849d80b45d3b46f5a9', 'b537098d603f4e759abdfa745f80bac3',
    '756d4013e3934f12a9c6f4b89cc531e6',
}
# Last index is the padding token, never selected as a real item.
ITEMS = DATA['items']
PAD = len(ITEMS)
Q = np.array([GRADES.index(m['q']) for m in ITEMS]+[-1])
C = np.array([CATS.index(m['cat']) for m in ITEMS]+[-1])
A = np.array([m['w']*m['h'] for m in ITEMS]+[0])
V = np.array([m['price'] for m in ITEMS]+[0], dtype=float)
SHAPE = np.array([10*m['w']+m['h'] for m in ITEMS]+[0])
MASK = {'全箱': A>0, **{g: Q==j for j,g in enumerate(GRADES)},
        **{c: C==j for j,c in enumerate(CATS)}, **{n: A==n for n in SIZES}}


def normalize_cat(s):
    return {'服饰日用':'日用服饰','音像制品':'音像文件','工业制品':'工业物资'}.get(s,s)


@lru_cache(None)
def prior(room):
    """Real room count vectors + smoothed, shape-aware catalogue frequencies."""
    js = (REF / 'bidding-guestimate/js/data.js').read_text(encoding='utf8')
    obj, _ = json.JSONDecoder().raw_decode(js[js.index('{'):])
    grouped = Counter()
    for m in obj['items']:
        grouped[obj['rarities'][m['r']], obj['types'][m['t']], m['w'], m['h'], m['v']] += m['p']
    keys = [(m['q'],m['cat'],m['w'],m['h'],m['price']) for m in ITEMS]
    copies = Counter(keys)
    p = np.array([grouped[key]/copies[key] for key in keys]+[0.])
    if not np.all(p[:-1] > 0):
        raise ValueError('两个仓库的图鉴版本不匹配')
    rows, values = [], []
    shapes = Counter()
    if room == 100000:
        games = json.loads((REF / 'ZZZ-Auction-Sim/data/matches_dataset.json').read_bytes())
        for g in games['records']:
            if g['match_id'] in EXCLUDED_PRIOR_MATCHES:
                continue
            if g['entry_fee'] != room or not 88 <= g['occupied_cells'] <= 120:
                continue
            row = [g['quality_counts'][q] for q in GRADES]
            if sum(row) == g['item_count'] and g['box_value'] > 0:
                rows.append(row)
                values.append(g['box_value'])
    else:
        name = 'elite' if room else 'public'
        games = json.loads((REF / f'auction-tycoon-mumu/data/{name}.json').read_bytes())
        for g in games['matches']:
            slots = g['slots']
            freq = Counter(i['rarity'] for i in slots)
            if freq[None] or g['sample']['value'] <= 0:
                continue
            rows.append([freq[q] for q in GRADES])
            values.append(g['sample']['value'])
            shapes.update((i['rarity'],10*i['width']+i['height']) for i in slots)
    counts = np.array(rows)
    for j,q in enumerate(GRADES):
        ix = Q==j
        p[ix] /= p[ix].sum()
        if shapes:
            for code in np.unique(SHAPE[ix]):
                m = ix & (SHAPE==code)
                # 60 pseudo-observations avoid zero probabilities on rare shapes.
                p[m] *= (60 + shapes[q,code]/p[m].sum())/(60 + counts[:,j].sum())
    # Fit room-specific grade prices by regularised regression, then tilt
    # probabilities *within* each grade without modifying catalogue prices.
    base = np.array([p[Q==j] @ V[Q==j] for j in range(5)])
    x = counts * base / 1e6
    penalty = np.eye(5)*max(12, len(x)*.10)
    ratio = np.linalg.solve(x.T@x+penalty, x.T@(np.array(values)/1e6)+penalty.sum(axis=0))
    ratio *= np.mean(values) / (counts.mean(0) @ (base*ratio))
    for j in range(5):
        ix = Q==j
        v = V[ix]/base[j]
        lo, hi = -3., 1.
        for _ in range(22):
            mid = (lo+hi)/2
            w = p[ix]*np.exp(mid*v)
            if w@v/w.sum() > np.clip(ratio[j],.4,1.6):
                hi = mid
            else:
                lo = mid
        p[ix] = w/w.sum()
    return counts, p, int(np.median(values))
