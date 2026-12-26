"""NumPy multi-task board model. Only pre-auction solids and sampled summaries enter inference."""
import json
from pathlib import Path

import numpy as np

from .catalog import A, DATA, GRADES, PAD, Q, ROOT
from .count_prior import geometry


PROFILE = (50_000, "叶瞬光")
VERSION = "board-cnn-v1"
MODEL = ROOT / "local" / "board-cnn-50000-叶瞬光.json"
THRESHOLD = 2_000_000
CHANNELS = 7
WIDTH = 10
SHAPES = ((9*CHANNELS, WIDTH), (WIDTH,), (9*WIDTH, WIDTH), (WIDTH,), (WIDTH, 5), (5,))
COUNT_SHAPES = ((36, 8), (8,), (72, 8), (8,), (8, 1), (1,))
# Shared total, occupied area, A/S/Z count heads in per-cell units.
OFFSET = np.array([.30, .86, .080, .040, .0035], dtype=np.float32)
SCALE = np.array([1., 3., .55, .4, .14], dtype=np.float32)


def encode(items, partial=()):
    """Seven channels. A dashed mark affects extent only, never occupancy or quality."""
    geo = geometry(items, partial)
    if geo is None:
        raise ValueError("缺少完整的非重叠实线轮廓")
    plane = np.zeros((10, 12, CHANNELS), dtype=np.float32)
    plane.reshape(120, CHANNELS)[:geo[3], 3] = 1
    for item in items:
        x, y = item['x'] - 1, item['y'] - 1
        plane[y:y+item['h'], x:x+item['w'], 1] = 1
        plane[y, x, 2] = 1
        q = item.get('q')
        if q in ('A', 'S', 'Z'):
            plane[y, x, 4+'ASZ'.index(q)] = 1
    plane[:, :, 0] = 1 - plane[:, :, 1]
    return plane


def patches(x):
    """3x3 windows with zero padding. Copies are bounded by the batch size."""
    n, h, w, c = x.shape
    out = np.zeros((n, h, w, 3, 3, c), dtype=x.dtype)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            out[:, max(-i, 0):h-max(i, 0), max(-j, 0):w-max(j, 0), i+1, j+1] = (
                x[:, max(i, 0):h-max(-i, 0), max(j, 0):w-max(-j, 0)])
    return out.reshape(n*120, 9*c)


def forward(params, x, *, cache=None):
    """Shared convolutions and a masked spatial sum. No receipt or solver layout."""
    a, b, d, e, w, k = params
    free = x[:, :, :, 0].reshape(-1, 120, 1)
    width, tasks = w.shape
    f = patches(x[:, :, :, :a.shape[0]//9])
    h = f @ a + b
    nxt = patches(np.maximum(h, .1*h).reshape(len(x), 10, 12, width))
    z = nxt @ d + e
    pooled = (np.maximum(z, .1*z).reshape(len(x), 120, width)*free).sum(1)
    count = free.sum(1)
    if cache is not None:
        cache.extend((f, h, nxt, z, free, pooled, count))
    return (pooled @ w + count*k)*SCALE[:tasks] + count*OFFSET[:tasks]


def spatial(nets, x):
    return np.maximum(0., np.mean([forward(net, x) for net in nets], axis=0))


def specialist(nets, x):
    return np.mean([np.maximum(0., forward(net, x)[:, 0]) for net in nets], axis=0)


def posterior(state, evidence, board, parts):
    """Summarise the *same* hidden slots used by hidden_beta. No new draws."""
    items = state.get('items', ())
    if not items or board is None or 'hidden_value' not in parts:
        return None
    unseen = board[:, len(items):]
    n = (unseen != PAD).sum(1)
    area = A[unseen].sum(1)
    visible = sum(i['w']*i['h'] for i in items)
    valid = (area + visible >= evidence.lo) & (area + visible <= evidence.hi)
    if evidence.counts.get('全箱'):
        valid &= np.isin(n+len(items), list(evidence.counts['全箱']))
    total = evidence.known.get(8201)
    if total is not None:
        valid &= n+len(items) == total
    all_grades = Q[board]
    grades = all_grades[:, len(items):]
    for q in GRADES:
        domain = evidence.counts.get(q)
        if domain:
            valid &= np.isin((all_grades == GRADES.index(q)).sum(1), list(domain))
    if not valid.any():
        return None
    rows = np.column_stack([n, area] + [(grades == GRADES.index(q)).sum(1) for q in 'ASZ'])[valid]
    # One record per distinct joint count vector, even on a 12k-draw retry.
    packed = np.ascontiguousarray(rows, dtype='u1').view('V5').ravel()
    unique, mass = np.unique(packed, return_counts=True)
    return dict(vectors=unique.view('u1').reshape(-1, 5), mass=mass,
                mean=rows.mean(0), median=np.median(rows, axis=0),
                p_z=float(np.mean(rows[:, 4] > 0)),
                p_high=float(np.mean(parts['hidden_value'][valid] >= THRESHOLD)),
                visible=visible)


LOCAL = ('value', 'p_z', 'p_high')
N_FEATURES = 10
MIN_LOCAL = 20


def factors(x, post, pred):
    """Transfer frozen CNN features into small local residual heads."""
    gaps = (pred-post['mean']) / [5, 10, 3, 2, .75]
    return np.clip([1., *gaps, post['p_z']-.25, post['p_high']-.3,
                    (x[0]-3)/2, (x[6]*np.exp(x[7])-1_500_000)/2_000_000], -3., 3.)


def project(post, n, pred, enabled):
    """Select one sampled (count, area, A, S, Z) tuple. Never round grades independently."""
    idx = post['vectors'][:, 0] == n
    candidates = post['vectors'][idx, 1:]
    if not len(candidates):
        return None
    target = np.array(post['median'][1:], dtype=float)
    for i, (key, weight) in enumerate(zip(('cells', 'A', 'S', 'Z'), (.5, .25, .25, .25))):
        if key in enabled:
            target[i] += weight*(pred[i+1]-target[i])
    dist = np.abs(candidates-target) @ np.array([1/7, 1/2, 2/3, 2.])
    best = np.lexsort((-post['mass'][idx], dist))[0]
    return dict(zip(('cells', 'A', 'S', 'Z'), map(int, candidates[best])))


def adjust(x, heads, post, pred, model, count_net, warning, *, count_prior=None):
    """Return a separate advisory result, leaving the math and original heads untouched."""
    from .hidden_beta import MIN_MATCHES, _head
    count, value = heads['hidden_count'], heads['hidden_value']
    enabled = model['enabled']
    n = count['estimate']
    if (pred is None or n is None or count['status'] == 'unavailable'
            or value.get('estimate') is None or n == 0):
        return heads
    used = []
    if ('count' in enabled and count['status'] != 'exact' and count['low'] < count['high']
            and count_net.get('support', 0) >= MIN_MATCHES):
        opts = np.unique(post['vectors'][:, 0].astype(int))
        opts = opts[(opts >= count['low']) & (opts <= count['high'])]
        if len(opts):
            features = x.copy()
            features[11] = pred[0] if count_prior is None else count_prior
            new = _head(features, count_net, count['base'], count['low'], count['high'], opts)
            n = new['estimate']
            branch = '多任务' if count_prior is None else '件数专用'
            count = dict(count, estimate=n, before_cnn=count['estimate'],
                         reason=f'本机残差校正与{branch} CNN 各占一半')
            used.append('count')
    out = dict(heads, hidden_count=count)
    if not n:
        if value['status'] != 'exact':
            out['hidden_value'] = dict(value, estimate=0)
        return out
    if warning:
        return out
    joint = project(post, n, pred, enabled)
    if joint is None:
        return heads
    joint.update(empty=120-post['visible']-joint['cells'])
    used.extend(k for k in ('cells', 'A', 'S', 'Z') if k in enabled)
    features = factors(x, post, pred)
    for name in LOCAL:
        coeff = model['heads'].get(name)
        learned = name in enabled and coeff is not None
        shift = float(features @ coeff['coef']) if learned else 0.
        if name == 'value':
            if learned and value['status'] != 'exact' and value['low'] < value['high']:
                proposed = (value['estimate'] + value['base'] + 1_000_000*shift)/2
                est = round(min(value['cap'], value['high'], max(value['low'], proposed)))
                out['hidden_value'] = dict(value, estimate=est, before_cnn=value['estimate'],
                                           reason='本机残差与 CNN 隐藏价值校正')
                used.append(name)
        else:
            p = post[name]
            # No evidence for a second class in this sample: do not manufacture it.
            if learned and 0 < p < 1:
                p = min(1., max(0., p + shift))
                used.append(name)
            joint[name] = p
    joint.update(version=VERSION, used=used, threshold=THRESHOLD,
                 count_source=('specialist' if count_prior is not None else 'joint')
                              if 'count' in used else 'baseline')
    out['board_cnn'] = joint
    return out


def _weights(layers, shapes):
    if not isinstance(layers, list) or len(layers) != 3:
        raise ValueError("棋盘 CNN 缺少参数")
    nets = []
    for raw in layers:
        arrays = [np.asarray(p, dtype=float) for p in raw]
        if (tuple(p.shape for p in arrays) != shapes
                or not all(np.all(np.abs(p) <= 100.) for p in arrays)):
            raise ValueError("棋盘 CNN 参数无效")
        nets.append([p.astype('f') for p in arrays])
    return nets


def validate(data):
    if (not isinstance(data, dict) or data.get('version') != VERSION
            or data.get('catalog') != DATA['version'] or data.get('threshold') != THRESHOLD
            or data.get('profile') != list(PROFILE)):
        raise ValueError("棋盘 CNN 版本或场次不匹配")
    enabled = data['enabled']
    if not isinstance(enabled, list) or not set(enabled) <= {'count', 'cells', 'A', 'S', 'Z', *LOCAL}:
        raise ValueError("未知的棋盘预测项")
    nets = _weights(data['nets'], SHAPES)
    solo = _weights(data['specialist'], COUNT_SHAPES) if 'specialist' in data else None
    heads = data['heads']
    if (not isinstance(heads, dict) or not set(heads) <= set(LOCAL)
            or set(enabled).intersection(LOCAL)-heads.keys()):
        raise ValueError("棋盘 CNN 缺少本机参数")
    for h in heads.values():
        if not isinstance(h['coef'], list) or any(type(v) not in (int, float) for v in h['coef']):
            raise ValueError("棋盘 CNN 本机权重无效")
        weights = np.asarray(h['coef'], dtype=float)
        if (type(h['support']) is not int or h['support'] < MIN_LOCAL
                or weights.shape != (N_FEATURES,) or not np.all(np.abs(weights) <= 100.)):
            raise ValueError("棋盘 CNN 本机校正无效")
    return dict(nets=nets, specialist=solo, enabled=enabled, heads=heads)


def load(path=None):
    try:
        with Path(path or MODEL).open('rb') as f:
            raw = f.read(512_001)
        if len(raw) <= 512_000:
            return validate(json.loads(raw))
    except (OSError, KeyError, ValueError, TypeError, AttributeError, ArithmeticError,
            MemoryError, RecursionError):
        pass
    return None


def enrich(model, state, result, evidence, board, parts, heads, count_net):
    from .hidden_beta import features, MIN_MATCHES
    if (not model or (state['room'], state['agent']) != PROFILE or not state.get('items')
            or count_net.get('support', 0) < MIN_MATCHES or board is None
            or not heads['hidden_count'].get('estimate') or heads['hidden_value'].get('estimate') is None):
        return heads
    x = features(state, result, heads['hidden_count']['base'], heads['hidden_value']['base'])
    if x[11] < 0:
        return heads
    post = posterior(state, evidence, board, parts)
    if post is None:
        return heads
    plane = encode(state['items'], state.get('partial', ()))
    pred = spatial(model['nets'], plane[None])[0]
    solo = specialist(model['specialist'], plane[None])[0] if model.get('specialist') else None
    return adjust(x, heads, post, pred, model, count_net, bool(result.get('warnings')), count_prior=solo)
