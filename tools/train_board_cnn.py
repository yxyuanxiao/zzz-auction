"""Train the public shared convolutions, then fit local heads with chronological evaluation."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from auction import LOG, hidden_beta, predict
from auction import board_cnn as cnn
from auction.boards import geometry as rectangle
from auction.catalog import GRADES, REF
from auction.collection import board_training_examples
from auction.count_prior import geometry
from auction.item_memory import screen_state
from auction.partial_labels import hidden_bounds
from tools import beta_train

SEEDS = (341, 927, 1729)


def public_examples():
    """JD-SkQ/auction-tycoon-mumu, data/elite.json (CC BY-NC 4.0).

    No per-item prices here. Use the same five masks as fit_count_prior,
    with an independent stream for incomplete quality observations.
    """
    games = json.loads((REF / 'auction-tycoon-mumu/data/elite.json').read_bytes())['matches']
    rng, quality = np.random.default_rng(341), np.random.default_rng(832)
    x, y = [], []
    for game in games:
        slots = game['slots']
        if game['sample']['value'] <= 0 or any(i['rarity'] not in tuple(GRADES) for i in slots):
            continue
        items = [dict(x=i['left'], y=i['top'], w=i['width'], h=i['height'], q=i['rarity'])
                 for i in slots]
        if geometry(items) is None:
            continue
        for chance in (.1, .25, .45, .65, .8):
            visible, hidden = [], []
            for item in items:
                if rng.random() < chance:
                    visible.append(item if quality.random() < .85 else dict(item, q=None))
                else:
                    hidden.append(item)
            x.append(cnn.encode(visible))
            y.append(structure(hidden))
    return np.array(x), np.array(y, np.float32)


def structure(items):
    return [len(items), sum(i['w']*i['h'] for i in items),
            *(sum(i['q'] == q for i in items) for q in 'ASZ')]


def initialize(seed, *, single=False):
    rng = np.random.default_rng(seed)
    shapes = cnn.COUNT_SHAPES if single else cnn.SHAPES
    gains = {1:.18, 5:.12}
    return [np.zeros(shape, 'f') if len(shape) == 1 else
            rng.normal(0, gains.get(shape[1], 1.15)/np.sqrt(shape[0]), shape).astype('f')
            for shape in shapes]


def unpatch(g):
    n, c = len(g)//120, g.shape[1]//9
    out = np.zeros((n, 10, 12, c), dtype=g.dtype)
    t = g.reshape(n, 10, 12, 3, 3, c)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            out[:, max(i, 0):10-max(-i, 0), max(j, 0):12-max(-j, 0)] += (
                t[:, max(-i, 0):10-max(i, 0), max(-j, 0):12-max(j, 0), i+1, j+1])
    return out.reshape(-1, c)


def gradient(params, x, y):
    cache = []
    pred = cnn.forward(params, x, cache=cache)
    f, h, nxt, z, free, pooled, count = cache
    _, _, d, _, w, _ = params
    # Normalise each loss to avoid measuring all five tasks in square cells.
    gain = (np.array([1., .32, .35, .35, .28], 'f') / cnn.SCALE)[:w.shape[1]]
    error = (pred-y)*gain
    dy = error*(gain*cnn.SCALE[:w.shape[1]])/len(x)
    dz = ((dy @ w.T)[:, None, :]*free).reshape(-1, w.shape[0])
    dz[z < 0] *= .1
    dh = unpatch(dz @ d.T)
    dh[h < 0] *= .1
    return .5*np.mean((error**2).sum(1)), [
        f.T @ dh, dh.sum(0), nxt.T @ dz, dz.sum(0), pooled.T @ dy, (dy*count).sum(0)]


def fit(seed, x, y, epochs=40):
    """Mini-batch Adam with a cosine learning rate. No deep learning runtime needed."""
    params = initialize(seed, single=y.shape[1] == 1)
    rng = np.random.default_rng(seed+312)
    v = [np.zeros_like(a) for a in params]
    u = [np.zeros_like(a) for a in params]
    step = 0
    for epoch in range(epochs):
        lr = .003*(.08+.92*.5*(1+np.cos(np.pi*epoch/epochs)))
        order = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            batch = order[start:start+128]
            loss, grads = gradient(params, x[batch], y[batch])
            if not np.isfinite(loss):
                raise ValueError('CNN 训练出现非有限值')
            step += 1
            for i, (a, g) in enumerate(zip(params, grads)):
                u[i] *= .9
                u[i] += .1*g
                v[i] *= .999
                v[i] += .001*g*g
                a -= lr*np.sqrt(1-.999**step)/(1-.9**step)*u[i]/(np.sqrt(v[i])+1e-8)
    return params


def shared():
    x, y = public_examples()
    print(f'公开棋盘 {len(x)//5} 局 · 遮挡 {len(x)} 次 · 每个网络 {sum(map(np.prod, cnn.SHAPES))} 个参数', flush=True)
    nets, solo = [], []
    for seed in SEEDS:
        nets.append(fit(seed, x, y))
        solo.append(fit(seed, x, y[:, :1]))
        print(f'多任务和件数专用 CNN 已训练 {len(nets)}/{len(SEEDS)}', flush=True)
    return len(x)//5, nets, solo


class Observations:
    """The estimator sees no target, saved forecast or live personal model."""
    def estimate(self, state, result, evidence, board, parts):
        heads = hidden_beta.predict(state, result, evidence, board, parts, {})
        if (all('base' in heads[k] for k in hidden_beta.FIELDS) and state.get("items")
                and all('w' in i and 'h' in i for i in state['items'])):
            heads['draws'] = cnn.posterior(state, evidence, board, parts)
        return heads


def receipt_targets(state, board, bounds, actual):
    visible = {rectangle(i) for i in state.get('items', [])}
    hidden = [i for i in board['items'] if rectangle(i) not in visible]
    all_known = all(i.get('q') in tuple(GRADES) for i in hidden)
    target = dict(count=len(hidden), cells=sum(i['w']*i['h'] for i in hidden))
    if all_known:
        target.update(zip('ASZ', structure(hidden)[2:]))
        target['p_z'] = int(target['Z'] > 0)
    if bounds[1]-bounds[0] <= .02*actual:
        target['value'] = sum(bounds)/2
    if bounds[0] >= cnn.THRESHOLD or bounds[1] < cnn.THRESHOLD:
        target['p_high'] = int(bounds[0] >= cnn.THRESHOLD)
    return target


def replay(path, nets, solo):
    """One verified last snapshot per round. Retain derived numbers, never raw screens."""
    games = {}
    for sample in board_training_examples(path, *cnn.PROFILE):
        state = sample['observation']['state']
        board = sample['label']['settlement_board']
        actual = sample['label']['box_value']
        try:
            bounds = hidden_bounds(screen_state(state), board, actual)
            if bounds is None:
                continue
            r = predict(state, beta=Observations())
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        heads = r['beta']
        if not all('base' in heads[k] for k in hidden_beta.FIELDS):
            continue
        base = {k: heads[k]['base'] for k in hidden_beta.FIELDS}
        x = hidden_beta.features(state, r, *base.values())
        post = heads.pop('draws', None)
        spatial = single = None
        if post is not None and x[11] >= 0:
            plane = cnn.encode(state['items'], state.get('partial', ()))
            spatial = cnn.spatial(nets, plane[None])[0]
            single = cnn.specialist(solo, plane[None])[0]
        target = receipt_targets(state, board, bounds, actual)
        labels = {}
        if heads['hidden_count']['status'] != 'exact':
            labels['hidden_count'] = target['count']
        if heads['hidden_value']['status'] != 'exact' and 'value' in target:
            labels['hidden_value'] = target['value']
        if not labels and spatial is None:
            continue
        key = sample['match_id']
        if key not in games:
            games[key] = dict(start=datetime.fromisoformat(sample['observed_at']).timestamp(),
                              end=datetime.fromisoformat(sample['settled_at']).timestamp(), rows=[])
            if len(games) % 20 == 0:
                print(f'本机逐局复算 · {len(games)} 局', flush=True)
        games[key]['rows'].append(dict(x=x, base=base, labels=labels, heads=heads, post=post,
                                        spatial=spatial, solo=single, truth=target, warn=bool(r['warnings'])))
    return sorted(games.values(), key=lambda g: g['start'])


OUTPUTS = ('count', 'cells', 'A', 'S', 'Z', *cnn.LOCAL)
HOLDOUT = 20


def fit_heads(games):
    """Equal weight per match. Missing labels are masked independently per task."""
    heads = {}
    for name in cnn.LOCAL:
        xx = np.zeros((cnn.N_FEATURES, cnn.N_FEATURES))
        xy = np.zeros(cnn.N_FEATURES)
        support = samples = 0
        for g in games:
            points, targets = [], []
            for r in g['rows']:
                if r['warn'] or r['spatial'] is None or name not in r['truth']:
                    continue
                if name == 'value':
                    if 'hidden_value' not in r['labels']:
                        continue
                    y = np.clip((r['truth'][name]-r['base']['hidden_value'])/1e6, -2, 2)
                else:
                    y = r['truth'][name] - r['post'][name]
                points.append(cnn.factors(r['x'], r['post'], r['spatial']))
                targets.append(y)
            if points:
                x = np.array(points)
                xx += x.T @ x / len(x)
                xy += x.T @ targets / len(x)
                support += 1
                samples += len(x)
        if support >= cnn.MIN_LOCAL:
            # Ridge towards zero residual, most strongly for sparse features.
            coef = np.linalg.solve(xx + 20*np.eye(len(xy)), xy)
            heads[name] = dict(support=support, samples=samples, coef=coef.tolist())
    return heads


def local_models(games):
    history = [beta_train.Game(g['start'], g['end'],
                               [((r['x'], r['base'], r['labels']), r['heads']) for r in g['rows']])
               for g in games]
    return beta_train.train(history), fit_heads(games)


def baseline(row, models):
    """Reproduce the previous Beta under exactly the same chronological cutoff."""
    heads = dict(row['heads'])
    for key in hidden_beta.FIELDS:
        h = heads[key]
        if h['status'] == 'exact':
            continue
        if key == 'hidden_count':
            options = np.array(h['options']) if 'options' in h else np.arange(h['low'], h['high']+1)
        else:
            options = None
        model = {} if h.get('math_warning') else models.get(key, {})
        updated = hidden_beta._head(row['x'], model, h['base'], h['low'], h['high'], options)
        if key == 'hidden_value':
            updated['estimate'] = min(h['cap'], updated['estimate']) if heads['hidden_count']['estimate'] else 0
        heads[key] = dict(h, **updated)
    return heads


def compare(game, models, heads, enabled, *, single=False):
    errors = {k: [] for k in OUTPUTS}
    for r in game['rows']:
        base = baseline(r, models)
        out = cnn.adjust(r['x'], base, r['post'], r['spatial'], dict(heads=heads, enabled=enabled),
                         models.get('hidden_count', {}), r['warn'],
                         count_prior=r['solo'] if single else None)
        joint = out.get('board_cnn')
        if joint:
            previous = cnn.project(r['post'], base['hidden_count']['estimate'], r['spatial'], ())
            if previous is None:
                previous = dict(zip(('cells', 'A', 'S', 'Z'), r['post']['median'][1:]))
        for name, actual in r['truth'].items():
            if name in ('count', 'value'):
                key = 'hidden_' + name
                if key not in r['labels'] or key not in models:
                    continue
                ref, new = base[key]['estimate'], out[key]['estimate']
            elif not joint:
                continue
            elif name.startswith('p_'):
                ref, new = r['post'][name], joint[name]
            else:
                ref, new = previous[name], joint[name]
            power = 2 if name.startswith('p_') else 1
            errors[name].append([abs(v-actual)**power for v in (ref, new)])
    return {k: np.mean(v, axis=0) for k,v in errors.items() if v}


def summary(errors):
    result = {}
    for key in OUTPUTS:
        pairs = np.array([row[key] for row in errors if key in row])
        if len(pairs):
            a, b = pairs.mean(0)
            result[key] = dict(games=len(pairs), before=float(a), after=float(b))
    return result


def evaluate(games):
    """Freeze the selection before the last 20 boards. No rounds cross the split."""
    if len(games) < HOLDOUT + cnn.MIN_LOCAL + 10:
        raise ValueError('至少需要 50 局可复算棋盘，未覆盖旧模型')
    earlier, test = games[:-HOLDOUT], games[-HOLDOUT:]
    earlier = [g for g in earlier if g['end'] < test[0]['start']]
    if len(earlier) < cnn.MIN_LOCAL + 10:
        raise ValueError('测试前已结算的棋盘不足')
    rows = []
    for i, g in enumerate(earlier):
        prev = [p for p in earlier[:i] if p['end'] < g['start']]
        if len(prev) >= hidden_beta.MIN_MATCHES:
            models, heads = local_models(prev)
            rows.append((g, models, heads))
    joint = summary([compare(g, m, h, OUTPUTS) for g,m,h in rows])
    solo = summary([compare(g, m, h, OUTPUTS, single=True) for g,m,h in rows])
    single = ('count' in solo and solo['count']['after'] < joint['count']['after'])
    validation = solo if single else joint
    enabled = [k for k,v in validation.items() if v['games'] >= 12 and v['after'] < v['before']]
    models, heads = local_models(earlier)
    holdout = summary([compare(g, models, heads, enabled, single=single) for g in test])
    return dict(validation=validation, holdout=holdout, enabled=enabled,
                specialist=single and 'count' in enabled,
                count_validation=dict(joint=joint.get('count'), specialist=solo.get('count')),
                train_games=len(earlier), test_games=len(test))


def build_model(games, count, nets, solo):
    result = evaluate(games)
    heads = fit_heads(games)
    report = dict(result, public_games=count, masks=count*5, local_games=len(games),
                  rounds=sum(len(g['rows']) for g in games),
                  local_heads={k: dict(support=v['support'], samples=v['samples']) for k,v in heads.items()})
    data = dict(version=cnn.VERSION, profile=list(cnn.PROFILE), threshold=cnn.THRESHOLD,
                catalog=cnn.DATA['version'], enabled=result['enabled'], heads=heads,
                nets=[[p.tolist() for p in net] for net in nets], report=report)
    if result['specialist']:
        data['specialist'] = [[p.tolist() for p in net] for net in solo]
    return data


def save_model(path, data):
    """Validate the round trip before replacing a working file."""
    raw = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(',', ':')).encode('utf8')
    if len(raw) > 512_000:
        raise ValueError('棋盘 CNN 超出加载上限')
    cnn.validate(json.loads(raw))
    if not data['enabled']:
        raise ValueError('没有通过验证的输出，保留旧模型')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    name = Path(tmp.name)
    try:
        with tmp:
            tmp.write(raw)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='仅验证，不写入本机模型')
    args = parser.parse_args()
    count, nets, solo = shared()
    games = replay(LOG, nets, solo)
    data = build_model(games, count, nets, solo)
    print(json.dumps(data['report'], indent=2, ensure_ascii=False))
    if not args.check_only:
        save_model(cnn.MODEL, data)
        print('已保存本机棋盘 CNN', cnn.MODEL)


if __name__ == '__main__':
    main()
