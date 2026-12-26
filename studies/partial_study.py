"""Offline, non-deploying comparison on verified new-rich room matches.

Run with python -X utf8 -m studies.partial_study. Predictions use the first final
auction snapshot. No game input, live model files or dataset rebuilds.
"""
from pathlib import Path
import json

import numpy as np

from auction import collection, neural
from auction.catalog import A, GRADES, LOG, Q, REF, ROOT, V
from auction.evidence import Evidence
from auction.packing import prepare
from auction.partial_labels import hidden_bounds
from auction.sampling import sample


def reference():
    """Model P(last round | candidate board), never price given a settlement.

    Historical prices are covariates of *reference* boards only. At inference
    each candidate comes from the sampler, without any actual prices or bids.
    """
    raw = json.loads((REF / "auction-tycoon-mumu/data/elite.json").read_bytes())
    data = []
    for game in raw["matches"]:
        slots, info = game["slots"], game["sample"]
        grades = [s["rarity"] for s in slots]
        if (None in grades or info["value"] <= 0 or info["rounds"] not in (2, 3, 4)
                or info.get("recorded_entry_fee", 50000) != 50000):
            continue
        cells = sum(s["width"] * s["height"] for s in slots)
        data.append((info["rounds"], info["value"], grades.count("S"), grades.count("Z"),
                     len(slots), cells))
    data = np.asarray(data, dtype=float)
    rounds, prices = data[:, 0], data[:, 1]
    ratios = {k: float(prices[rounds == k].mean()/prices.mean()) for k in (2, 3, 4)}
    x = data[:, 1:].copy()
    x[:, 0] = np.log(prices)
    center, scale = x.mean(0), x.std(0).clip(min=1e-6)
    x = (x - center) / scale
    labels = np.eye(3)[rounds.astype(int) - 2]
    # Five inputs, six hidden units, three ending rounds. Learn once from
    # reference data only; do not fit on the local outcomes.
    rng = np.random.default_rng(341)
    w, v = rng.normal(0, .25, (5, 6)), rng.normal(0, .25, (6, 3))
    b, c = np.zeros(6), np.zeros(3)

    def forward(z):
        h = np.tanh(z @ w + b)
        logits = h @ v + c
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        return h, probs / probs.sum(1, keepdims=True)

    for _ in range(350):
        hidden, prob = forward(x)
        diff = (prob - labels) / len(x)
        dh = (diff @ v.T) * (1 - hidden ** 2)
        w -= .15 * (x.T @ dh + .01*w)
        b -= .15 * dh.sum(0)
        v -= .15 * (hidden.T @ diff + .01*v)
        c -= .15 * diff.sum(0)

    def weights(board, y, turn):
        grades = Q[board]
        feats = np.column_stack((np.log(np.maximum(1, y)),
                                 (grades == GRADES.index("S")).sum(1),
                                 (grades == GRADES.index("Z")).sum(1),
                                 (grades >= 0).sum(1), A[board].sum(1)))
        return forward(np.clip((feats-center)/scale, -4, 4))[1][:, turn-2]

    return len(x), ratios, weights


def observed_round(samples):
    prior = [s["round"] for s in samples if 1 <= s["round"] <= 4]
    # A gap in the capture is not proof that someone rushed the auction.
    if not prior or prior[-1] < 2 or prior != list(range(prior[0], prior[-1]+1)):
        return None
    return prior[-1]


def weighted_median(y, weights):
    order = np.argsort(y)
    cdf = weights[order].cumsum()
    return round(float(y[order[np.searchsorted(cdf, .5*cdf[-1])]]))


def forecast(state, turn, ratios, weight_fn):
    """Re-run the current mathematical sampler from pre-auction state only."""
    e = Evidence(state)
    prepare(e)
    room = state["room"]
    items = state.get("items", [])
    cells = sum(i["w"]*i["h"] for i in items)
    exact = e.floor == e.ceiling or len(e.targets) == 1
    if exact:
        price = next(iter(e.targets.values()), e.floor)
        return dict(math=price, low=price, high=price, ess=None, cells=cells,
                    weighted=price, scaled=price, scaled_part=price), None
    board, y, eff = sample(e, room, np.random.default_rng(341), 4096)
    if eff < 40:
        board, y, eff = sample(e, room, np.random.default_rng(342), 12288, guide=True)
    low, median, high = map(round, np.quantile(y, [.10, .50, .90]))
    weighted = scaled = median
    if turn in ratios:
        weighted = weighted_median(y, weight_fn(board, y, turn))
        # Deliberately naive, unconstrained comparison only. A global multiplier
        # can double count clues or contradict known totals.
        scaled = round(median * ratios[turn])
    out = dict(math=median, low=low, high=high, ess=round(eff), cells=cells,
               weighted=weighted, scaled=scaled)
    # The sampler places observed slots first. Its prices can subsequently be
    # fitted to group totals, so use the catalogue share only as a *proxy*
    # for the unlocated component. It is not a known sum at inference time.
    raw = V[board]
    share = raw[:, len(items):].sum(1) / np.maximum(1, raw.sum(1))
    hidden = min(median, float(np.median(y * share)))
    # Compare the same stage signal applied only to the inferred missing share.
    # The unconstrained whole-box multiplier above is a diagnostic, not a bid.
    out["scaled_part"] = round(median + hidden * (ratios.get(turn, 1.) - 1))
    out["math_hidden_proxy"] = round(hidden)
    x = np.array([np.log1p(median), (high-low)/max(1, median), state["round"], cells,
                  hidden/max(1, median), sum(i.get("q") == "S" for i in items),
                  sum(i.get("q") == "Z" for i in items), np.log1p(eff)])
    return out, (x, hidden)


def correction(history, out, features, partial):
    """Same dates, inputs, model, blend and bounds; only the training target varies."""
    if features is None or len(history) < 5:
        return None
    samples = []
    for game in history:
        rows = []
        for x, price, hidden, actual, bounds in game:
            base, label = (hidden, sum(bounds)/2) if partial else (price, actual)
            rows.append((x, base, 0, 0, label))
        samples.append(rows)
    net = neural._fit(neural._batch(samples))
    x, hidden = features
    delta = .25 * float(neural._residual(net, x[None])[0])
    if partial:
        delta = max(-hidden, delta)
    return int(np.clip(round(out["math"] + delta), out["low"], out["high"]))


def games(path):
    damaged = []
    groups = []
    for mid, rows in collection._matches(path, damaged):
        report, samples, _ = collection.classify(mid, rows)
        if not samples or (report["room"], report["agent"]) != (50000, "叶瞬光"):
            continue
        first = next((r for r in rows if r.get("event") == "snapshot"
                      and r.get("stage") == "最终拍卖" and r["state"]["round"] == 5), None)
        if first is None:
            continue
        label = collection._board_label(rows, samples, report)
        groups.append((report["settled_at"], samples, first, label))
    if damaged:
        raise ValueError(f"记录含 {len(damaged)} 条损坏行，待写入完成后重试")
    return sorted(groups, key=lambda g: neural._timestamp(g[0]))


def study(path=LOG):
    n, ratios, weight_fn = reference()
    report = dict(reference_n=n, ratios=ratios, rows=[], label_count=0, unique_labels=0)
    history = []
    for stamp, samples, first, label in games(path):
        turn = observed_round(samples)
        out, features = forecast(first["state"], turn, ratios, weight_fn)
        moment = neural._timestamp(first["ts"])
        # No other snapshot of the tested game can ever enter its own fit.
        past = [rows for t, rows in history if t < moment]
        out["residual"] = correction(past, out, features, partial=False)
        out["partial"] = correction(past, out, features, partial=True)
        out.update(time=stamp[:19].replace("T", " "), round=turn, hidden=None,
                   recorded=first["result"]["median"], actual=samples[-1]["label"]["box_value"],
                   train_games=len(past))
        report["rows"].append(out)
        if not label:
            continue
        # Only after predictions are frozen do we access the receipt. Prior
        # rounds supply extra masks, each whole game keeps weight one.
        game = []
        for sample_row in samples:
            terminal = sample_row["round"] == 5
            state = first["state"] if terminal else sample_row["observation"]["state"]
            bounds = hidden_bounds(state, label["settlement_board"], out["actual"])
            if bounds is None:
                continue
            if terminal:
                out["hidden"] = bounds
            report["label_count"] += 1
            report["unique_labels"] += int(bounds[0] == bounds[1])
            if bounds[1] - bounds[0] > .02*out["actual"]:
                continue
            result, f = (out, features) if terminal else forecast(state, None, ratios, weight_fn)
            if f is not None:
                game.append((f[0], result["math"], f[1], out["actual"], bounds))
        if game:
            history.append((neural._timestamp(stamp), game))
    return report


def write_report(report, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (folder/"partial_study.json").write_text(data, encoding="utf8")
    template = Path(__file__).with_name("partial_study.html").read_text(encoding="utf8")
    (folder/"partial_study.html").write_text(template.replace("__STUDY_DATA__", data.replace("<", "\\u003c")),
                                             encoding="utf8")


if __name__ == "__main__":
    results = study()
    write_report(results, ROOT/"local")
    print(f"离线对照完成，共 {len(results['rows'])} 局。详见 local/partial_study.html")
