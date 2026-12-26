"""Reproduce the hidden-count geometry coefficients without any private games."""
import json

import numpy as np

from auction.catalog import GRADES, REF
from auction.count_prior import COEFFICIENTS, geometry


def fit():
    games = json.loads((REF / "auction-tycoon-mumu/data/elite.json").read_bytes())["matches"]
    rng = np.random.default_rng(341)
    design, labels = [], []
    for game in games:
        slots = game["slots"]
        if game["sample"]["value"] <= 0 or any(i["rarity"] not in tuple(GRADES) for i in slots):
            continue
        items = [dict(x=i["left"], y=i["top"], w=i["width"], h=i["height"]) for i in slots]
        if geometry(items) is None:
            continue
        for chance in (.1, .25, .45, .65, .8):
            seen = [item for item in items if rng.random() < chance]
            design.append(geometry(seen))
            labels.append(len(items) - len(seen))
    return len(labels)//5, np.linalg.lstsq(design, labels, rcond=None)[0]


if __name__ == "__main__":
    count, coefficients = fit()
    print(f"{count} 局，每局五次遮挡")
    print(coefficients.round(8))
    np.testing.assert_allclose(coefficients, COEFFICIENTS, atol=1e-8, rtol=0)
