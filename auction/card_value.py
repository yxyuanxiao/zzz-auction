"""Expected reduction in posterior absolute error for each displayed answer."""
import numpy as np

from .averages import price_step


def projected_total(total, count, scope, mass, domain=None):
    """Use only the displayed two decimals to estimate a plausible subtotal.

    An unobserved count is *not* part of the answer. Two boards returning
    the same displayed mean must produce exactly the same signal. Average
    over feasible denominators using their prior frequencies on this board.
    """
    step = price_step(scope)
    units = np.rint(total / step).astype(np.int64)
    cents = (200 * step * units + count) // (2 * np.maximum(count, 1))
    freq = np.bincount(count, weights=mass)
    sizes = np.flatnonzero(freq)
    sizes = sizes[(sizes > 0) & (sizes <= 120)]
    if domain is not None:
        sizes = sizes[np.isin(sizes, list(domain))]
    if not len(sizes):
        return cents
    displayed, inverse = np.unique(cents, return_inverse=True)
    # Same integer test as averages.rounded_total, including half-cent ties.
    scaled = displayed[:, None] * sizes
    candidate = (scaled + 50 * step) // (100 * step) * step
    delta = 2 * (100 * candidate - scaled)
    possible = (delta >= -sizes) & ((delta < sizes) |
                ((delta == sizes) & (displayed[:, None] % 2 == 0)))
    weights = possible * freq[sizes]
    probability = weights.sum(1)
    guess = displayed * (np.average(sizes, weights=freq[sizes]) / 100.)
    np.divide((weights * candidate).sum(1), probability, out=guess, where=probability > 0)
    return guess[inverse]


class Draws:
    """Collapse resampling copies, retaining their original posterior mass."""
    def __init__(self, y, source=None):
        y = np.asarray(y)
        if source is None:
            indices, mass = np.arange(len(y)), np.ones(len(y))
        else:
            _, indices, mass = np.unique(source, return_index=True, return_counts=True)
        order = np.argsort(y[indices], kind='stable')
        self.indices = indices[order]
        self.y = y[self.indices]
        self.mass = mass[order] / len(y)
        self.error = np.abs(self.y - np.median(y))
        self.decision = None
        self.last_ev = 0

    def gain(self, x, probability=None):
        """Each row is one source board with one or more possible answers.

        Omitted probability (e.g. a reveal with no new fields) earns zero.
        The matrix holds joint mass of a board and an observable answer bin.
        """
        self.last_ev = 0
        if probability is None:
            x = np.asarray(x)[:, None]
            probability = np.ones_like(x, dtype=float)
        rows, cols = np.nonzero(probability)
        answer = x[rows, cols]
        if not len(rows) or np.ptp(answer) == 0:
            return 0
        mass = self.mass[rows] * probability[rows, cols]
        values, bins = np.unique(answer, return_inverse=True)
        if len(values) > 16:
            distribution = np.bincount(bins, mass)
            # Keep each equal answer together even at a quantile boundary.
            groups = ((distribution.cumsum() - .5*distribution) * (16 / mass.sum())).astype(int)
            bins = groups[bins]
        width = int(bins.max()) + 1
        joint = np.bincount(width*rows + bins, mass,
                            minlength=width*len(self.y)).reshape(len(self.y),width)
        if self.decision is not None:
            self.last_ev = self.decision.evaluate(joint)
        return self._reduction(joint)

    def _reduction(self, joint):
        """Compare current P50 with the conditional median of each outcome.

        Use the same posterior throughout, with no train/test split of its
        resampled copies. A board represented 500 times is one source when
        measuring how much support an answer has.
        """
        delta = 0.
        for w in joint.T:
            idx = np.flatnonzero(w)
            if len(idx) < 2:
                continue
            weight = w[idx]
            cdf = weight.cumsum()
            median = self.y[idx[np.searchsorted(cdf, .5*cdf[-1])]]
            support = cdf[-1]**2 / (weight @ weight)
            # No credit for a single source. Retain a 12-draw shrinkage
            # scale for weakly supported outcomes.
            strength = max(0., support - 1) / (support + 12)
            delta += strength * (weight @ (self.error[idx] - np.abs(self.y[idx] - median)))
        return max(0, round(float(delta)))
