"""A count reference learned by hiding rectangles on public elite boards."""
from .geometry import tile
from .packing import CODES, FOOTPRINT, origins, pop


# JD-SkQ/auction-tycoon-mumu, data/elite.json, CC BY-NC 4.0. Reproduce
# with python -m tools.fit_count_prior. These are not personal residuals.
COEFFICIENTS = (
    -37.26319806, -.13551566, -.32720849, .67690463,
    .15928064, .02842370, -1.36654091, .55833136, -.30217145,
    .61948538, .30312259, -.53840875, .23077146, -.05022817,
)


def _space(free):
    """Count valid origins, not hypothetical items or a particular packing."""
    _, _, nine, wide, tall, square, vertical, horizontal, _ = origins(free)
    adjacent = vertical | (vertical << 12) | horizontal | (horizontal << 1)
    return (pop(free & ~adjacent), pop(vertical) + pop(horizontal), pop(square),
            pop(wide) + pop(tall), pop(nine))


def geometry(items, partial=()):
    used = 0
    for item in items:
        if not all(k in item for k in ("x", "y", "w", "h")):
            return None
        w, h = item["w"], item["h"]
        code = 10*w + h
        if code not in CODES or divmod(code, 10) != (w, h):
            return None
        tile(item["x"] + w - 1, item["y"] + h - 1)
        mask = FOOTPRINT[CODES.index(code)] << tile(item["x"], item["y"])
        if used & mask:
            return None
        used |= mask
    # A dashed cell only indicates how far the board may extend. Neither
    # multiple marks nor the same mark repeated are counted as rectangles.
    end = max(90, used.bit_length())
    for hint in partial:
        if isinstance(hint, dict) and hint.get("confirmed_dashed", True):
            try:
                end = max(end, tile(hint.get("x"), hint.get("y")) + 1)
            except ValueError:
                continue
    return (1, len(items), pop(used), end,
            *_space(((1 << end) - 1) & ~used), *_space(((1 << 120) - 1) & ~used))


def estimate(state):
    """Use only positioned, pre-auction outlines in the validated profile."""
    if state.get("room") != 50000 or state.get("agent") != "叶瞬光" or not state.get("items"):
        return -1.
    features = geometry(state["items"], state.get("partial", ()))
    if features is None:
        return -1.
    return max(0., sum(c*v for c, v in zip(COEFFICIENTS, features)))
