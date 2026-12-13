"""Offline labels for the value outside the pre-auction solid outlines.

These bounds use the *settled* total and must never be features or live bids.
"""
from math import gcd

from .boards import CATALOG, geometry, training_board


_UNIT = gcd(*(item["price"] for item in CATALOG.values()))
_FIELDS = ("w", "h", "q", "id", "cat", "price")


def _prices(item, seen):
    """Intersect the two readings without assuming that either names the item."""
    if "price" in item:  # identity and pre-auction attributes checked by training_board
        return {item["price"]}
    return {ref["price"] for ref in CATALOG.values()
            if all(row.get(k, ref[k]) == ref[k] for row in (item, seen) for k in _FIELDS)}


def hidden_bounds(state, board, actual):
    """Return inclusive (min, max) coin labels or None for unsupported evidence.

    A settled item is located only if the entire rectangle was already known.
    Dashed marks are not extra items; they and any hypothetical solver layout
    do not determine the split. Use only a verified two-frame receipt. The
    bounds are conditional on the observed attributes and catalogue, without
    attempting to resolve missing identities from other aggregate clues.
    """
    if type(actual) is not int or not 0 < actual < 100_000_000 or actual % _UNIT:
        return None
    if not isinstance(state, dict) or not isinstance(board, dict) or board.get("identity_issue"):
        return None
    outlines = state.get("items", [])
    if not isinstance(outlines, list) or len(outlines) > 120:
        return None
    clean = training_board(board, state, actual)
    if not clean:
        return None
    located = {}
    for item in outlines:
        key = geometry(item)  # verified against the receipt above
        if key in located or any(type(v) is not int for v in key):
            return None
        located[key] = item
    # Reconstruction can mask inconsistent identity fields. Do not train on
    # a damaged row as if those attributes had merely been unobserved.
    raw = {geometry(item): item for item in board["items"]}
    minimum = hidden_min = 0
    choices = []
    for item in clean["items"]:
        key = geometry(item)
        if any(item.get(k) != raw[key].get(k) for k in _FIELDS):
            return None
        prices = _prices(item, located.get(key, {}))
        if not prices:
            return None
        base = min(prices)
        minimum += base
        if key not in located:
            hidden_min += base
        if len(prices) > 1:
            choices.append((key in located, [(p - base) // _UNIT for p in prices]))
    if minimum > actual:
        return None

    # Bit i represents i price units above the minimum hidden subtotal. Grow
    # hidden sums upwards and subtract visible costs from the available total.
    # At 50 coins per unit each bitset stays below 2 million bits, even if a
    # board has many anonymous items and exponentially many assignments.
    remaining = (actual - minimum) // _UNIT
    hidden, visible = 1, 1 << remaining
    mask = (visible << 1) - 1
    for seen, deltas in choices:
        reachable = 0
        for delta in deltas:
            if delta <= remaining:
                reachable |= visible >> delta if seen else hidden << delta
        if seen:
            visible = reachable
        else:
            hidden = reachable & mask
    possible = hidden & visible
    if not possible:
        return None
    low = (possible & -possible).bit_length() - 1
    high = possible.bit_length() - 1
    return hidden_min + low * _UNIT, hidden_min + high * _UNIT
