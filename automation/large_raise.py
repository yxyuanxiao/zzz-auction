"""Recognize the large preview adjustment in a normalized final auction."""

LARGE_RAISE_POINT = (1129, 564)
_LABELS = {250_000: "+1,000,000", 500_000: "+2,000,000"}


def large_raise_enabled(im, reader, step):
    """Check the active button and exact room-specific amount before a jump."""
    import numpy as np

    if (type(step) is not int or step not in _LABELS or not isinstance(im, np.ndarray)
            or im.shape != (800, 1280, 3) or im.dtype != np.uint8):
        return False
    # The game dims the large increment independently of the small one,
    # e.g. when the balance no longer covers a large raise. Check the sign
    # and first digit as well as the trailing zeros on the dark button.
    for x in (1070, 1110, 1150):
        part = im[551:578, x:x+40]
        if (np.count_nonzero(part.min(axis=2) > 180) < 100
                or np.count_nonzero(part.max(axis=2) < 90) < 100):
            return False
    label, confidence = reader.read(im[546:589, 1071:1188])
    return label == _LABELS[step] and confidence >= .90
