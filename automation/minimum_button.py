"""Recognize the final auction's immediate-submit control on a normalized frame."""


def minimum_available(im, reader):
    """Require a lit label and exact OCR. The price must be checked separately."""
    import numpy as np

    if not isinstance(im, np.ndarray) or im.shape != (800, 1280, 3) or im.dtype != np.uint8:
        return False
    # In the 1280x800 reader the button is centred at (880, 706). Check
    # both halves of the white lettering on a dark face, so a nearby bright
    # icon, an obscuring dialog or a dimmed button cannot authorize a bid.
    for patch in (im[694:718, 838:880], im[694:718, 880:922]):
        if (np.count_nonzero(patch.min(axis=2) > 180) < 100
                or np.count_nonzero(patch.max(axis=2) < 90) < 100):
            return False
    # This same position is "已有线索" in earlier phases.
    label, confidence = reader.read(im[688:722, 821:937])
    return label == "最低出价" and confidence >= .90
