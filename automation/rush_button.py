"""Read only the visible state of the 提前竞拍 label on a normalized game frame."""


def rush_available(im, reader):
    """True for lit text, False for grey text, None for an unverified button.

    The caller must separately check the phase, round and fee. The fee can
    appear before the button is enabled, even in the second round.
    """
    import cv2
    import numpy as np

    if getattr(im, "shape", None) != (800, 1280, 3) or im.dtype != np.uint8:
        return None
    label = im[699:732, 598:706]
    dark, light = label.min(axis=2), label.max(axis=2)
    # Both label styles use neutral lettering on a nearly black background.
    if (light < 50).sum() < 1500 or (light - dark > 40).sum() > 50:
        return None
    # In the reference captures white strokes peak at 255, grey ones at 102.
    # Leave fades and partial highlights undecided. Check all four characters.
    enabled = dark.max() >= 225
    if not enabled and dark.max() > 135:
        return None
    strokes = dark > (190 if enabled else 75)
    if not 800 <= strokes.sum() <= 1400 or any(part.sum() < 110 for part in np.hsplit(strokes, 4)):
        return None
    # The existing OCR reader ignores dim strokes. Brighten only for OCR,
    # never when testing whether this frame shows the enabled style.
    text, confidence = reader.read(label if enabled else cv2.convertScaleAbs(label, alpha=2.5))
    if text == "提前竞拍" and confidence >= .90:
        return bool(enabled)
    return None
