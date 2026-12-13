"""Recognize only the final auction's stale-price dialog on a 1280×800 frame."""
import re


ACK_POINT = (640, 458)


def rejection_state(im, reader):
    """True for a verified dismissal, False for a blocked one, None otherwise.

    The room-error dialog has the same strip, green checkmark and 确定
    button. Only the full price rejection message authorizes dismissal.
    """
    import numpy as np

    if getattr(im, "shape", None) != (800, 1280, 3) or im.dtype != np.uint8:
        return None
    # Most ordinary auction frames fail this cheap dark-banner check.
    if any(np.count_nonzero(strip > 75) > 45 for strip in
           (im[350:367:4, 340:940:4], im[415:433:4, 340:940:4])):
        return None
    body = im[371:410, 455:825]
    # A long, centered line of white characters. Do not OCR blank transitions.
    if any(np.count_nonzero(part[::2, ::2].min(axis=2) > 165) < 100
           for part in np.hsplit(body, 2)):
        return None
    text, score = reader.read(body)
    text = "".join(text.split())
    if "出价过低" not in text and "按最新价格重新出价" not in text:
        return None
    if not (score >= .85 and re.fullmatch(r"出价过低[，,]?请按最新价格重新出价[。.]?", text)):
        return False

    # Require a lit green check and two bright characters on the single
    # centered button, not just OCR of a disabled or off-center control.
    b, g, r = im[442:475, 550:587].transpose(2, 0, 1)
    green = (g > 145) & (r < 80) & (b < 80)
    if not 110 <= green.sum() <= 450:
        return False
    button = im[442:475, 617:690]
    ink = button.min(axis=2) > 190
    if (not 160 <= ink.sum() <= 580 or ink[:, :36].sum() < 70
            or ink[:, 36:].sum() < 70 or ink[[0, -1]].any() or ink[:, [0, -1]].any()):
        return False
    label, score = reader.read(button)
    return bool(label == "确定" and score >= .90)
