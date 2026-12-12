"""Validate Z-specific shop previews before the OCR text is discarded."""
from auction.metadata import CLUES


def _normalize(text):
    return ''.join(text.split()).replace('？', '?').rstrip('。.')


_TITLES = {k: _normalize(CLUES[k]['preview']) for k in (3005, 8105, 8206, 8305, 8504)}


def mark_z_preview(offer):
    """A fuzzy ID alone is insufficient. Require the reader's independent
    grade/confidence flag and the literal preview, including any question mark.
    """
    offer.pop('z_preview', None)
    key, text = offer.get('id'), offer.get('text')
    if (offer.get('red_clue_visible') is True and isinstance(text, str)
            and type(key) is int and _TITLES.get(key) == _normalize(text)):
        offer['z_preview'] = True


def z_preview(frame):
    """Called only after Match.observe verifies the same frame twice."""
    stage = frame.get('stage')
    if stage not in ('线索购买', '线索拍卖'):
        return False
    for o in frame.get('offers', ()):
        if (o.get('z_preview') is not True or o.get('id') not in _TITLES
                or o.get('slot') not in (1, 2, 3) or o.get('who') == 1
                or any(o.get(k) for k in ('obtained', 'won', 'closing'))):
            continue
        if stage == '线索拍卖':
            if o.get('bid_enabled') is True and not o.get('locked'):
                return True
        elif o.get('buy_enabled') is True and not o.get('locked'):
            return True
        # Unselected cards remain visible when the purchase quota runs out.
        # Only an unresolved question mark distinguishes them from receipts.
        elif (o['id'] != 3005 and o.get('remaining_purchases') == 0
              and o.get('locked') is True and o.get('cost') in (3000, 6000)):
            return True
    return False
