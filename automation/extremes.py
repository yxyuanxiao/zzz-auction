"""Locate a delivered maximum card from two stable, unoccluded boards.

Match.observe filters to repeated frames. This module never reads settlement
data and never infers a receipt from a click, leading bid or fuzzy card ID.
"""
from auction.boards import geometry
from auction.metadata import CLUES


# Only cards that reveal the outline (including full information). A dashed
# quality/category marker cannot identify the rectangle of a maximum.
AREA = (15001, 15003, 15004, 15006, 15007)
PRICE = (16001, 16002, 16004, 16006, 16007)


def _normalize(text):
    return ''.join(text.split()).rstrip('。.') if isinstance(text, str) else ''


_TITLES = {_normalize(CLUES[k]['text']): k for k in AREA + PRICE}


def extreme_receipt(frame):
    """Require the high-confidence reader line and the exact awarded card."""
    lines = frame.get('confirmed_text') or ()
    if len(lines) != 1:
        return None
    title = _normalize(lines[0])
    clue = _TITLES.get(title)
    stage = frame.get('stage')
    if not clue or stage not in ('线索购买', '线索拍卖', '公共线索'):
        return None
    if stage == '公共线索':
        return clue
    offers = frame.get('offers', ())
    if stage == '线索购买':
        receipts = [o for o in offers if o.get('obtained')]
    else:
        receipts = [o for o in offers if o.get('won') and o.get('who') == 1]
    if len(receipts) != 1:
        return None
    card = receipts[0]
    if (card.get('id') == clue and _normalize(card.get('text')) == title
            and not card.get('buy_enabled') and not card.get('bid_enabled')
            and not card.get('remaining_purchases')):
        return clue


def _target(clue, old, current):
    before, dashed = old
    after, new_dashed = current
    if not before.keys() <= after.keys():
        return None
    changed = [box for box, item in after.items() if before.get(box) != item]
    if len(changed) != 1:
        return None
    box, = changed
    x, y, w, h = box
    item = after[box]
    if box in before:
        # An existing solid is usable only when an advertised attribute was
        # added, with no correction or loss of information anywhere else.
        previous = before[box]
        if not previous.items() <= item.items():
            return None
        gained = item.keys() - previous.keys()
        if clue in (15001, 16002):
            return None
        if clue in (15004, 16004) and 'q' not in gained:
            return None
        if clue in (15006, 16006) and 'cat' not in gained:
            return None
        if clue in (15007, 16007) and not gained.intersection(('q', 'cat')):
            return None
    outside = []
    for mark in dashed:
        if x <= mark['x'] < x+w and y <= mark['y'] < y+h:
            if any(k in mark and k in item and mark[k] != item[k] for k in ('q', 'cat')):
                return None
        else:
            outside.append(mark)
    if outside == new_dashed:
        return box


class ExtremeEvidence:
    def __init__(self):
        self.before = None
        self.closed = None
        self.used = set()
        self.located = {}
        self.rejected = False

    def observe(self, frame, turn, items, partial, fresh):
        if self.rejected:
            return []
        boxes = {geometry(m): m for m in items}
        stage = frame['stage']
        if (stage in ('线索购买', '线索拍卖', '公共线索') and fresh
                and frame.get('unobscured') and not frame.get('own_category_banner')
                and len(items) + len(partial) == len(frame['marks'])):
            self._transition(frame, (turn, stage), (boxes, partial))
        else:
            self.before = None
            self.closed = None
        return [card.copy() for (_, box), card in self.located.items() if box in boxes]

    def _transition(self, frame, phase, board):
        turn, stage = phase
        clue = frame.get('extreme_card')
        cards = frame.get('offers', ())
        if clue in AREA + PRICE and phase not in self.used and self.before:
            previous, baseline, slots, exhausted = self.before
            if stage == '公共线索':
                eligible = previous == (turn, '线索购买') and exhausted
            elif stage == '线索购买':
                eligible = previous == phase and any(
                    o.get('obtained') and not o.get('buy_enabled') and not o.get('remaining_purchases')
                    and o.get('id') == clue and slots.get(o.get('slot')) == clue
                    for o in cards)
            else:
                # On the award screen the winning card moves to slot 1.
                eligible = (previous == phase and list(slots.values()).count(clue) == 1
                            and any(o.get('won') and o.get('who') == 1 and o.get('id') == clue
                                    for o in cards))
            if eligible and not (frame.get('revealed_ids') or frame.get('category_reveals')
                                 or frame.get('stats')):
                if baseline == board:
                    return  # Wait only within this phase for the reveal animation.
                box = _target(clue, baseline, board)
                if box:
                    x, y, w, h = box
                    kind = 'area' if clue in AREA else 'price'
                    self.located.setdefault((kind, box), dict(kind=kind, clue=clue, x=x, y=y, w=w, h=h))
            self.used.add(phase)

        slots = {}
        if stage == '线索拍卖' or (stage == '线索购买' and
                                  (turn > 3 or 0 < (frame.get('shop_seconds') or 0) <= 24)):
            slots = {o['slot']: o['id'] for o in cards
                     if o.get('slot') in (1, 2, 3) and o.get('id') in AREA + PRICE
                     and not (o.get('won') or o.get('obtained'))
                     and (stage == '线索拍卖' or o.get('remaining_purchases') == 1)}
        # A personal reveal can finish animating on the public screen. Only
        # use a numeric receipt or a completed board stable across clock ticks.
        ready = False
        if (stage == '线索购买' and frame.get('can_continue') and len(cards) == 3
                and all(o.get('remaining_purchases') == 0 and not o.get('buy_enabled') for o in cards)):
            seconds = frame.get('shop_seconds')
            if frame.get('stats'):
                ready = True
            elif type(seconds) is int:
                if not self.closed or self.closed[:2] != (phase, board):
                    self.closed = phase, board, seconds
                ready = self.closed[2] - seconds >= 2
        else:
            self.closed = None
        self.before = (phase, board, slots, ready)
