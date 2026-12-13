"""Per-match accounting for personal purchases and public auction receipts."""
from dataclasses import dataclass, field
from time import monotonic

from auction.metadata import CLUES


@dataclass(frozen=True)
class _Shop:
    turn: int
    cards: tuple
    spent: int
    wallet: int = field(repr=False)


@dataclass
class _Pending:
    before: _Shop
    target: tuple
    clicked: float
    seconds: int = None


class ClueCosts:
    def __init__(self, room, price):
        self.room_index = {50000: 1, 100000: 2}[room]
        self.price = price
        self.screen_total = None
        self.attempted = set()
        self.purchased = set()
        self.public = {}
        self.single_limit = set()
        self._shop = self._pending = self._waiting = None

    def _read_shop(self, frame, turn):
        """Only a complete, unused one-card shop can support a second attempt."""
        cards = frame.get("offers", [])
        spent, wallet = frame.get("spent"), frame.get("wallet")
        if (len(cards) != 3 or {o.get("slot") for o in cards} != {1,2,3}
                or type(wallet) is not int or wallet < self.price
                or type(spent) is not int or spent < self.receipts
                or any(o.get("id") not in CLUES or o.get("cost") != self.price
                       or o.get("purchase_limit") != 1 or o.get("remaining_purchases") != 1
                       or o.get("obtained") or o.get("locked") or o.get("closing") or o.get("won")
                       for o in cards)):
            return None
        return _Shop(turn, tuple(sorted((o["slot"], o["id"]) for o in cards)), spent, wallet)

    def acknowledge_purchase(self, turn, slot, clue):
        # Reserve once per turn. A retry consumes the only pending attempt.
        self._pending = None
        if (turn not in self.attempted and self._shop and self._shop.turn == turn
                and (slot, clue) in self._shop.cards):
            self._pending = _Pending(self._shop, (slot, clue), monotonic())
        self.attempted.add(turn)

    def retry_target(self, seconds):
        pending = self._pending
        if not pending or self._shop != pending.before or type(seconds) is not int:
            return None
        # Don't retry on a frozen frame or a delayed server receipt. Require
        # a fresh countdown tick after seeing an unchanged post-click shop.
        if pending.seconds is None or seconds > pending.seconds:
            pending.seconds = seconds
        if seconds < pending.seconds and monotonic() - pending.clicked >= 2:
            return pending.target
        return None

    def alternative_ready(self, target, seconds):
        """Allow a briefly obscured first choice time to reappear."""
        if not self._shop or type(seconds) is not int:
            return False
        key = self._shop, target
        if not self._waiting or self._waiting[0] != key or seconds > self._waiting[1]:
            self._waiting = key, seconds
        return self._waiting[1] - seconds >= 2 or seconds <= 5

    def observe(self, frame, turn):
        """Called only on stable frames. A leading bid is not a payment."""
        total = frame.get("spent")
        if type(total) is int and total >= 0:
            self.screen_total = total
        offers = frame.get("offers", [])
        self._shop = None
        if self._pending:
            before = self._pending.before
            # Missing readouts just delay verification. Any positive evidence of
            # payment, a new phase, or an exhausted quota permanently disarms it.
            if (turn != before.turn or frame["stage"] != "线索购买"
                    or total not in (None, before.spent)
                    or frame.get("wallet") not in (None, before.wallet)
                    or any(o.get("obtained") or o.get("remaining_purchases") == 0
                           or o.get("purchase_limit") not in (None, 1) for o in offers)):
                self._pending = None
        if frame["stage"] == "线索购买":
            self._shop = self._read_shop(frame, turn)
            if self._pending and self._shop and self._shop != self._pending.before:
                self._pending = None
            if (len(offers) == 3 and all(o.get("purchase_limit") == 1 for o in offers)
                    and {o.get("remaining_purchases") for o in offers} in ({0}, {1})):
                self.single_limit.add(turn)
            elif any(o.get("purchase_limit") not in (None, 1) for o in offers):
                self.single_limit.discard(turn)
            if any(o.get("obtained") and not o.get("buy_enabled") and
                   o.get("remaining_purchases") == 0 for o in offers):
                self.purchased.add(turn)
            return
        if frame["stage"] != "线索拍卖":
            return
        for offer in offers:
            clue, bid = offer.get("id"), offer.get("bid")
            if (offer.get("who") != 1 or not offer.get("won") or clue not in CLUES
                    or type(bid) is not int or bid <= 0):
                continue
            step = CLUES[clue]["roomPrices"][self.room_index]
            if step and bid % step == 0 and offer.get("cost") == bid + step:
                # A won card may move to the first slot. Count it only once.
                self.public.setdefault(turn, bid)

    @property
    def receipts(self):
        return len(self.purchased)*self.price + sum(self.public.values())

    @property
    def total(self):
        # The counter sometimes lags a verified receipt. Never add the
        # receipt to the counter: it may already include that purchase.
        return max(self.screen_total or 0, self.receipts)

    def personal_used(self, turn, total, *, retry=False):
        """Conservative personal commitment, or None if it cannot be bounded."""
        turns = self.attempted | self.purchased
        if retry and turn not in self.purchased:
            turns.discard(turn)  # Re-use the existing reservation for the same card.
        reserved = len(turns)*self.price
        bounded = all(t in self.single_limit for t in range(1, turn+1))
        prior_limit = (turn-1)*self.price
        if total is None:
            if self.screen_total is None or turn < 2 or not bounded:
                return None
            # Reserve even a potentially missed manual purchase at full price.
            return max(reserved, prior_limit)
        # A missing public receipt must not consume more than a whole round's
        # personal allowance. Without the counters, be conservative on late entry.
        unattributed = total - sum(self.public.values())
        if bounded:
            unattributed = min(unattributed, prior_limit)
        return max(reserved, unattributed)
