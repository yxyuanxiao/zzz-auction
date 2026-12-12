"""Per-match accounting for personal purchases and public auction receipts."""
from auction.metadata import CLUES


class ClueCosts:
    def __init__(self, room, price):
        self.room_index = {50000: 1, 100000: 2}[room]
        self.price = price
        self.screen_total = None
        self.attempted = set()
        self.purchased = set()
        self.public = {}
        self.single_limit = set()

    def observe(self, frame, turn):
        """Called only on stable frames. A leading bid is not a payment."""
        total = frame.get("spent")
        if type(total) is int and total >= 0:
            self.screen_total = total
        offers = frame.get("offers", [])
        if frame["stage"] == "线索购买":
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

    def personal_used(self, turn, total):
        """Conservative personal commitment, or None if it cannot be bounded."""
        reserved = len(self.attempted | self.purchased)*self.price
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
