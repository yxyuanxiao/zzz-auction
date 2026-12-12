"""Screen-only checks for the three public clue auction buttons."""
import re
from unicodedata import normalize

from auction.metadata import CLUES


def _same_amount(reader, digits, expected):
    """Second OCR pass at another scale. Reject fragments and bad separators."""
    import cv2
    if not digits.size:
        return False
    enlarged = cv2.resize(digits, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    text, confidence = reader.read(enlarged)
    return confidence >= .85 and normalize("NFKC", text) in (str(expected), f"{expected:,}")


def _check_price(image, reader, top, price):
    """Find the currency glyph and read just the next-price digits."""
    import numpy as np
    area = image[top+102:top+136, 929:1052]
    b, g, r = area.astype(np.int16).transpose(2, 0, 1)
    coin = np.flatnonzero(((b>138) & (g>72) & (b-r>35)).sum(axis=0) >= 2)
    return bool(len(coin) and _same_amount(reader, area[:, coin[-1]+1:], price))


def _text(value):
    return re.sub(r"\s+", "", normalize("NFKC", value)).rstrip("。.")


def verify_quotes(im, reader, offers):
    """Enrich the own-only result with public prices, never player identities.

    The original decoder uses only red badges in own-only mode, so its empty
    'who' cannot distinguish an unbid card from a rival's bid. Re-read the
    public badge to establish that distinction and the current high price.
    """
    import cv2
    for offer in offers:
        offer["quote_verified"] = False
    if len(offers) != 3:
        return
    market = reader.evidence.offers(im, "线索拍卖", own_only=False)
    if len(market) != 3:
        return
    for slot, (offer, listing, top) in enumerate(zip(offers, market, (201, 346, 493)), 1):
        if (offer.get("slot") != slot or listing.get("slot") != slot
                or (offer.get("who") == 1) != (listing.get("who") == 1)):
            # Any uncertainty about our own lead blocks all three buttons.
            for item in offers:
                item["quote_verified"] = False
            return
        current = listing.get("bid")
        offer["bid"] = current
        offer["closing"] = bool(offer.get("closing") or listing.get("closing"))
        if (not offer.get("bid_enabled") or offer.get("who") != 0 or listing.get("locked")
                or listing.get("obtained") or listing.get("won") or offer["closing"]):
            continue
        price, clue = offer.get("cost"), offer.get("id")
        if (type(price) is not int or price <= 0 or listing.get("cost") != price
                or clue not in CLUES or listing.get("id") != clue):
            continue
        leader = listing.get("who")
        if leader == 0:
            if current is not None:
                continue
        elif (leader not in (2, 3, 4) or type(current) is not int or current <= 0
              or not _same_amount(reader.reader, im[top+70:top+94, 931:998], current)):
            continue
        # A fuzzy preview is sufficient for a suggestion only. Paid bids
        # require the exact catalogue preview and both readings of the button.
        text, confidence = reader.reader.read(im[top+6:top+62, 903:1202])
        if confidence < .85 or _text(text) != _text(CLUES[clue]["preview"]):
            continue
        button = im[top+105:top+132, 1072:1189]
        action, confidence = reader.reader.read(cv2.resize(button, None, fx=2, fy=2,
                                                         interpolation=cv2.INTER_CUBIC))
        if action == "竞价" and confidence >= .85:
            offer["quote_verified"] = _check_price(im, reader.reader, top, price)


class PublicBids:
    """Pursue one card at a time. Switch only after a verified over-budget outbid."""
    def __init__(self, cap, room):
        if type(cap) is not int or cap < 0 or room not in (50000, 100000):
            raise ValueError("请核对线索竞价上限和场次")
        self.cap = cap
        self.room_index = {50000: 1, 100000: 2}[room]
        self.attempts = {}
        self.retired = set()
        self.won_turns = set()
        self.warning = ""
        self.note = ""

    def acknowledge(self, turn, slot, clue, cost):
        # May be unconfirmed. Never send the same button/amount twice.
        last = self.attempts.get(turn)
        if last and last[1] != clue:
            # Commit a switch only after the click, never during the preview
            # or third-frame recheck. An old screen cannot revive the old card.
            self.retired.add((turn,last[1]))
        self.attempts[turn] = slot, clue, cost

    def observe(self, frame, turn):
        last = self.attempts.get(turn)
        if not last or frame.get("stage") != "线索拍卖" or frame.get("turn") != turn:
            return
        for offer in frame.get("offers", []):
            if offer.get("who") != 1:
                continue
            if offer.get("won"):
                self.won_turns.add(turn)
            current, price = offer.get("bid"), offer.get("cost")
            # A winning card can move to slot one. If its current price is
            # unreadable use the next quote only as a reason to abstain.
            if offer.get("id") == last[1] and type(price) is int:
                step = CLUES[last[1]]["roomPrices"][self.room_index]
                if price > step and not price % step:
                    current = max(current if type(current) is int else 0, price-step)
            if type(current) is not int or current <= 0:
                continue
            if current > self.cap:
                self.warning = "本人线索报价超过上限，本局停止自动线索竞价"
            if offer.get("id") == last[1] and current > last[2]:
                self.attempts[turn] = last[0], last[1], current

    def _quotes(self, offers):
        """Validate live bids independently of the model's candidate ordering."""
        quotes = {}
        for offer in offers:
            slot, clue, price = (offer.get(k) for k in ("slot", "id", "cost"))
            if (offer.get("quote_verified") is not True or offer.get("bid_enabled") is not True
                    or offer.get("locked") or offer.get("closing") or type(price) is not int
                    or type(clue) is not int or clue not in CLUES
                    or sum(o.get("id") == clue for o in offers) != 1):
                continue
            step = CLUES[clue]["roomPrices"][self.room_index]
            current = offer.get("bid")
            if current is None:
                current = 0   # Only a verified opening quote may lack a leader.
            if type(current) is int and current >= 0 and not current % step and price == current + step:
                quotes[clue] = (slot,current,price,step)
        return quotes

    def choose(self, frame, result, turn, *, receipts=0):
        """Return (slot, clue, displayed next price) or abstain. Never click here."""
        self.note = ""
        self.observe(frame, turn)
        if (not self.cap or self.warning or turn in self.won_turns or not result or result.get("warnings")
                or frame.get("stage") != "线索拍卖" or frame.get("turn") != turn
                or type(turn) is not int or turn not in range(1, 5)):
            return
        wallet, seconds, spent = (frame.get(k) for k in ("wallet", "shop_seconds", "spent"))
        # A confirmed subtotal is sufficient for clue auctions only. The
        # actual limit remains the lesser of live balance and per-card cap.
        if spent is None and type(receipts) is int and receipts > 0:
            spent = receipts
        if (type(wallet) is not int or wallet <= 0 or type(seconds) is not int or seconds < 3
                or type(spent) is not int or spent < 0):
            return
        offers = frame.get("offers") or []
        if (len(offers) != 3 or [o.get("slot") for o in offers] != [1, 2, 3]
                or any(o.get("who") != 0 or o.get("obtained") or o.get("won") for o in offers)):
            return
        limit = min(wallet,self.cap)
        quotes = self._quotes(offers)
        last = self.attempts.get(turn)
        over_budget = None
        if last:
            old_slot, old_clue, old_price = last
            prior = quotes.get(old_clue)
            if not prior or prior[0] != old_slot or prior[1] <= old_price:
                self.note = f"等待核实 {old_slot} 号是否被反超"
                return
            # The same affordability test applies to the old card and every
            # replacement. A rival can raise the dynamic quote before the click.
            _, _, next_price, step = prior
            if next_price + step > limit:
                over_budget = old_slot, next_price

        candidates = []
        for item in result.get("ranking", []):
            clue = item["id"]
            if clue not in quotes or (turn, clue) in self.retired:
                continue
            if last and not over_budget and clue != last[1]:
                continue
            slot, _, price, step = quotes[clue]
            score = item.get("score")
            if (item.get("cost") != price or item.get("redundant") or item.get("reason")
                    or type(score) is not int or score <= 0):
                continue
            candidates.append((score,price,slot,clue,step))

        # The best card may already exceed the cap on the first observation.
        candidates.sort(key=lambda c: (-c[0],c[1],c[2]))
        if not last and candidates:
            _, price, slot, _, step = candidates[0]
            if price + step > limit:
                over_budget = slot, price
        affordable = [c for c in candidates if c[1] + c[4] <= limit]
        if over_budget:
            old_slot, next_price = over_budget
            self.note = f"{old_slot} 号下一口 {next_price:,} 币，含预留一档超预算"
            # The displayed score has already deducted the current card price.
            if not affordable:
                self.note += " · 暂无可竞价的正分非重复线索，跳过"
                return
            _, price, slot, clue, _ = affordable[0]
            self.note += f" · 改拍 {slot} 号"
            return slot, clue, price
        # Preserve the original conservative opening and same-card raises.
        if affordable:
            score, price, slot, clue, step = max(affordable,key=lambda c: (c[0]-c[4],-c[1],-c[2]))
            if score > step:
                return slot, clue, price
