"""Per-card display readings. These never enter Match, the archive or click checks."""
from auction.card_order import order_key
from auction.metadata import CLUES


def _identity(offers, offer):
    slot, clue = offer.get("slot"), offer.get("id")
    if (type(slot) is int and slot in (1, 2, 3) and type(clue) is int and clue in CLUES
            and sum(o.get("id") == clue for o in offers) == 1
            and sum(o.get("slot") == slot for o in offers) == 1):
        return slot, clue


def _price(offer, step):
    price, bid = offer.get("cost"), offer.get("bid")
    # Read-only capture sees the next-price button but not rival badges.
    if (offer.get("bid_enabled") is True and type(price) is int and price > 0 and not price % step
            and (bid is None or (type(bid) is int and bid >= 0 and price == bid + step))):
        return price


def _priority(card):
    if "score" not in card:
        return (2, card["slot"])
    price = card["gain"] - card["score"]
    return (int(card["over"]), *order_key(card["score"], price, card["id"]))


class PublicPreview:
    """Cache information gain, never the price used for the next score."""

    def __init__(self):
        self.context = None
        self.tried = False
        self.gains = {}
        self.previous = {}

    def observe(self, match, frame, ready):
        previous, self.previous = self.previous, {}
        if (not frame or frame.get("stage") != "线索拍卖" or match.done
                or not match.state or not match.result or not match.role_ok or not match.room_ok
                or type(frame.get("turn")) is not int or frame["turn"] != match.turn
                or match.state.get("round") != match.turn
                or match.turn not in (1, 2, 3, 4)):
            return
        offers = frame.get("offers") or []
        identities = {key: o for o in offers if (key := _identity(offers, o))}
        leading = any(o.get("who") == 1 for o in offers)
        context = {k: v for k, v in match.state.items() if k not in ("options", "costs")}
        if context != self.context:
            self.context, self.tried, self.gains = context, False, {}
        initial = match.stage != "线索拍卖"
        ranking = ()
        if ready:
            ranking = match.result.get("ranking", ())
        elif initial and not leading and identities and identities.keys() == previous.keys() and not self.tried:
            # Bids can move from the moment the shop opens. Two matching
            # slot/ID reads allow a one-off estimate on the last confirmed
            # board of this round, even before the first stable auction row.
            self.tried = True
            ids = [key for _, key in identities]
            state = dict(context, options=ids, costs={str(key): 0 for key in ids})
            try:
                ranking = match._screen_predict(state).get("ranking", ())
            except (ValueError, MemoryError):
                return
        by_id = {r["id"]: r for r in ranking if type(r.get("gain")) is int}

        cap = match.public.cap if match.public else 0
        cards = []
        for key, offer in identities.items():
            slot, clue = key
            if clue in by_id:
                row = by_id[clue]
                self.gains[key] = {k: row[k] for k in
                                   ("gain", "text", "skill", "basis", "reason", "redundant", "decision_gain") if k in row}
            card = dict(self.gains.get(key, {}), slot=slot, id=clue)
            cards.append(card)
            self.previous[key] = None
            if offer.get("who") == 1:
                card["leading"] = True
                card["confirmed"] = bool(offer.get("won"))
            elif leading or any(offer.get(k) for k in ("obtained", "won", "locked", "closing")):
                card["locked"] = True
            elif "gain" in card and not (card.get("reason") or card.get("redundant")):
                step = CLUES[clue]["roomPrices"][1 if match.room == 50000 else 2]
                price = _price(offer, step)
                if price is None:
                    card["waiting"] = True
                    continue
                checked = offer.get("quote_verified") is not False
                self.previous[key] = price if checked else None
                card["score"] = card["gain"] - price
                card["over"] = bool(cap and price > cap)
                if not initial and checked and (ready or previous.get(key) == price):
                    card["cost"] = price
                    if "decision_gain" in card:
                        card["decision_net"] = card["decision_gain"]-price
                else:
                    card["estimate"] = True

        if not any("gain" in card or card.get("leading") for card in cards):
            return
        cards.sort(key=_priority)
        order = [c["slot"] for c in cards if c.get("score", 0) > 0 and not c["over"]]
        return dict(match_id=match.match_id, turn=match.turn, cards=cards, order=order, initial=initial)
