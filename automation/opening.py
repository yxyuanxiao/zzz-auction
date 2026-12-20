"""Display-only ordering while the first personal shop is animating."""
from auction.metadata import CLUES


def read_menu(im, module, vision):
    """Try just the three cards during the first seconds of round one."""
    if not (module.score(im, vision.assets["p0"], 700, 69) >= .86
            and module.score(im, vision.assets["r1"], 491, 69) >= .90):
        return
    evidence = vision.evidence
    seconds = evidence.clock_seconds(im)
    if type(seconds) is not int or not 26 <= seconds <= 30 or evidence.personal_counter(im) != (0, 1):
        return
    if module.after_coin(vision.reader, im, 942, 150, 1118, 177) != 0:
        return
    role = evidence.players(im, seats=1)[0]
    if not role:
        # The skill banner can obscure our portrait. Match the same red
        # 1P marker and skill name required by the pinned full reader.
        tag = im[208:224, 206:228].astype(int)
        if ((tag[:,:,2] > 150) & (tag[:,:,1] < 60) & (tag[:,:,0] < 65)).sum() > 80:
            name, confidence = vision.reader.read(im[200:224, 107:179])
            if name == "品类揭示" and confidence > .83:
                role = "叶瞬光"
    if not role:
        return
    offers = evidence.offers(im, "线索购买", own_only=True, counter=(0, 1))
    # IDs, prices and slot positions only. No OCR strings or input targets.
    fields = ("slot", "id", "cost", "remaining_purchases", "obtained", "locked")
    return dict(stage="线索购买", turn=1, spent=0, roles=[role], shop_seconds=seconds,
                offers=[{k: o.get(k) for k in fields} for o in offers])


def _cards(match, frame):
    if (not frame or frame.get("stage") != "线索购买" or frame.get("turn") != 1
            or type(frame.get("shop_seconds")) is not int or not 3 <= frame["shop_seconds"] <= 30
            or match.done or match.turn > 1 or frame.get("spent") != 0
            or (frame.get("roles") or [""])[0] != match.agent
            or frame.get("stats") or frame.get("revealed_ids") or frame.get("category_reveals")
            or 1 in match.costs.attempted or 1 in match.costs.purchased):
        return
    offers = frame.get("offers") or []
    if ([o.get("slot") for o in offers] != [1, 2, 3]
            or any(o.get("id") not in CLUES or o.get("cost") != match.cost
                   or o.get("obtained") or o.get("locked") or o.get("remaining_purchases") != 1
                   for o in offers)):
        return
    ids = tuple(o["id"] for o in offers)
    if len(set(ids)) == 3:
        return ids


def _order(result, ids, price):
    if result.get("warnings"):
        return ""
    ranked = [r for r in result.get("ranking", ()) if r.get("id") in ids
              and r.get("cost") == price and type(r.get("score")) is int]
    slots = [ids.index(r["id"])+1 for r in ranked
             if not r.get("redundant") and not r.get("reason") and r["score"] > 0]
    if not slots and len({r["id"] for r in ranked}) == len(ids):
        return "暂无正分卡"
    return "  ›  ".join(f"{slot} 号" for slot in slots)


class OpeningPreview:
    def __init__(self):
        self.previous = self.menu = None
        self.order = ""
        self.probes = 0

    def probe(self, im, module, vision, match):
        # Two fresh captures at most. On any ambiguity go straight to the
        # full detector, which is the sole source of real game observations.
        frame = read_menu(im, module, vision)
        if not _cards(match, frame):
            return
        self.probes += 1
        return dict(frame, opening_only=True)

    def observe(self, match, frame, ready):
        previous, self.previous = self.previous, _cards(match, frame)
        ids = self.previous
        if not ids or ids != previous:
            return ""
        if match.started:
            # A purchase attempt or a different shop must not revive the prior.
            if (match.stage != "线索购买" or not match.result or not match.state
                    or tuple(match.state.get("options", ())) != ids):
                return ""
            if ready and not (frame.get("own_category_banner") or frame["shop_seconds"] > 24):
                return ""
            order = _order(match.result, ids, match.cost)
            return f"参考顺序  {order}  ·  盘面复核中" if order else ""
        # Two equal menus can precede the first stable board. No animated
        # marks, guessed categories, wallet, or result enters the match.
        if self.menu != ids:
            self.menu, self.order = ids, ""
            state = dict(room=match.room, agent=match.agent, round=1, spent=0,
                         items=[], known={}, options=list(ids), costs={str(i): match.cost for i in ids})
            try:
                self.order = _order(match._screen_predict(state), ids, match.cost)
            except (ValueError, MemoryError):
                return ""
        return f"开局初排  {self.order}  ·  未计盘面" if self.order else ""
