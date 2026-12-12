"""Conservative evidence for 1P 叶瞬光. No values from the settlement board."""

CATEGORIES = frozenset(("战术装备", "工业物资", "珠宝饰品", "音像文件", "收藏纪念", "日用服饰"))


def partial_cells(marks, items):
    """A broken rim marks a cell, never an extra independent item."""
    occupied = {(x, y) for m in items for y in range(m["y"], m["y"] + m["h"])
                for x in range(m["x"], m["x"] + m["w"])}
    cells, ambiguous = {}, set()
    for mark in marks:
        if not mark.get("confirmed_dashed") or mark.get("w") or mark.get("h"):
            continue
        x, y = mark.get("x"), mark.get("y")
        if x not in range(1, 13) or y not in range(1, 11) or (x, y) in occupied:
            continue
        attrs = {}
        if mark.get("q") in tuple("CBASZ"):
            attrs["q"] = mark["q"]
        if mark.get("cat") in CATEGORIES:
            attrs["cat"] = mark["cat"]
        if not attrs:
            continue
        if (x, y) in cells and cells[x, y] != attrs:
            ambiguous.add((x, y))
        cells[x, y] = attrs
    return [dict(x=x, y=y, **attrs) for (x, y), attrs in sorted(cells.items())
            if (x, y) not in ambiguous]


def positions(items, cat):
    return frozenset((m["x"], m["y"], m.get("w"), m.get("h"), m.get("q"))
                     for m in items if m.get("cat") == cat)


class SkillEvidence:
    def __init__(self):
        self.banner = False
        self.opening = None
        self.receipts = set()
        self.counts = {}
        self.locks = {}
        self.rejected = set()

    def reject(self, cat):
        self.locks.pop(cat, None)
        self.rejected.add(cat)

    def observe(self, frame, items, partial):
        stage = frame["stage"]
        if stage == "线索记录":
            self.receipts.update(CATEGORIES.intersection(frame.get("skill_categories", [])))
        if stage == "表格":
            for stat in frame.get("stats", []):
                cat = stat["scope"]
                if cat not in CATEGORIES or stat["kind"] != "件数" or "upper" in stat:
                    continue
                value = float(stat["value"])
                if not value.is_integer() or not 0 <= value <= 120:
                    continue
                if self.counts.get(cat, value) != value:
                    self.reject(cat)
                self.counts[cat] = int(value)
        marks = frame.get("marks") or []
        if stage == "线索购买" and frame.get("turn") == 1:
            self.observe_opening(frame, marks, items)

        # Later rounds mix the skill with previous public and purchased
        # reveals. A new cluster is not enough: require the explicit skill
        # receipt, an exact table count and that many named, graded outlines.
        for cat in self.receipts - self.rejected:
            named = positions(items, cat)
            if (cat not in self.locks and named and self.counts.get(cat) == len(named)
                    and all(p[-1] for p in named)):
                self.locks[cat] = named

        active = []
        for cat, old in list(self.locks.items()):
            visible = positions(items, cat)
            extra = positions(marks, cat) if marks else set()
            if (self.counts.get(cat, len(old)) != len(old)
                    or any(m.get("cat") == cat for m in partial)
                    or any(p[-1] and p not in old for p in visible | extra)):
                self.reject(cat)
            elif visible == old:
                active.append(cat)
        return sorted(active)

    def observe_opening(self, frame, marks, items):
        # During the animation the 1P banner can hide the upper-left cells.
        # It proves skill activation but cannot by itself prove a complete set.
        if frame.get("own_category_banner"):
            self.banner = True
        seconds = frame.get("shop_seconds")
        offers = frame.get("offers", [])
        if (not self.banner or frame.get("spent") != 0 or not seconds
                or len(offers) != 3 or any(o.get("remaining_purchases") != 1
                                          or o.get("obtained") for o in offers)
                or len(marks) < 2 or len(marks) != len(items)
                or any(not m.get("q") or not m.get("w") or not m.get("h")
                       or m.get("cat") not in CATEGORIES for m in marks)):
            self.opening = None
            return
        cat = marks[0]["cat"]
        here = positions(marks, cat)
        if len(here) != len(marks) or here != positions(items, cat):
            self.opening = None
            return
        signature = (cat, here)
        if self.opening and self.opening[0] == signature:
            if (seconds < self.opening[1] and seconds <= 25 and frame.get("unobscured")
                    and (frame.get("roles") or [""])[0] == "叶瞬光"
                    and not frame.get("own_category_banner") and cat not in self.rejected
                    and not self.locks and not self.rejected):
                self.locks[cat] = here
        else:
            self.opening = signature, seconds
