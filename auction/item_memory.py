"""Per-match history of attributes read on surviving solid rectangles."""
from .boards import CATALOG, geometry


_ATTRS = ("q", "cat", "id", "price")


def _recorded_box(item):
    if (not isinstance(item, dict) or any(type(item.get(k)) is not int
                                          for k in ("x", "y", "w", "h"))):
        raise ValueError("历史物品轮廓不完整")
    return geometry(item)


def screen_state(state):
    """Undo only the recorded additions for receipt checks and payment decisions."""
    if "item_memory" not in state and not state.get("likely_complete_cats"):
        return state
    raw = dict(state)
    raw.pop("likely_complete_cats", None)
    changes = raw.pop("item_memory", [])
    if not isinstance(changes, list):
        raise ValueError("历史物品补充记录格式有误")
    if changes:
        patches = {_recorded_box(m): m for m in changes}
        if len(patches) != len(changes) or not isinstance(state.get("items"), list):
            raise ValueError("历史物品补充记录与盘面不符")
        raw["items"] = []
        for item in state["items"]:
            patch = patches.pop(_recorded_box(item), {})
            if patch and (not any(k in patch for k in _ATTRS) or not patch.items() <= item.items()):
                raise ValueError("历史物品补充属性与盘面不符")
            raw["items"].append({k: v for k, v in item.items() if k not in _ATTRS or k not in patch})
        if patches:
            raise ValueError("历史物品补充记录缺少对应轮廓")
    return raw


def _supported(box, attrs):
    _, _, w, h = box
    pool = (CATALOG.get(attrs["id"]),) if "id" in attrs else CATALOG.values()
    return any(m and (m["w"], m["h"]) == (w, h)
               and all(m[k] == v for k, v in attrs.items()) for m in pool)


class ItemMemory:
    def __init__(self):
        self.seen = {}
        self.trusted = {}
        self.rejected = set()

    def observe(self, items, turn, stage):
        """Called only with fresh, double-read solids before settlement.

        Clock ticks, a pre-click reread and a cached board are not independent
        observations. Identity and price must have been read together.
        """
        phase = turn, stage
        for item in items:
            box = geometry(item)
            if box in self.rejected:
                continue
            seen = self.seen.setdefault(box, {})
            attrs = {k: item[k] for k in _ATTRS if item.get(k)}
            if any(k in seen and v != seen[k][0] for k, v in attrs.items()):
                self.rejected.add(box)
                continue
            pair = "id" in attrs and "price" in attrs
            if pair and not _supported(box, attrs):
                self.rejected.add(box)
                continue
            for k, value in attrs.items():
                _, first = seen.setdefault(k, (value, phase))
                if pair or (k in ("q", "cat") and first != phase):
                    self.trusted.setdefault(box, {})[k] = value

    def apply(self, state):
        """Produce a model input without editing the reader's observation."""
        changes, items = [], []
        for item in state["items"]:
            items.append(item)
            box = geometry(item)
            if box in self.rejected or box not in self.trusted:
                continue
            seen = self.seen[box]
            if any(k in item and item[k] != v for k, (v, _) in seen.items()):
                self.rejected.add(box)
                continue
            patch = {k: v for k, v in self.trusted[box].items() if k not in item}
            if not patch:
                continue
            attrs = {k: v for k, (v, _) in seen.items()}
            attrs.update({k: item[k] for k in _ATTRS if k in item})
            if not _supported(box, attrs):
                self.rejected.add(box)
                continue
            # A previously certified set must not gain extra members.
            ref = CATALOG.get(attrs.get("id"), {})
            if any(k not in item and patch.get(k, ref.get(k)) in state.get(lock, ())
                   for k, lock in (("q", "complete_grades"), ("cat", "complete_cats"))):
                continue
            x, y, w, h = box
            changes.append(dict(x=x, y=y, w=w, h=h, **patch))
            items[-1] = dict(item, **patch)
        return dict(state, items=items, item_memory=changes) if changes else state

    def reject(self, changes):
        self.rejected.update(geometry(m) for m in changes)
