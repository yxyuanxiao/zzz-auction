"""只读外部回放。按上游 README，index.json 收录的是富豪场。

帧中 marks 为增量。到结算前最后一个有效时点为止累积观测，严格排除
结算帧、结算后帧、事后计算的 results、eventEvidence 和估值样本。
不使用结算价格选择、修正或排序任何观测，也不写入本机训练集。
"""
from collections import defaultdict
from functools import lru_cache
import json
from zipfile import ZipFile, is_zipfile

from auction.catalog import GROUPS, ITEMS, REF, normalize_cat
from auction.evidence import Evidence


DATA = REF / "ZenlessZoneZero-Auction" / "data"
AGENT = "叶瞬光"
KEYS = {pair: str(key) for key, pair in GROUPS.items()}
PHASES = {"ability", "purchase", "board", "public", "auction"}


@lru_cache(None)
def _prices():
    return {it["id"]: it["value"] for it in json.loads((DATA / "auction-catalog.json").read_bytes())}


def _clue_key(c):
    kind = c["kind"]
    if kind == "extreme":
        return {("rarity", "area"): "8106", ("rarity", "value"): "8401",
                ("area", "value"): "8402"}.get((c.get("metric"), c.get("sample_metric")))
    where = c.get("where", {})
    if not where:
        return "8201" if kind == "count" else None
    metric = {"average": "avg", "cells": "area", "count": "count", "value": "total"}.get(kind)
    if len(where) == 1:
        name, values = next(iter(where.items()))
        if name in {"rarities", "areas", "categories"} and len(values) == 1:
            return KEYS.get((normalize_cat(values[0]), metric))


def _items(marks):
    """只用图鉴能匹配的实线矩形。重复锚点合并，冲突与重叠两侧均不计。"""
    slots = {}
    occupied = defaultdict(set)
    for (r, c), copies in marks.items():
        attrs = {}
        for key, field in (("width", "w"), ("height", "h"), ("rarity", "q"), ("category", "cat")):
            seen = {m[key] for m in copies if m.get(key)}
            if len(seen) > 1:
                break
            if seen:
                attrs[field] = seen.pop()
        else:
            w, h = attrs["w"], attrs["h"]
            if not (1 <= r <= 11 - h and 1 <= c <= 13 - w):
                continue
            pool = [it for it in ITEMS if all(it[k] == v for k, v in attrs.items())]
            if not pool:
                continue
            ids = {m["item_id"] for m in copies if m.get("identity_source") == "board_art" and m.get("item_id")}
            if len(ids) == 1:
                price = _prices().get(ids.pop())
                if any(it["price"] == price for it in pool):
                    attrs["price"] = price
            slots[r, c] = attrs
            for y in range(r, r+h):
                for x in range(c, c+w):
                    occupied[y, x].add((r, c))
    for owners in occupied.values():
        if len(owners) > 1:
            for key in owners:
                slots.pop(key, None)
    return slots


def _state(frames):
    skill = frames[-1].get("yeSkill") or {}
    if skill.get("active") is not True or skill.get("character") != AGENT:
        return None
    turn = skill.get("currentRound")
    if turn not in (1, 2, 3, 4):
        return None
    marks, values = defaultdict(list), defaultdict(set)
    for f in frames:
        for m in f.get("marks", []):
            if m.get("width") and m.get("height") and m.get("outline") != "dashed":
                marks[m["row"], m["col"]].append(m)
        for clue in f.get("clues", []):
            if clue.get("enabled") is not True or clue.get("value") is None:
                continue
            key = _clue_key(clue)
            if key:
                values[key].add(float(clue["value"]))
    slots = _items(marks)
    if len(slots) < 5:
        return None
    known = {k: next(iter(v)) for k, v in values.items() if len(v) == 1}
    known["min_cells"] = max((r+it["h"]-2)*12 + c+it["w"]-1 for (r,c), it in slots.items())
    complete = []
    for reveal in skill.get("rounds", []):
        if reveal.get("status") != "confirmed" or reveal.get("board_status") != "complete":
            continue
        cat = reveal["category"]
        n = sum(it.get("cat") == cat for it in slots.values())
        if n and n == reveal.get("possible_count"):
            complete.append(cat)
    items = [dict(it,x=c,y=r) for (r,c),it in slots.items()]
    return dict(room=100000, agent=AGENT, round=turn, known=known, items=items,
                complete_cats=complete, options=[], spent=0)


def games():
    """每局最多一次，返回 (归档 ID, 可见状态, 结算箱值)。仅用于估价回测。"""
    folder = DATA / "replays"
    for entry in json.loads((folder / "index.json").read_bytes()):
        path = folder / (entry["id"] + ".zip")
        if not is_zipfile(path):
            raise RuntimeError(f"{path.name} 缺失或仅为 Git LFS 指针，请同步公开回放")
        with ZipFile(path) as z:
            replay = json.loads(z.read("record.json"))["payload"]["replay"]
        settlement = replay["settlement"]
        live = []
        for f in replay["frames"]:
            if f["phase"] == "settlement" or f["id"] == settlement["frame_id"]:
                break
            if f["phase"] in PHASES and f["time"] < settlement["time"]:
                live.append(f)
        if not live:
            continue
        state = _state(sorted(live, key=lambda f: f["time"]))
        if not state:
            continue
        try:
            Evidence(state)
        except ValueError:
            continue  # 仅检查拍前观测能否自洽
        actual = settlement.get("value")
        if type(actual) is int and actual > 0 and actual % 50 == 0:
            yield entry["id"], state, actual
