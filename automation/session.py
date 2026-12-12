"""Pure one-match policy, shared by the screen reader and offline tests."""
from dataclasses import dataclass
import json
import re
from uuid import uuid4

from .skill import CATEGORIES, SkillEvidence, partial_cells

AGENT = "叶瞬光"
ROOMS = {"新贵场": (50000, 3000, 250000), "富豪场": (100000, 6000, 500000)}
ROUND_STAGES = {"线索购买", "公共线索", "线索拍卖"}
STATS = {
    ("全部", "最高品质"): 8001, ("全部", "每格均价"): 8002,
    ("全部", "件数"): 8201, ("全部", "占格"): "cells",
    ("全部", "最高品质单件占格"): 8106, ("全部", "最高品质单价"): 8401,
    ("全部", "占格最多单价"): 8402,
}
for scope, kind, first in (
    ("BASZ", "占格", 8102), ("CBASZ", "件数", 8202), ("CBASZ", "总价", 8301),
    ("ASZ", "单件均价", 8502),
    (("战术装备", "珠宝饰品", "音像文件", "收藏纪念", "日用服饰", "工业物资"), "总价", 8306),
    (("战术装备", "工业物资", "珠宝饰品", "音像文件", "收藏纪念", "日用服饰",
      "1格", "2格", None, "4格", "6格"), "单件均价", 8509),
):
    STATS.update({(key, kind): first + i for i, key in enumerate(scope) if key})


GROUP_FIELDS = {"单件均价": "avg", "每格均价": "per_cell", "件数": "count",
                "占格": "area", "总价": "total"}
GROUP_SCOPES = CATEGORIES.union("CBASZ", ("全部",))
SCOPE_NAMES = {"全箱": "全部", "音像制品": "音像文件", "工业制品": "工业物资", "服饰日用": "日用服饰"}
STAT_NUMBER = re.compile(r"[0-9]{1,9}(?:\.[0-9]{1,4})?")


def _readings(rows):
    """Return a sanitized row, its numbered or extra key, and its exact value."""
    for row in rows:
        # Archived rows omit owner. The pinned reader marks every live stat
        # as our own (1P) or public, including lines in the records drawer.
        if (not isinstance(row, dict) or row.get("owner", "1P") not in ("1P", "公共")
                or row.get("actor", AGENT) != AGENT):
            continue
        scope, kind = row.get("scope"), row.get("kind")
        if not isinstance(scope, str) or not isinstance(kind, str):
            continue
        scope = SCOPE_NAMES.get(scope, scope)
        card = STATS.get((scope, kind))
        if card is None and (scope not in GROUP_SCOPES or kind not in GROUP_FIELDS):
            continue
        raw = row.get("value")
        if not STAT_NUMBER.fullmatch(str(raw)):
            continue
        value = float(raw)
        if value > 100_000_000:
            continue
        clean = dict(scope=scope, kind=kind, value=raw)
        if "upper" in row:
            # Keep valid abbreviated ranges in snapshot metadata only.
            upper = row["upper"]
            if STAT_NUMBER.fullmatch(str(upper)) and value <= float(upper) <= 100_000_000:
                yield dict(clean, upper=upper), None, None
            continue
        if kind in ("单件均价", "每格均价"):
            if not value or len(str(raw).partition(".")[2]) > 2:
                continue
        elif not value.is_integer():
            continue
        if kind in ("件数", "占格") and (value > 120 or (scope == "全部" and not value)):
            continue
        if kind == "总价" and (value % 50 or (scope == "全部" and not value)):
            continue
        if card == 8001:
            if value > 4:
                continue
            value = "CBASZ"[int(value)]
        elif value.is_integer():
            value = int(value)
        if card is not None:
            yield clean, str(card), value
        else:
            yield clean, ("全箱" if scope == "全部" else scope, GROUP_FIELDS[kind]), value


def facts(rows):
    """Legacy numbered inputs for the mathematical model's known map."""
    for _, key, value in _readings(rows):
        if isinstance(key, str):
            yield key, value


def board(marks):
    """Keep only distinct, non-overlapping solid outlines. Coordinates start at 1."""
    result, used = [], set()
    for mark in marks:
        x, y, w, h = (int(mark.get(key) or 0) for key in ("x", "y", "w", "h"))
        if not (1 <= w <= 4 and 1 <= h <= 4 and 1 <= x <= 13-w and 1 <= y <= 11-h):
            continue
        if mark.get("confirmed_dashed") or mark.get("dashed"):
            continue
        cells = {12*(j-1)+i for i in range(x, x+w) for j in range(y, y+h)}
        if used & cells:
            raise ValueError("屏幕中识别出重叠藏品")
        used.update(cells)
        result.append({k: mark[k] for k in ("x", "y", "w", "h", "q", "cat", "price") if mark.get(k)})
    return result, max(used, default=0)


def metadata(frame):
    """Explicit allowlist. Never persist raw OCR text, screenshots or balances."""
    stage = frame["stage"]
    offers = []
    confirmed = []
    for o in frame.get("offers", []):
        own = o.get("who") == 1
        bought = ((stage == "线索购买" and o.get("obtained")) or
                  (stage == "线索拍卖" and o.get("won") and own))
        if bought and o.get("id"):
            confirmed.append(o["id"])
        item = {k: o[k] for k in ("slot", "id", "cost", "bid", "remaining_purchases",
                                  "buy_enabled", "bid_enabled", "locked", "closing") if k in o}
        offers.append(dict(item, confirmed=bool(bought), leading=own))
    stats = [{k: s[k] for k in ("scope", "kind", "value", "upper") if k in s}
             for s in frame.get("stats", [])]
    f = frame.get("final", {})
    final = {k: f[k] for k in ("highest", "preview", "step", "left", "leading", "seconds")
             if k in f}
    own_bid = next((v for seat, v in zip(f.get("seats", []), f.get("bids", []))
                    if seat == 1 and v and v > 0), None)
    return dict(stage=stage, offers=offers, confirmed_clues=confirmed, stats=stats,
                final=final, confirmed_bid=own_bid, shop_seconds=frame.get("shop_seconds"))


@dataclass(frozen=True)
class Action:
    name: str
    x: int
    y: int   # 1280 x 800 reader coordinates, with 40 px letterbox on both sides
    cost: int = 0
    slot: int = 0
    clue: int = 0

    @property
    def automatable(self):
        # Public bid buttons submit a *dynamic* next price with no preview.
        return self.name in ("购买", "继续", "确认出价", "选择角色", "确定角色", "上调一档")

    @property
    def key(self):
        return (self.name, self.cost) if self.name == "上调一档" else self.name


class Match:
    """Accept only repeated observations. The caller explicitly acknowledges clicks."""

    def __init__(self, predict, record, room="新贵场", max_bid=0, clue_budget=12000):
        self.predict, self.writer = predict, record
        self.room, self.cost, self.step = ROOMS[room]
        self.max_bid, self.clue_budget = max_bid, clue_budget
        self.match_id = "screen-" + uuid4().hex
        self.done = self.settled = self.started = self.role_ok = self.room_ok = False
        self.last_key = self.state = self.result = self.saved = None
        self.turn = self.spent = self.reserved = 0
        self.known = {}
        self.group_facts = {}
        self.revealed_ids = set()
        self.category_reveals = {}
        self.items = []
        self.partial = []
        self.skill = SkillEvidence()
        self.rejected_cats = frozenset()
        self.actions = set()
        self.logged = set()
        self.stage = None
        self.status = "等待叶瞬光和场次读数"

    def record(self, *args, **kwargs):
        try:
            self.writer(*args, **kwargs)
        except MemoryError as exc:
            raise RuntimeError("内存不足，无法写入对局，已停止") from exc
        except ValueError as exc:
            # Writer errors are fatal and must not be treated as an invalid
            # board frame that could be skipped while play continues.
            raise RuntimeError("本地记录校验失败，已停止") from exc

    def acknowledge(self, action):
        self.actions.add((self.turn, action.key))
        if self.state is None or self.result is None:
            return  # The character selection dialog has no auction state yet.
        attempt = dict(event="action", stage=self.stage, action=action.name, source="screen")
        if action.name == "购买":
            self.reserved = max(self.reserved, self.spent) + action.cost
            attempt.update(selected_clue=action.clue, selected_cost=action.cost, slot=action.slot)
        elif action.name == "确认出价":
            attempt.update(submitted_bid=action.cost)
        elif action.name == "上调一档":
            attempt.update(next_preview=action.cost)
        self.record(self.match_id, self.state, self.result, **attempt)

    def stop(self, reason):
        self.status, self.done = reason, True

    @staticmethod
    def fingerprint(frame):
        # Timer is allowed to advance. A changed price, wallet, slot, board,
        # settlement number or button state invalidates the candidate action.
        return {k: v for k, v in frame.items() if k not in ("shop_seconds", "final")} | {
            "final": {k: v for k, v in frame.get("final", {}).items() if k != "seconds"}}

    def observe(self, frame):
        if self.done:
            return
        stage = frame.get("stage")
        key = self.fingerprint(frame)
        if key != self.last_key:
            self.last_key = key
            return
        if stage == "结算":
            if frame.get("final_ready"):
                self.settle(frame)
            return
        if stage in ("角色选择", "选场"):
            if self.started:
                self.stop("已返回选场，结束此局")
            elif stage == "角色选择":
                if frame.get("selected") == AGENT:
                    if frame.get("confirm") and (0, "确定角色") not in self.actions:
                        return Action("确定角色", 876, 586)
                elif AGENT in frame.get("available", {}) and (0, "选择角色") not in self.actions:
                    return Action("选择角色", *frame["available"][AGENT])
            return
        if stage not in ROUND_STAGES | {"最终拍卖", "线索记录", "表格"}:
            return
        role = (frame.get("roles") or [""])[0]
        if role and role != AGENT:
            self.stop(f"1P 为{role}，与指定角色不符")
            return
        self.role_ok |= role == AGENT
        if stage == "线索购买":
            prices = [o["cost"] for o in frame.get("offers", []) if o.get("cost")]
            if len(prices) >= 2 and len(set(prices)) == 1:
                if prices[0] != self.cost:
                    self.stop("个人线索价格与所选场次不符")
                    return
                self.room_ok = True
        if stage == "最终拍卖":
            step = frame.get("final", {}).get("step")
            if step and step != self.step:
                self.stop("终拍步长与所选场次不符")
                return
            self.room_ok |= step == self.step
        if not (self.role_ok and self.room_ok):
            return
        self.started = True
        stats = []
        for row, k, value in _readings(frame.get("stats") or ()):
            stats.append(row)
            if k is None:
                continue
            if isinstance(k, tuple):
                scope, field = k
                group = self.group_facts.setdefault(scope, {})
                if scope in CATEGORIES and field == "count":
                    # Keep the existing skill conflict policy. A disputed
                    # count cannot keep a category locked via a second key.
                    if scope in self.skill.rejected or group.get(field, value) != value:
                        self.skill.reject(scope)
                        group.pop(field, None)
                        continue
                if group.get(field, value) != value:
                    self.stop(f"{scope}{row['kind']}读数冲突，停止本局")
                    return
                group[field] = value
                continue
            # Two random witnesses can have different values within a tied group.
            if k in ("8106", "8401", "8402") and k in self.known:
                continue
            if self.known.get(k, value) != value:
                self.stop(f"线索 {k} 读数冲突，停止本局")
                return
            self.known[k] = value
        # SkillEvidence and metadata must see the same filtered rows.
        frame = dict(frame, stats=stats)
        if stage in ("线索记录", "表格"):
            turn = self.turn
        else:
            turn = 5 if stage == "最终拍卖" else frame.get("turn")
        if not turn or turn not in range(1, 6):
            return
        if turn < self.turn:
            self.stop("回合倒退，停止以免混入下一局")
            return
        self.turn = turn
        spent = None if stage in ("线索记录", "表格") else frame.get("spent")
        if spent is not None and spent < self.spent:
            self.stop("累计投入回退，停止以免混入下一局")
            return
        self.spent = spent if spent is not None else self.spent
        try:
            action = self.decide(frame)
        except MemoryError:
            # Keep only completed observations. A stale estimate cannot authorize
            # an action, even after a successful re-read of the same screen.
            self.last_key = self.result = None
            self.status = "内存紧张，暂停估价和操作，等待读取新画面"
            return
        except ValueError as exc:
            self.status = f"本帧不可用，暂停操作 · {exc}"
            self.result = None
            return
        if action and (turn, action.key) not in self.actions:
            return action

    def decide(self, frame):
        stage = frame["stage"]
        # Only the double-checked receipts, never the list of cards on sale.
        self.revealed_ids.update(frame.get("revealed_ids", ()))
        for category,fields in frame.get("category_reveals",{}).items():
            if category in CATEGORIES:
                self.category_reveals.setdefault(category,set()).update(fields)
        complete_grades = []
        if frame.get("marks") and stage not in ("表格", "线索记录"):
            items, bound = board(frame["marks"])
            if items and len(items) >= len(self.items):
                self.items = items
                self.known["min_cells"] = max(bound, self.known.get("min_cells", 0))
            self.partial = partial_cells(frame["marks"], self.items)
            if (frame.get("unobscured") and items and self.items==items
                    and len(items)==len(frame["marks"]) and not self.partial
                    and all(m.get("q") in tuple("CBASZ") for m in items)):
                for i,q in enumerate("CBASZ"):
                    n = sum(m["q"]==q for m in items)
                    if n and 3001+i in self.revealed_ids and self.known.get(str(8202+i),n)==n:
                        complete_grades.append(q)
        complete = self.skill.observe(frame, self.items, self.partial)
        offers = [o for o in frame.get("offers", [])
                  if o.get("id")
                  and not any(o.get(k) for k in ("locked", "obtained", "won", "closing"))
                  and o.get("who") != 1 and o.get("cost") is not None]
        state = {"room": self.room, "agent": AGENT, "round": self.turn,
                 "items": self.items, "known": self.known.copy(), "spent": self.spent,
                 "complete_cats": complete, "partial": self.partial,
                 "costs": {str(o["id"]): o["cost"] for o in offers},
                 "options": list(dict.fromkeys(o["id"] for o in offers))}
        groups = {scope: values.copy() for scope, values in self.group_facts.items() if values}
        if groups:
            state["group_facts"] = groups
        if self.revealed_ids:
            state["revealed_ids"] = sorted(self.revealed_ids)
        if self.category_reveals:
            state["category_reveals"] = {k:sorted(v) for k,v in self.category_reveals.items()}
        counts = {k:n for k,n in self.skill.counts.items() if k not in self.skill.rejected}
        if counts:
            state["category_counts"] = counts
        if complete_grades:
            state["complete_grades"] = complete_grades
        if (state != self.state or self.result is None
                or self.rejected_cats != self.skill.rejected):
            try:
                result = self.predict(state)
            except ValueError:
                if not complete and not complete_grades:
                    raise
                # An inferred complete category is weaker evidence than a
                # price or count. Re-try without the lock, never drop a clue.
                for cat in complete:
                    self.skill.reject(cat)
                state["complete_cats"] = []
                state.pop("complete_grades",None)
                result = self.predict(state)
                if complete_grades:
                    result = dict(result, warnings=[*result.get("warnings", []),
                                  "品质轮廓与其他线索冲突，暂停自动付款"], bid_cap=0)
            if self.skill.rejected:
                cats = "、".join(sorted(self.skill.rejected))
                result = dict(result, warnings=[*result.get("warnings", []),
                              f"{cats} 全品类证据冲突，已解除完整性约束，暂停自动付款"], bid_cap=0)
            self.state, self.result = state, result
            self.rejected_cats = frozenset(self.skill.rejected)
        self.stage = stage
        self.status = (f"{stage} · 第 {self.turn} 轮 · 估价 {self.result['median']:,.0f} "
                       f"· 出价上限 {self.result['bid_cap']:,.0f}")
        if self.result.get("warnings"):
            self.status += " · " + " / ".join(self.result["warnings"])
        if state["complete_cats"]:
            self.status += " · 整类已核实 " + "、".join(state["complete_cats"])
        extra = metadata(frame)
        # Re-read volatile controls for safety, but don't create a snapshot per
        # second. A changed offer, bid, quota, item, stat or receipt still counts.
        token = json.dumps([state, self.fingerprint(extra), self.result.get("warnings", [])],
                           sort_keys=True, ensure_ascii=False)
        if token not in self.logged:
            self.logged.add(token)
            self.record(self.match_id, state, self.result, source="screen", event="snapshot", **extra)
        if self.items or self.known or groups:
            self.saved = (state, self.result, stage)
        if self.result.get("warnings"):
            return
        if frame.get("spent") is None or not frame.get("wallet"):
            return
        if stage == "最终拍卖" and self.saved and self.saved[2] == stage:
            return self.final_bid(frame)
        if stage not in ("线索购买", "线索拍卖") or (frame.get("shop_seconds") or 0) < 3:
            return
        personal = stage == "线索购买"
        if personal and self.turn == 1 and (frame.get("own_category_banner")
                                            or frame["shop_seconds"] > 24):
            return  # Allow skill animation and the covered upper-left cell to settle.
        if personal and frame.get("can_continue") and any(
                o.get("obtained") or o.get("remaining_purchases") == 0
                for o in frame.get("offers", [])):
            return Action("继续", 1096, 704)
        budget = min(self.clue_budget - max(self.spent, self.reserved), frame["wallet"])
        ranking = {row["id"]: row for row in self.result["ranking"]}
        choices = []
        for o in offers:
            slot, price = o.get("slot"), o.get("cost")
            if slot not in (1, 2, 3) or not 0 < price <= budget or o["id"] not in ranking:
                continue
            if personal and price != self.cost:
                continue
            if not personal and not o.get("bid_enabled"):
                continue
            row = ranking[o["id"]]
            if row.get("redundant"):
                continue
            net = row["score"] + row["cost"] - price
            if net > 0:
                choices.append((net, slot, price, o["id"]))
        if choices:
            _, slot, price, clue = max(choices)
            if personal and not any(o["slot"] == slot and o.get("buy_enabled")
                                    and o.get("remaining_purchases") == 1 for o in offers):
                return
            return Action("购买" if personal else "竞价建议（手动）", 1128,
                          (319, 464, 611)[slot-1], price, slot, clue)

    def final_bid(self, frame):
        f = frame.get("final", {})
        top, price = f.get("highest"), f.get("preview")
        cap = min(self.max_bid, frame["wallet"], self.result["bid_cap"])
        if (not self.saved or top is None or not price or f.get("step") != self.step
                or (f.get("left") or 0) <= 0 or (f.get("seconds") or 0) < 3
                or f.get("leading") is not False or (5, "确认出价") in self.actions):
            return
        if price <= top and top + self.step <= cap and f.get("raise_enabled"):
            if (top-price) % self.step == 0 and len(self.actions) < 24:
                return Action("上调一档", 990, 566, price + self.step)
        if (frame.get("confirm_bid") and top < price <= cap
                and (price == top + self.step or (not top and price == 600000 and self.room == 100000))):
            return Action("确认出价", 1096, 704, price)

    def settle(self, frame):
        actual = frame.get("total")
        if not actual or actual % 50 or not 0 < actual < 100_000_000:
            return
        if self.saved:
            # Expense includes fees. It must never be used as the winning bid.
            state, result, stage = self.saved
            self.record(self.match_id, state, result, actual=actual, bid=None,
                        source="screen", event="settlement", stage=stage,
                        won=frame.get("own_won"), net=frame.get("net"),
                        expense=frame.get("own_expense"))
            self.settled = True
            self.stop(f"结算箱值 {actual:,} · 已配对拍前估价")
        else:
            self.stop(f"结算箱值 {actual:,} · 缺拍前快照，未生成配对数据")
