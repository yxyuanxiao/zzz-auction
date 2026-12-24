"""Pure one-match policy, shared by the screen reader and offline tests."""
from dataclasses import dataclass, field
from functools import partial
import json
import re
from time import monotonic
from typing import Optional
from uuid import uuid4

from auction.boards import CATALOG, consensus
from auction.card_order import order_key, reprice
from auction.bidding import (DEFAULT_LOW_SAMPLE_BID, DEFAULT_FINAL_BID_MODE, DEFAULT_MINIMUM_BID_SECONDS,
                             DEFAULT_FINAL_STOP_SECONDS, DEFAULT_PUBLIC_STOP_SECONDS,
                             DEFAULT_NORMAL_BID, check_normal_bid, normal_policy,
                             check_final_options, final_policy, next_quote,
                             selected_quantile)
from auction.receipts import receipt_issue, verified_bid
from auction.rush import advice as rush_advice
from auction.item_memory import ItemMemory, screen_state
from auction.metadata import LIVE_AGENTS, check_live_agent
from .bid_rejection import ACK_POINT
from .clue_costs import ClueCosts
from .extremes import ExtremeEvidence
from .large_raise import LARGE_RAISE_POINT
from .skill import CATEGORIES, SkillEvidence, partial_cells
from .z_preview import z_preview

AGENT = LIVE_AGENTS[0]
ROOMS = {"新贵场": (50000, 3000, 250000), "富豪场": (100000, 6000, 500000)}
ROUND_STAGES = {"线索购买", "公共线索", "线索拍卖"}
REJECTION_STAGES = {"终拍出价过低", "线索出价过低"}
ADJUSTMENTS = ("上调一档", "上调大档")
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
        item = {k: mark[k] for k in ("x", "y", "w", "h", "q", "cat", "price") if mark.get(k)}
        ref = CATALOG.get(mark.get("id"))
        if ref and all(item.get(k,ref[k])==ref[k] for k in ("w","h","q","cat","price")):
            item["id"] = ref["id"]
        result.append(item)
    return result, max(used, default=0)


def own_final_bid(final, *, include_zero=False):
    """A visible 1P zero is useful for comparison, never a paid bid receipt."""
    seats, bids = final.get("seats"), final.get("bids")
    if not isinstance(seats, (list, tuple)) or not isinstance(bids, (list, tuple)) or len(seats) != len(bids):
        return
    prices = [value for seat, value in zip(seats, bids) if type(seat) is int and seat == 1]
    if len(prices) == 1 and type(prices[0]) is int and prices[0] >= (0 if include_zero else 1):
        return prices[0]


def _available_offers(frame):
    return [o for o in frame.get("offers", [])
            if o.get("id")
            and not any(o.get(k) for k in ("locked", "obtained", "won", "closing"))
            and o.get("who") != 1 and o.get("cost") is not None]


def _positive(row):
    return (not row.get("redundant") and not row.get("reason")
            and type(row.get("score")) is int and row["score"] > 0)


def _choice_order(choice):
    # Mirror auction.information.rank, using slot only for identical offers.
    score, slot, price, clue = choice
    return (*order_key(score, price, clue), slot)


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
        item = {k: o[k] for k in ("slot", "id", "cost", "bid", "remaining_purchases", "purchase_limit",
                                  "buy_enabled", "bid_enabled", "locked", "closing", "quote_verified",
                                  "rival_verified") if k in o}
        offers.append(dict(item, confirmed=bool(bought), leading=own))
    stats = [{k: s[k] for k in ("scope", "kind", "value", "upper") if k in s}
             for s in frame.get("stats", [])]
    f = frame.get("final", {})
    final = {k: f[k] for k in ("highest", "preview", "step", "left", "leading", "seconds",
                                "raise_enabled", "large_raise_enabled", "minimum_enabled")
             if k in f}
    own_bid = own_final_bid(f)
    return dict(stage=stage, offers=offers, confirmed_clues=confirmed, stats=stats,
                spend_read=type(frame.get("spent")) is int, balance_read=type(frame.get("wallet")) is int,
                can_continue=bool(frame.get("can_continue")), confirm_bid=bool(frame.get("confirm_bid")),
                final=final, confirmed_bid=own_bid, shop_seconds=frame.get("shop_seconds"))


@dataclass(frozen=True)
class Action:
    name: str
    x: int
    y: int   # 1280 x 800 reader coordinates, with 40 px letterbox on both sides
    cost: int = 0
    slot: int = 0
    clue: int = 0
    purchase_retry: bool = False
    bid_left: int = 0
    bid_before: Optional[int] = None
    # Only for rechecking the click and receipt. May equal the live balance.
    bid_limit: Optional[int] = field(default=None, repr=False)

    @property
    def automatable(self):
        return self.name in ("购买", "继续", "确认出价", "选择角色", "确定角色", *ADJUSTMENTS,
                             "最低出价", "关闭撞价提示",
                             "选择场次", "打开角色选择", "开始匹配", "准备", "线索竞价",
                             "跳过结算动画", "结算下一步", "全部转币", "确认转币", "领取硬币", "返回大厅")

    @property
    def key(self):
        if self.name == "线索竞价":
            return self.name, self.slot, self.cost
        if self.name == "购买" and self.purchase_retry:
            return self.name, "补购"
        if self.name in ADJUSTMENTS:
            return "上调一档", self.cost
        return (self.name, self.cost) if self.name in ("确认出价", "最低出价") else self.name


class Match:
    """Accept only repeated observations. The caller explicitly acknowledges clicks."""

    def __init__(self, predict, record, room="新贵场", max_bid=0, clue_budget=12000,
                 *, agent=AGENT, auto_match=False, public_bid_cap=0, low_sample_bid=DEFAULT_LOW_SAMPLE_BID,
                 normal_bid=DEFAULT_NORMAL_BID,
                 play=False, final_bid_mode=DEFAULT_FINAL_BID_MODE,
                 minimum_bid_seconds=DEFAULT_MINIMUM_BID_SECONDS,
                 final_stop_seconds=DEFAULT_FINAL_STOP_SECONDS,
                 public_stop_seconds=DEFAULT_PUBLIC_STOP_SECONDS, beta=None, refresh_snapshot=None):
        check_live_agent(agent)
        self.agent = agent
        check_final_options(final_bid_mode, minimum_bid_seconds, final_stop_seconds)
        check_normal_bid(normal_bid)
        self.normal_bid = normal_bid
        self.final_stop_seconds = final_stop_seconds
        self.final_bid_mode, self.minimum_bid_seconds = final_bid_mode, minimum_bid_seconds
        self.beta = beta
        self.predict = partial(predict, beta=beta) if beta is not None else predict
        self._screen_predict = predict
        self._screen_input = self._screen_result = None
        self._failed_context = None
        self.writer = record
        self.room_name, self.auto_match = room, auto_match
        self.room, self.cost, self.step = ROOMS[room]
        self.max_bid, self.clue_budget = max_bid, clue_budget
        self.low_sample_bid = low_sample_bid
        self.play = play
        self.confirmed_bids = set()
        self.rush_limit = max_bid if play else None
        self.rush = self.rush_closed = self.last_rush_button = None
        self.last_clue_round = None
        self.last_submission = self.dismissed_submission = None
        self.submitted_at = None
        self.public_submitted_at = None
        self.bid_lock = ""
        self.collision_after = None
        self.public = None
        if public_bid_cap:
            from .public_bids import PublicBids
            self.public = PublicBids(public_bid_cap, self.room, stop_seconds=public_stop_seconds)
        self.actual = self.won = None
        self.match_id = "screen-" + uuid4().hex
        self.done = self.settled = self.started = self.role_ok = self.room_ok = False
        self.last_key = self.state = self.result = self.saved = None
        self.last_board = None
        self.board_retries = 0
        self.turn = self.spent = 0
        self.costs = ClueCosts(self.room, self.cost)
        self._clue_status = self.decision_note = ""
        self.known = {}
        self.group_facts = {}
        self.revealed_ids = set()
        self.category_reveals = {}
        self.items = []
        self.partial = []
        self.memory = ItemMemory()
        self.skill = SkillEvidence()
        self.extremes = ExtremeEvidence()
        self.rejected_cats = frozenset()
        self.actions = set()
        # Lobby actions stay in actions for the foreground safety check.
        # A queue attempt, unlike a played game, can end before round one.
        self.queue_phase = "idle"
        self.match_requests = 0
        self.logged = set()
        self._last_snapshot_token = None
        self.snapshot_ready = False
        self._refresh_snapshot = refresh_snapshot
        self.stage = None
        self.status = "等待拍卖大厅" if auto_match else "等待识别 1P 角色和场次"

    def record(self, *args, **kwargs):
        try:
            self.writer(*args, **kwargs)
        except MemoryError as exc:
            raise RuntimeError("内存不足，无法写入对局，已停止") from exc
        except ValueError as exc:
            # Writer errors are fatal and must not be treated as an invalid
            # board frame that could be skipped while play continues.
            raise RuntimeError("本地记录校验失败，已停止") from exc

    @property
    def reserved(self):
        return len(self.costs.attempted)*self.cost

    def acknowledge(self, action):
        self.actions.add((self.turn, action.key))
        if action.name == "跳过结算动画":
            self.status = "已尝试跳过揭晓，等待分红和箱值稳定"
            return  # A receipt animation is never a pre-auction event.
        if action.name == "开始匹配":
            self.queue_phase = "requested"
            self.match_requests += 1
        elif action.name == "准备":
            self.queue_phase = "prepared"
        if self.state is None or self.result is None:
            return  # Lobby attempts have no auction state or training sample.
        attempt = dict(event="action", stage=self.stage, action=action.name, source="screen")
        if action.name == "购买":
            self.costs.acknowledge_purchase(self.turn, action.slot, action.clue)
            attempt.update(selected_clue=action.clue, selected_cost=action.cost, slot=action.slot)
            if action.purchase_retry:
                attempt["purchase_retry"] = True
        elif action.name == "线索竞价":
            self.public.acknowledge(self.turn,action.slot,action.clue,action.cost)
            self.public_submitted_at = monotonic()
            attempt.update(selected_clue=action.clue, selected_cost=action.cost, slot=action.slot)
        elif action.name in ("确认出价", "最低出价"):
            self.last_submission = action
            # A new top price can appear before the 1P row and counter refresh.
            self.submitted_at = monotonic()
            self.collision_after = self.submitted_at + 1.5
            attempt["bid_left_before"] = action.bid_left
            if action.name == "最低出价":
                # The server sets this price at click time. Only the subsequent
                # 1P reading can establish the amount actually registered.
                attempt["expected_bid"] = action.cost
            else:
                attempt["submitted_bid"] = action.cost
        elif action.name == "关闭撞价提示" and self.turn in range(1, 5):
            slot, clue, price = self.public.attempts[self.turn]
            self.public.reject_pending(self.turn)
            self.public_submitted_at = None
            attempt.update(stage="线索出价过低", rejected_bid=price, slot=slot, selected_clue=clue)
            self.status = "已尝试关闭线索撞价提示，等待重新核价"
        elif action.name == "关闭撞价提示":
            self.dismissed_submission = self.last_submission
            attempt["stage"] = "终拍出价过低"
            field = "expected_bid" if self.last_submission.name == "最低出价" else "rejected_bid"
            attempt[field] = self.last_submission.cost
            # The game can reset the preview on rejection. Only re-arm the
            # free adjustment buttons, never a previously submitted price.
            self.actions = {a for a in self.actions if not (
                a[0] == 5 and isinstance(a[1], tuple) and a[1][0] == "上调一档")}
            self.status = "已尝试关闭撞价提示，等待重新核实终拍价格和次数"
        elif action.name in ADJUSTMENTS:
            attempt.update(next_preview=action.cost)
        self.record(self.match_id, self.state, self.result, **attempt)

    def stop(self, reason):
        self.status, self.done = reason, True

    @staticmethod
    def fingerprint(frame):
        if (frame.get("stage") == "结算" and frame.get("reveal_pending") is True
                and not frame.get("final_ready")):
            # The reveal itself changes the running total. Any completed
            # invoice or missing animation evidence cancels the skip.
            return {"stage": "结算", "reveal_pending": True, "final_ready": False}
        # Timer is allowed to advance. A changed price, wallet, slot, board,
        # settlement number or button state invalidates the candidate action.
        # Verify the two receipt grids separately. Animation in the warehouse
        # must not prevent pairing an otherwise stable, confirmed amount.
        # Check the advisory-only button independently. Its animation must
        # not invalidate an unrelated purchase or change the click policy.
        ignored = ("shop_seconds", "final", "settlement_board", "_board_png", "rush_available")
        key = {k: v for k, v in frame.items() if k not in ignored} | {
            "final": {k: v for k, v in frame.get("final", {}).items() if k != "seconds"}}
        # Opponent portraits animate independently of our own seat.
        if key.get("roles"):
            key["roles"] = key["roles"][:1]
        return key

    def _room_signal(self, frame):
        stage, turn = frame["stage"], frame.get("turn")
        if stage == "最终拍卖":
            step = frame.get("final", {}).get("step")
            return ("终拍步长", step, self.step) if step else None
        if stage == "线索购买":
            prices = [o["cost"] for o in frame.get("offers", []) if o.get("cost")]
            if len(prices) >= 2 and len(set(prices)) == 1:
                return "个人线索价格", prices[0], self.cost
        # The round 2–4 early-auction fee is the entry fee times remaining rounds.
        if stage in ROUND_STAGES and turn in (2,3,4):
            fee = frame.get("fee")
            if fee in (50_000*(5-turn),100_000*(5-turn)):
                return "抢拍费用", fee, self.room*(5-turn)

    def _verify_identity(self, key):
        """Check each signal twice, independently from changing bids and animations."""
        previous = self.last_key or {}
        role = (key.get("roles") or [""])[0]
        signal = self._room_signal(key)
        same_phase = (previous.get("stage")==key["stage"] and previous.get("turn")==key.get("turn"))
        if same_phase:
            if role and role==(previous.get("roles") or [""])[0]:
                if role!=self.agent:
                    self.stop(f"1P 为{role}，与指定角色不符")
                    return
                self.role_ok = True
            if signal and signal==self._room_signal(previous):
                field, observed, expected = signal
                if observed!=expected:
                    self.stop(f"{field}与所选场次不符")
                    return
                self.room_ok = True
        if self.started:
            return
        person = f"1P {self.agent}已确认" if self.role_ok else ("1P 角色复核中" if role else "未读到 1P 头像")
        venue = self.room_name+"已确认" if self.room_ok else ("场次复核中" if signal else "未读到场次依据")
        waits = []
        if not self.room_ok and not signal:
            waits.append("等待个人线索价格、抢拍费用或终拍步长")
        if key["stage"] in ROUND_STAGES and not key.get("turn"):
            waits.append("未读到回合数")
        elif self.room_ok and self.role_ok and key!=previous:
            waits.append("等待盘面及报价稳定")
        self.status = " · ".join([person,venue,*waits])

    def _lobby(self, frame):
        """Authorize a single match and ready click per verified queue cycle."""
        stage = frame["stage"]
        if self.started:
            self.stop("已返回选场，结束此局")
            return
        self.role_ok = self.room_ok = False  # Re-read the actual player's seat in each game.
        def button(name, point, cost=0):
            if point and (0,name) not in self.actions:
                return Action(name, *point, cost=cost)
        if stage=="角色选择":
            if frame.get("selected")==self.agent:
                self.status = f"已选{self.agent}，等待确认按钮"
                if frame.get("confirm"):
                    return button("确定角色",(876,586))
            else:
                self.status = f"等待{self.agent}头像，请将角色滚动到可见位置"
                return button("选择角色",frame.get("available",{}).get(self.agent))
            return
        if not self.auto_match:
            self.status = "请手动匹配、准备，入局后自动核验"
            return
        venue, selected = frame.get("selected_room"), frame.get("selected")
        if stage == "匹配中":
            # A partially legible ready modal can mask the lobby. Only an
            # actual queue control proves that a new search is in progress.
            if frame.get("queue_active"):
                self.queue_phase = "queued"
            self.status = "等待匹配结果" if self.queue_phase != "prepared" else "已尝试准备，等待进入对局"
            return
        if stage=="匹配成功":
            if (venue and venue!=self.room_name) or (selected and selected!=self.agent):
                self.stop("准备界面的场次或角色不符，已停止")
                return
            if self.queue_phase == "prepared":
                self.status = "已尝试准备，等待进入对局或返回选场"
                return
            self.queue_phase = "invited"
            if venue==self.room_name and selected==self.agent:
                self.status = "匹配成功，等待核验准备按钮"
                if frame.get("ready_button"):
                    return Action("准备", *frame["ready_button"])
                return
            self.status = "等待确认准备弹窗的 1P 头像和场次"
            return
        if self.queue_phase == "requested":
            # The original button may remain visible until the server replies.
            self.status = "已尝试匹配，等待匹配结果"
            return
        if self.queue_phase != "idle":
            # A refusal can return us to the venue picker before anyone
            # enters the auction. Keep the original target and the same game.
            if (stage != "选场" or venue != self.room_name or selected != self.agent
                    or not frame.get("room_buttons", {}).get(self.room_name)
                    or not frame.get("match_button")):
                self.status = f"等待重新核实选场、{self.agent}、入场费和匹配按钮"
                return
            self.status = f"匹配未开局，已返回{venue}，重新匹配"
            # Do not rearm the ready button on a preview: the pre-click
            # recheck can still fail or show the previous invitation.
            return Action("开始匹配", *frame["match_button"], cost=self.room)
        if venue!=self.room_name or self.room_name not in frame.get("room_buttons",{}):
            self.status = f"等待核实{self.room_name}已解锁及入场费"
            return button("选择场次",frame.get("room_buttons",{}).get(self.room_name))
        if selected!=self.agent:
            self.status = f"{venue}已确认，等待核实大厅角色{self.agent}"
            return button("打开角色选择",frame.get("role_button"))
        self.status = f"{self.agent} · {venue} · 等待可用的匹配按钮"
        return button("开始匹配",frame.get("match_button"),self.room)

    def _read_bid(self, key):
        f = key.get("final", {})
        return verified_bid(dict(event="snapshot", stage=key.get("stage"),
                                 state=dict(room=self.room, round=5), final=f,
                                 confirmed_bid=own_final_bid(f)))

    def _rejection(self, frame):
        self.status = "出价过低，请按最新价格重新出价"
        if self.turn in range(1, 5):
            pending = self.public.pending if self.public else None
            if (self.play and self.started and self.role_ok and self.room_ok
                    and self.stage == "线索拍卖" and pending and pending[0] == self.turn
                    and self.public_submitted_at is not None
                    and monotonic() - self.public_submitted_at <= 10
                    and frame.get("reject_ack") is True):
                self._note(f"已核实公共线索 {pending[1][0]} 号撞价，关闭后重新核价")
                return Action("关闭撞价提示", *ACK_POINT)
            self.status += " · 请手动核对并关闭提示"
            return
        previous = self.last_submission
        if previous and self.dismissed_submission is previous:
            self.status += " · 已点击确定，若仍显示请手动关闭"
            return
        if (not self.play or not self.started or self.turn != 5 or not self.saved
                or not self.role_ok or not self.room_ok or not previous
                or max(self.confirmed_bids, default=0) >= previous.cost
                or self.collision_after is None or monotonic() - self.submitted_at > 10
                or frame.get("reject_ack") is not True):
            self.status += " · 请手动核对并关闭提示"
            return
        self._note("已核实撞价提示，关闭后重新读价")
        return Action("关闭撞价提示", *ACK_POINT)

    def observe(self, frame):
        self.snapshot_ready = False
        self.decision_note = ""
        self.rush = None
        if self.done:
            return
        if frame.get("opening_only"):
            self.last_key = None
            return
        stage = frame.get("stage")
        if stage == "抢拍公示":
            self.rush_closed = "notice"
        previous_button, self.last_rush_button = self.last_rush_button, frame.get("rush_available")
        key = self.fingerprint(frame)
        if stage in ROUND_STAGES | {"最终拍卖","线索记录","表格","查看盘面"}:
            self._verify_identity(key)
            if self.done:
                return
        if stage == "最终拍卖" and self.role_ok and self.room_ok:
            # Other bidders can move while the 1P row stays the same. Keep
            # this independent two-read receipt for history only.
            price = self._read_bid(key)
            if price and price == self._read_bid(self.last_key or {}):
                self.confirmed_bids.add(price)
                previous = self.last_submission
                if (previous and previous.name == "最低出价" and previous.bid_limit is not None
                        and price > previous.bid_limit):
                    self.bid_lock = f"1P 报价 {price:,} 超出点击前上限，本局停止自动跟价"
        if key != self.last_key:
            self.last_key = key
            self.last_board = frame.get("settlement_board") if stage=="结算" else None
            self.board_retries = 0
            if stage == "结算":
                self.status = "等待结算揭晓、分红和箱值稳定"
            elif stage in REJECTION_STAGES:
                self.status = "正在复核出价过低提示"
            return
        if stage in REJECTION_STAGES:
            return self._rejection(frame)
        if not stage and self.last_submission and self.collision_after is not None:
            self.status = "等待终拍画面恢复，若有未识别的弹窗请手动核对"
            return
        if stage == "结算":
            if frame.get("final_ready"):
                self.settle(frame)
            elif (self.play and frame.get("reveal_pending") is True and self.started
                  and self.saved and self.role_ok and self.room_ok
                  and (self.turn, "跳过结算动画") not in self.actions):
                # Blank area left of the receipt header, outside the board
                # and all controls. live() rechecks on a third fresh frame.
                return Action("跳过结算动画", 400, 200)
            return
        if stage == "抢拍公示":
            self.status = "有人抢拍，暂停点击，等待核实购买页或终拍画面"
            return
        if stage in ("角色选择", "选场", "匹配中", "匹配成功"):
            return self._lobby(frame)
        if stage not in ROUND_STAGES | {"最终拍卖", "线索记录", "表格"}:
            return
        if not (self.role_ok and self.room_ok):
            return
        if stage in ROUND_STAGES and frame.get("turn") not in (1,2,3,4):
            self.status = f"1P {self.agent}和场次已确认 · 等待回合数"
            return
        if not self.turn and stage in ("线索记录","表格"):
            self.status = "请收起记录或表格，等待读取回合数"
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
        if previous_button is not self.last_rush_button:
            frame["rush_available"] = None
        if stage in ("线索记录", "表格"):
            turn = self.turn
        else:
            turn = 5 if stage == "最终拍卖" else frame.get("turn")
        if not turn or turn not in range(1, 6):
            return
        if turn < self.turn:
            self.stop("回合倒退，停止以免混入下一局")
            return
        previous_turn, self.turn = self.turn, turn
        spent = None if stage in ("线索记录", "表格") else frame.get("spent")
        if spent is not None and (type(spent) is not int or spent < 0):
            self.status = "累计投入读数无效，等待复核"
            return
        if spent is not None and self.costs.screen_total is not None and spent < self.costs.screen_total:
            self.stop("累计投入回退，停止以免混入下一局")
            return
        if stage in ROUND_STAGES or stage == "最终拍卖":
            # A fee can appear in the counter before a notice or disabled
            # button. A jump is only a reason to suppress the hint, never
            # proof of who initiated, nor an extra charge in the ledger.
            if (not self.rush_closed and stage in ROUND_STAGES and turn in (2, 3, 4)
                    and previous_turn == turn and spent is not None
                    and self.costs.screen_total is not None
                    and spent - self.costs.screen_total >= self.room*(5-turn)):
                self.rush_closed = "possible_payment"
            self.costs.observe(frame, turn)
            self.spent = self.costs.total
        try:
            action = self.decide(frame)
            if (self.play and action and (turn, action.key) not in self.actions
                    and action.name in ("购买", "线索竞价", "确认出价", "最低出价")):
                action = self._verify_payment(frame, action)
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

    def _note(self, reason):
        self.decision_note = reason
        self.status += " · " + reason

    def _verify_payment(self, frame, action):
        """Extra context may veto a payment, never independently authorize one."""
        raw = screen_state(self.state)
        if raw is self.state:
            return action
        # Only sample a second time for an otherwise actionable payment.
        # No Beta advice is needed, and the third-frame recheck can reuse it.
        if self._screen_input != raw:
            try:
                result = self._screen_predict(raw)
                result = normal_policy(result, self.normal_bid, self.room, self.spent)
            except ValueError:
                result = None
            self._screen_input, self._screen_result = raw, result
        result = self._screen_result
        if self.turn != 5:
            accepted = {(r["id"], r.get("cost")) for r in (result or {}).get("ranking", [])
                        if _positive(r)}
            if result and not result.get("warnings") and (action.clue, action.cost) in accepted:
                return action
            # A provisional budget fallback or retry message should never
            # advertise a card that failed independent verification.
            self.status, self.decision_note = self._clue_status, ""
        if not result:
            return self._note("当前盘面无法独立核实估价，暂停付款")
        if self.turn == 5:
            result = final_policy(result, self.low_sample_bid)
        if result.get("warnings") and (self.turn != 5 or not selected_quantile(result)):
            return self._note("当前盘面独立估价有警告，暂停付款")
        if self.turn == 5:
            cap = result["bid_cap"]
            if cap < min(self.max_bid, self.result["bid_cap"]):
                self._note(f"按当前盘面复核，自动出价最多 {cap:,}")
                # Recheck the four-tick reserve as well as the fixed price.
                return self.final_bid(frame, screen_cap=cap)
            return action

        # Use the augmented order, with the unaugmented board as an independent
        # veto for each exact quote. A retry can only target the original card.
        if action.purchase_retry:
            return self._note("原卡未通过当前盘面复核，不补购或换卡")
        common = [r for r in self.result["ranking"]
                  if _positive(r) and (r["id"], r.get("cost")) in accepted]
        if not common:
            return self._note("当前盘面未独立确认正分非重复线索，暂停付款")
        # Reuse only the offer checks. Never reprocess a frame, record a
        # second snapshot or bypass the public auction's previous-bid lock.
        other = self._clue_action(frame, _available_offers(frame), dict(self.result, ranking=common))
        if other and (other.clue, other.cost) in accepted:
            self._note(f"{action.slot} 号未通过当前盘面复核，改选两次均为正分的 {other.slot} 号")
            return other

    def _estimate(self, state):
        if state.get("item_memory") or state.get("likely_complete_cats"):
            try:
                return self.predict(dict(state))
            except ValueError:
                # Retry the direct readings before questioning any confirmed
                # skill, grade or maximum card. Do not keep retrying bad joins.
                self._failed_context = dict(state)
                self.memory.reject(state.pop("item_memory", []))
                state["items"] = self.items
                state.pop("likely_complete_cats", None)
        try:
            return self.predict(state)
        except ValueError:
            if not state.get("extremes"):
                raise
            # The link to a changed rectangle is less certain than observed
            # facts. Disable it only if removing just that inference succeeds.
            result = self.predict({k:v for k,v in state.items() if k != "extremes"})
            state.pop("extremes")
            self.extremes.rejected = True
            return result

    def decide(self, frame):
        stage = frame["stage"]
        if self.public is not None:
            self.public.observe(frame,self.turn)
        # Only the double-checked receipts, never the list of cards on sale.
        self.revealed_ids.update(frame.get("revealed_ids", ()))
        for category,fields in frame.get("category_reveals",{}).items():
            if category in CATEGORIES:
                self.category_reveals.setdefault(category,set()).update(fields)
        complete_grades = []
        fresh = False
        if frame.get("marks") and stage not in ("表格", "线索记录"):
            items, bound = board(frame["marks"])
            if items and len(items) >= len(self.items):
                self.items = items
                fresh = True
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
        likely = self.skill.soft_categories(frame, self.turn, self.items, self.partial, fresh, complete)
        offers = _available_offers(frame)
        state = {"room": self.room, "agent": self.agent, "round": self.turn,
                 "items": self.items, "known": self.known.copy(), "spent": self.spent,
                 "complete_cats": complete, "partial": self.partial,
                 "costs": {str(o["id"]): o["cost"] for o in offers},
                 "options": list(dict.fromkeys(o["id"] for o in offers))}
        extremes = self.extremes.observe(frame, self.turn, self.items, self.partial, fresh)
        if extremes:
            state["extremes"] = extremes
        if (self.state or {}).get("z_preview") or z_preview(frame):
            state["z_preview"] = True
        groups = {scope: values.copy() for scope, values in self.group_facts.items() if values}
        if groups:
            state["group_facts"] = groups
        if self.revealed_ids:
            state["revealed_ids"] = sorted(self.revealed_ids)
        if self.category_reveals:
            state["category_reveals"] = {k:sorted(v) for k,v in self.category_reveals.items()}
        drawn = self.skill.confirmed_draws(self.turn)
        if drawn:
            state["skill_categories"] = drawn
        counts = {k:n for k,n in self.skill.counts.items() if k not in self.skill.rejected}
        if counts:
            state["category_counts"] = counts
        if complete_grades:
            state["complete_grades"] = complete_grades
        # All change detection and hard evidence above use only raw marks.
        # Never use a cached board or a click recheck as another source.
        readable = fresh and frame.get("unobscured", True) and not frame.get("own_category_banner")
        if readable or stage in ("表格", "线索记录"):
            state = self.memory.apply(state)
        if likely:
            added = {m.get("cat") for m in state.get("item_memory", ())}
            likely = [cat for cat in likely if cat not in added]
            if likely:
                state["likely_complete_cats"] = likely
        if state == self._failed_context:
            state = screen_state(state)
        if (stage == self.stage == "线索拍卖" and state != self.state
                and self.rejected_cats == self.skill.rejected and not self.extremes.rejected):
            # This branch is reached only after the normal whole-frame check.
            # Price-only changes do not affect the posterior or information gain.
            updated = reprice(self.state, self.result, state)
            if updated is not None:
                self.state, self.result = state, updated
        if (state != self.state or self.result is None
                or self.rejected_cats != self.skill.rejected):
            try:
                result = self._estimate(state)
            except ValueError:
                if not complete and not complete_grades:
                    raise
                # An inferred complete category is weaker evidence than a
                # price or count. Re-try without the lock, never drop a clue.
                for cat in complete:
                    self.skill.reject(cat)
                state.pop("skill_categories", None)
                state["complete_cats"] = []
                state.pop("complete_grades",None)
                result = self._estimate(state)
                if complete_grades:
                    result = dict(result, warnings=[*result.get("warnings", []),
                                  "品质轮廓与其他线索冲突，暂停自动付款"], bid_cap=0)
            if self.extremes.rejected:
                result = dict(result, warnings=[*result.get("warnings", []),
                              "极值卡与其他线索无法共同验证，已解除定位约束，暂停自动付款"], bid_cap=0)
            if self.skill.rejected:
                cats = "、".join(sorted(self.skill.rejected))
                result = dict(result, warnings=[*result.get("warnings", []),
                              f"{cats} 全品类证据冲突，已解除完整性约束，暂停自动付款"], bid_cap=0)
            self.state, self.result = state, normal_policy(result, self.normal_bid, self.room, self.spent)
            self.rejected_cats = frozenset(self.skill.rejected)
        if readable:
            self.memory.observe(self.items, self.turn, stage)
        # A table view can reuse the same cached estimate as the auction.
        # Re-apply the stage gate on every observation without resampling.
        is_final = stage == "最终拍卖" and self.turn == 5
        self.result = final_policy(self.result, self.low_sample_bid if is_final else "pause")
        quantile = selected_quantile(self.result) if is_final else None
        self.stage = stage
        self.status = (f"{stage} · 第 {self.turn} 轮 · 估价 {self.result['median']:,.0f} "
                       f"· 出价上限 {self.result['bid_cap']:,.0f}")
        if self.result.get("warnings"):
            self.status += " · " + " / ".join(self.result["warnings"])
        if quantile:
            self.status += f" · 低样本终拍采用 {quantile}"
        elif is_final and not self.result.get("warnings"):
            self.status += f" · 常规终拍采用 {self.normal_bid.upper()}"
        if self.public and self.public.warning:
            self.status += " · " + self.public.warning
        if state["complete_cats"]:
            self.status += " · 整类已核实 " + "、".join(state["complete_cats"])
        if state.get("item_memory"):
            self.status += f" · 复用本局 {len(state['item_memory'])} 件藏品的已读属性"
        extra = metadata(frame)
        extra["confirmed_bid"] = self._read_bid(frame) if is_final else None
        if stage in ROUND_STAGES:
            self.last_clue_round = self.turn
        if self.rush_closed:
            extra["rush_closed"] = self.rush_closed
        if self.beta is not None and self.result.get("beta"):
            # The same board can have new rival bids or a different P50
            # fallback threshold. Refresh only the advisory side of the row.
            self.result = dict(self.result, beta=self.beta.refresh(
                state, self.result, self.result["beta"], dict(extra, last_round=self.last_clue_round)))
        self.rush = rush_advice(state, self.result, frame, limit=self.rush_limit,
                                closed=self.rush_closed)
        if self.rush:
            extra["rush"] = self.rush
        # Re-read volatile controls for safety, but don't create a snapshot per
        # second. A changed offer, bid, quota, item, stat or receipt still counts.
        token = json.dumps([state, self.fingerprint(extra), self.result.get("warnings", [])],
                           sort_keys=True, ensure_ascii=False)
        # Panel-only context. Keep it out of the payment and deduplication keys.
        if is_final and self.last_clue_round in (2, 3, 4):
            extra["last_clue_round"] = self.last_clue_round
        if token != self._last_snapshot_token:
            # A previous quote or stage can return. Keep the archive unique
            # while restoring the latest verified view on the live panel.
            if token not in self.logged:
                self.logged.add(token)
                self.record(self.match_id, state, self.result, source="screen", event="snapshot", **extra)
            elif self._refresh_snapshot:
                self._refresh_snapshot(self.match_id, state, self.result, **extra)
            self._last_snapshot_token = token
        # The live panel may display this observation even if the archive
        # already contains it. No unverified frame can re-arm a suggestion.
        self.snapshot_ready = True
        if self.items or self.known or groups:
            self.saved = (state, self.result, stage)
        personal = stage == "线索购买"
        if personal and (type(frame.get("shop_seconds")) is not int or frame["shop_seconds"] < 3):
            return self._note("倒计时未核实或不足 3 秒")
        if (personal and self.agent == "叶瞬光" and self.turn in (1, 2, 3)
                and (frame.get("own_category_banner") or frame["shop_seconds"] > 24)):
            return self._note("等待品类揭示结束，倒计时到 24 秒后复核选卡")
        # A confirmed purchase leaves only a free navigation button. A model
        # warning never authorizes skipping an available purchase or paying.
        if personal:
            cards = frame.get("offers", [])
            exhausted = len(cards) == 3 and all(
                o.get("remaining_purchases") == 0 and not o.get("buy_enabled") for o in cards)
            if exhausted and frame.get("can_continue"):
                return Action("继续", 1096, 704)
            if exhausted or self.turn in self.costs.purchased:
                return self._note("个人线索已购，等待核实继续按钮")
        if self.result.get("warnings") and not quantile:
            return
        if stage not in ("线索购买", "线索拍卖", "最终拍卖"):
            return
        if type(frame.get("wallet")) is not int or frame["wallet"] <= 0:
            return self._note("余额未核实或不足，暂停付款")
        total = frame.get("spent")
        if stage == "最终拍卖" and self.saved and self.saved[2] == stage:
            if total is None or total < self.costs.receipts:
                return self._note("终拍等待核实累计投入")
            return self.final_bid(frame)
        if stage not in ("线索购买", "线索拍卖"):
            return
        self._clue_status = self.status
        return self._clue_action(frame, offers, self.result)

    def _clue_action(self, frame, offers, result):
        personal = frame["stage"] == "线索购买"
        total = frame.get("spent")
        if not personal and self.public is not None:
            if total is None:
                if self.costs.screen_total is None or not self.costs.receipts:
                    return self._note("累计投入未读到，等待核实线索回执")
                self._note("累计投入未读到，按已核实回执、单张上限和当前余额核验")
            choice = self.public.choose(frame,result,self.turn, receipts=self.costs.receipts)
            if self.public.note:
                self._note(self.public.note)
            if choice:
                slot, clue, price = choice
                return Action("线索竞价",1128,(319,464,611)[slot-1],price,slot,clue)
            if not self.public.warning and not self.public.note:
                if any(o.get("who")==1 for o in frame.get("offers",[])):
                    self._note("本轮已领先或拍得，停止加价")
                elif not any(o.get("quote_verified") for o in frame.get("offers",[])):
                    self._note("等待核实可竞价线索及下一口价格")
                elif not any(_positive(i) for i in result.get("ranking", [])):
                    self._note("公共线索没有正分非重复选项")
                else:
                    self._note(f"暂无符合收益和单张上限 {self.public.cap:,} 的竞价")
            return
        retry = None
        if personal:
            if self.turn in self.costs.attempted:
                retry = self.costs.retry_target(frame["shop_seconds"])
                if not retry:
                    return self._note("本轮已尝试购买，等待确认")
            used = self.costs.personal_used(self.turn, total, retry=bool(retry))
            if used is None:
                return self._note("累计投入未读到，个人购买额度无法核实")
            if total is None:
                self._note("累计投入未读到，按此前每轮均已购买核算个人预算")
            if self.clue_budget-used < self.cost:
                return self._note(f"个人线索预算余 {max(0,self.clue_budget-used):,}，不足 {self.cost:,}")
            if frame["wallet"] < self.cost:
                return self._note("当前余额不足以购买个人线索")
            budget = min(self.clue_budget-used, frame["wallet"])
        else:
            budget = frame["wallet"]  # manual public suggestion only
        ranking = {row["id"]: row for row in result["ranking"]}
        choices = []
        enabled = []
        for o in offers:
            slot, price = o.get("slot"), o.get("cost")
            if (slot not in (1, 2, 3) or type(price) is not int or not 0 < price <= budget
                    or o["id"] not in ranking
                    or sum(card.get("id") == o["id"] for card in frame["offers"]) != 1):
                continue
            if personal and price != self.cost:
                continue
            if not personal and (not o.get("bid_enabled") or o.get("quote_verified") is False):
                continue
            row = ranking[o["id"]]
            if not _positive(row) or row.get("cost") != price:
                continue
            choice = (row["score"], slot, price, o["id"])
            choices.append(choice)
            if (personal and o.get("buy_enabled") and o.get("remaining_purchases") == 1
                    and o.get("purchase_limit", 1) == 1):
                enabled.append(choice)
        if choices:
            pick = min(choices, key=_choice_order)
            if retry:
                pick = next((c for c in enabled if (c[1], c[3]) == retry), None)
                if not pick:
                    return self._note("等待核实原卡购买按钮，不切换卡位")
                self._note(f"已复核未扣费且剩余 1 次，补购原 {pick[1]} 号卡，最多重试一次")
            elif personal and pick not in enabled:
                target = pick[1], pick[3]
                if not enabled or not self.costs.alternative_ready(target, frame["shop_seconds"]):
                    return self._note("等待核实购买按钮和剩余次数")
                pick = min(enabled, key=_choice_order)
                self._note(f"{target[0]} 号购买按钮未核实，改选正分的 {pick[1]} 号")
            _, slot, price, clue = pick
            return Action("购买" if personal else "竞价建议（手动）", 1128,
                          (319, 464, 611)[slot-1], price, slot, clue, purchase_retry=bool(retry))
        if personal:
            self._note("没有可购买的正分非重复个人线索")

    def final_bid(self, frame, *, screen_cap=None):
        f = frame.get("final", {})
        top, price = f.get("highest"), f.get("preview")
        left, own = f.get("left"), own_final_bid(f, include_zero=True)
        cap = min(self.max_bid, self.result["bid_cap"])
        if screen_cap is not None:
            cap = min(cap, screen_cap)
        if not self.max_bid:
            return
        if self.bid_lock:
            return self._note(self.bid_lock)
        previous = self.last_submission
        rejected = previous is not None and self.dismissed_submission is previous
        if previous and (f.get("leading") is True
                         or (own is not None and previous.bid_before is not None and own != previous.bid_before)
                         or (type(left) is int and left != previous.bid_left)):
            # A receipt, a manual bid, or an attempt consumed out of order
            # permanently rules out an unchanged, rejected submission.
            self.collision_after = None
        if f.get("leading") is True:
            return self._note("当前已领先，不再加价")
        if left == 0:
            return self._note("终拍出价次数已用完")
        next_price = next_quote(self.room, f)
        collision = ""
        accepted = False
        if previous and not rejected:
            accepted = own == previous.cost
            if previous.name == "最低出价":
                # A competing bid can change the actual automatic price.
                accepted = bool(self._read_bid(frame) and own >= previous.cost)
            accepted = accepted and type(left) is int and left == previous.bid_left - 1
        if previous and not accepted:
            # A rival took our price before the server registered the click.
            # Require the old 1P amount AND unchanged count on a stable frame.
            # Keep the old submission as a floor until a higher click is sent.
            if (self.collision_after is None or (not rejected and monotonic() < self.collision_after)
                    or own is None or own >= previous.cost
                    or (own != previous.bid_before and not (rejected and previous.bid_before is None))
                    or type(left) is not int or left != previous.bid_left or (own == 0) != (left == 5)
                    or f.get("leading") is not False or next_price is None or top < previous.cost
                    or (not rejected and previous.name != "最低出价"
                        and (type(price) is not int or price < previous.cost))):
                return self._note(f"等待核实本人报价 {previous.cost:,} 和剩余次数，不重复提交")
            collision = f"终拍撞价，{previous.cost:,} 未生效，剩余 {left} 次 · "
        if own and (type(top) is not int or top <= own):
            return self._note("尚未核实被反超，不跟价")
        if next_price is not None:
            if next_price > cap:
                return self._note(collision + f"下一档 {next_price:,} 超出可用上限 {cap:,}，不跟价")
            if next_price > frame["wallet"]:
                return self._note(collision + "余额不足以支付下一档，不跟价")
        seconds = f.get("seconds")
        if (not self.saved or next_price is None
                or type(left) is not int or not 1 <= left <= 5
                or type(seconds) is not int
                or f.get("leading") is not False):
            return self._note(collision + "等待核实终拍报价、剩余次数和倒计时")
        if seconds < self.final_stop_seconds:
            return self._note(collision + f"剩余 {seconds} 秒，少于 {self.final_stop_seconds} 秒，暂停终拍")
        waiting = ""
        if self.final_bid_mode == "minimum":
            if seconds > self.minimum_bid_seconds:
                waiting = f"当前最低出价 {next_price:,}，等到剩余 {self.minimum_bid_seconds} 秒"
            if (own is None or (own == 0) != (left == 5)
                    or (own and not self._read_bid(frame))):
                return self._note(collision + "等待核实 1P 报价和剩余次数")
            # The dynamic button submits directly at server time. Leave
            # one large raise (4 ticks in both paid rooms) of headroom.
            # A fixed opening bid also avoids racing a large first jump.
            limit = min(cap, frame["wallet"])
            if top and next_price + 4 * self.step <= limit:
                if waiting:
                    return self._note(collision + waiting)
                if f.get("minimum_enabled") is not True:
                    return self._note(collision + "等待核实最低出价按钮")
                self._note(collision + f"最低出价预计 {next_price:,}，以 1P 回执为准")
                return Action("最低出价", 880, 706, next_price, bid_left=left,
                              bid_before=own, bid_limit=limit)
            collision += "接近上限，改用固定金额 · " if top else "起拍按固定金额 · "
        if waiting and (type(price) is not int or price > top):
            return self._note(collision + waiting)
        # Direct submission can leave a fixed preview below our 1P amount.
        # Only free adjustments are possible until it reaches the new tick.
        if (type(price) is not int or price <= 0
                or (own and price < own and self.final_bid_mode != "minimum" and not rejected)):
            return self._note(collision + "等待核实终拍预览价")
        if price <= top:
            if (top-price) % self.step:
                return self._note(collision + "等待核实终拍加价按钮和预览档位")
            # Only this preview tick matters. Public auctions and early
            # purchases cannot use up a counter for moving the preview.
            jump = f.get("large_raise_enabled") is True and price + 4*self.step <= next_price
            if not jump and f.get("raise_enabled") is not True:
                return self._note(collision + "等待核实终拍加价按钮和预览档位")
            target = price + self.step * (4 if jump else 1)
            if (5, ("上调一档", target)) in self.actions:
                return self._note(collision + f"已点加价，等待预览更新到 {target:,}")
            if waiting:
                self._note(collision + waiting + "再提交，先调整预览")
            elif collision:
                self._note(collision + f"按最新最高价跟至 {next_price:,}")
            if jump:
                return Action("上调大档", *LARGE_RAISE_POINT, target)
            return Action("上调一档", 990, 566, target)
        if frame.get("confirm_bid") is True and price == next_price:
            if collision:
                self._note(collision + f"复核新报价 {price:,}")
            return Action("确认出价", 1096, 704, price, bid_left=left, bid_before=own)
        return self._note(collision + "等候下一档预览价和出价按钮通过复核")

    def settle(self, frame):
        actual = frame.get("total")
        if type(actual) is not int or actual % 50 or not 0 < actual < 100_000_000:
            return
        if self.saved:
            # Expense includes fees. It must never be used as the winning bid.
            state, result, stage = self.saved
            extra, note = {}, ""
            if "settlement_board" in frame or self.last_board is not None:
                layout = consensus(self.last_board, frame.get("settlement_board"), screen_state(state), actual)
                cause = receipt_issue(dict(source="screen", event="settlement", state=state,
                                           won=frame.get("own_won"), net=frame.get("net"),
                                           expense=frame.get("own_expense"), settlement_board=layout))
                moving = any(issue in layout["issues"] for issue in
                             ("两帧物品边界不一致", "结算动画过亮，无法确认棋盘底色",
                              "未读到揭晓后的棋盘", "两帧没有一致的物品轮廓"))
                if cause or (moving and self.board_retries < 2):
                    self.board_retries += 1
                    self.last_board = frame.get("settlement_board")
                    self.status = cause or "等待结算棋盘稳定"
                    return
                extra = dict(settlement_board=layout, _board_png=frame.get("_board_png"))
                if layout["status"]=="complete":
                    note = (f" · 结算棋盘 {len(layout['items'])} 件 {layout['occupied_cells']} 格"
                            f" · 识别出 {layout['identified']} 件物品名称")
                else:
                    note = f" · 结算棋盘未核实，保留箱值（{layout['issues'][0]}）"
            prices = sorted(self.confirmed_bids)
            if type(frame.get("winner_cost")) is int:
                extra["winner_cost"] = frame["winner_cost"]
            self.record(self.match_id, state, result, actual=actual, bid=None,
                        confirmed_bid=prices[-1] if prices else None, confirmed_bids=prices,
                        source="screen", event="settlement", stage=stage,
                        won=frame.get("own_won"), net=frame.get("net"),
                        expense=frame.get("own_expense"), **extra)
            self.settled = True
            self.actual, self.won = actual, frame.get("own_won")
            if prices:
                note += f" · 本人最高确认出价 {prices[-1]:,}"
            self.stop(f"结算箱值 {actual:,} · 已配对拍前估价" + note)
        else:
            self.stop(f"结算箱值 {actual:,} · 缺拍前快照，未生成配对数据")
