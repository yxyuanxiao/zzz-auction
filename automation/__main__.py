"""Read a bound game window or operate only on a verified foreground game."""
import argparse
from itertools import count
from functools import partial
import json
import sys
import time
from pathlib import Path

from auction import predict as math_predict
from auction.bidding import (DEFAULT_LOW_SAMPLE_BID, LOW_SAMPLE_BIDS, selected_quantile,
                             DEFAULT_NORMAL_BID, NORMAL_BIDS, check_normal_bid,
                             DEFAULT_FINAL_BID_MODE, DEFAULT_MINIMUM_BID_SECONDS,
                             DEFAULT_FINAL_STOP_SECONDS, FINAL_BID_MODES, check_final_options,
                             DEFAULT_PUBLIC_STOP_SECONDS, check_public_stop)
from .desktop import ForegroundChange, window_change
from .opening import OpeningPreview
from .preload import LiveModels
from .public_preview import PublicPreview
from .session import AGENT, ADJUSTMENTS, REJECTION_STAGES, Action, Match, ROOMS
from auction.beta import Beta, summary as beta_summary
from auction.metadata import LIVE_AGENTS, check_live_agent
from .vision import ScreenReader

NO_RECORD_NOTE = "不读写对局记录，仍可读取已有的本机模型和校准汇总"


def _log(monitor, message):
    """Use the panel's own event channel without redirecting process stdout."""
    if monitor and monitor.emit:
        monitor.emit("log", message)
    elif sys.stdout is not None:
        print(message, flush=True)


def _payment_reason(warnings):
    """Keep raw warnings, potentially derived from OCR, out of diagnostics."""
    labels = ("有效样本不足", "采样未找到可验证的整盘组合", "品质轮廓与其他线索冲突", "全品类证据冲突")
    return " / ".join(label for label in labels if any(label in w for w in warnings)) or "估价警告"


def _action_text(action, result=None):
    text = "补购" if action.purchase_retry else action.name
    if action.slot:
        text += f" {action.slot} 号（{action.clue}）"
        if result:
            choice = next((row for row in result.get("ranking", [])
                           if row.get("id") == action.clue), {})
            if choice.get("text"):
                text += " " + choice["text"]
    if action.cost:
        text += (" 预计" if action.name == "最低出价" else "") + f" {action.cost:,} 币"
    return text


def describe(match, action):
    text = match.status
    if match.result and not match.done:
        if match.result.get("beta"):
            text += " · " + beta_summary(match.result["beta"])
        if match.rush:
            from auction.rush import VERDICTS
            hint = match.rush
            text += f" · AI 抢拍 {VERDICTS[hint['decision']]} · {hint['reason']}"
            if hint.get("fee"):
                text += f" · 抢拍费 {hint['fee']:,}"
            if "delta" in hint:
                text += f" · 抢后上限 {hint['cap']:,} · 相对等待估算 {hint['delta']:+,}"
            if "rush_dividend" in hint:
                text += (f" · 预计分红 抢 {hint['rush_dividend']:,} / 等 {hint['wait_dividend']:,}"
                         f" · 抢后靠分红回本 {hint['recovery_rate']:.0%}（对手报到 {hint['break_even_bid']:,}）")
        repeated = [f"{r['id']} {r.get('reason') or '已知'}" for r in match.result.get('ranking',[])
                    if r.get('redundant')]
        if repeated:
            text += " · 跳过重复 " + "、".join(repeated)
    if action:
        text += " · " + _action_text(action, match.result)
    return text


def offline(paths, reader, match):
    from PIL import Image
    from .check_replays import frames

    def inspect(image, label):
        if image.size == (1922, 1112):  # border in LLsetnow's reference captures
            image = image.crop((1, 31, 1921, 1111))
        # Static captures can test recognition and recommendations only,
        # not timing. A receipt takes four reads including our stability check.
        frame = reader.read(image)
        if frame.get("stage") == "结算":
            reader.read(image)
            frame = reader.read(image)
        match.observe(frame)
        action = match.observe(frame)
        print(label, frame.get("stage", "无法识别"), describe(match, action))
        if match.result and not match.done:
            print(json.dumps({"state": match.state, "ranking": match.result["ranking"]},
                             ensure_ascii=False))

    for path in paths:
        if path.suffix.lower() == ".zip":
            for i, (image, phase, _) in enumerate(frames(path)):
                inspect(image, f"{i} {phase}")
                if match.done:
                    break
        else:
            with Image.open(path) as im:
                inspect(im, str(path))
        if match.done:
            break


def _recover_startup(desk, window, current, reader, match, play, monitor):
    """Discard pending input. Never carry an observed game or a click across a focus change."""
    reason, recoverable = window_change(desk, window, current)
    if not (play and recoverable) or match.started or match.actions:
        match.stop(reason+"，已退出")
        return

    def report(message):
        _log(monitor, message)
        if monitor:
            monitor.trace('前台校验', message)
            monitor.update(message)

    waiting = reason+"，暂停操作，请在 30 秒内切回原游戏窗口并保持稳定，F8 停止"
    report(waiting)
    reader.reset_match()
    match.last_key = match.last_board = None
    match.role_ok = match.room_ok = False
    match.status = "重新核验 1P 角色和场次"
    start = time.monotonic()
    heartbeat = start+2
    previous = current
    while not desk.abort.wait(.25):
        now = time.monotonic()
        if now-start >= 30:
            match.stop(reason+"，等待原游戏前台稳定超过 30 秒，已退出")
            return
        if monitor and now >= heartbeat:
            monitor.update(waiting)
            heartbeat = now+2
        current = desk.foreground()
        if current and current == previous:
            # Two stable foreground checks only release the pause. Match.observe
            # still requires two new frames, then a third before any click.
            report("原游戏前台已稳定，重新核验角色和场次")
            return current
        if current != window:
            detail, recoverable = window_change(desk, window, current)
            if not recoverable:
                match.stop(detail+"，已退出")
                return
        previous = current
    match.stop("F8 已停止")


def live(reader, match, play, *, desk=None, window=None, binding=None, monitor=None, continuous=False):
    from .desktop import Desktop
    if desk is None:
        desk = Desktop()
    if play and binding is not None:
        raise ValueError('自动操作必须使用前台校验')
    previous = None
    last_rush, last_ready, last_preview = None, False, None
    preview = PublicPreview()
    opening, last_opening, cards_seen = OpeningPreview(), "", 0.
    def show_live(ready=False, frame=None):
        # A changed price can invalidate the last suggestion without a new
        # stage or an archive row. Tell the UI as soon as it needs a recheck.
        nonlocal last_rush, last_ready, last_preview, last_opening, cards_seen
        if not monitor or not monitor.emit:
            return
        if ready != last_ready:
            monitor.emit("ready", ready)
            last_ready = ready
            if not ready:
                last_preview = None
        data = match.rush if ready else None
        if data != last_rush:
            monitor.emit("rush", data)
            last_rush = data
        # A price can change again while the whole screen is still unready.
        # Keep publishing per-card observations independently of that flag.
        cards = preview.observe(match, frame, ready)
        if cards != last_preview:
            monitor.emit("public_preview", cards)
            last_preview = cards
        order = opening.observe(match, frame, ready)
        if opening.previous or preview.previous:
            cards_seen = time.monotonic()
        if order != last_opening:
            monitor.emit("opening", order)
            last_opening = order

    payment_state = None
    reported = set()
    # Waiting at the lobby must not consume the auction's own time limit.
    waiting = binding is not None and not match.started
    deadline = time.monotonic() + (1800 if waiting else 600)
    # Track a moving final quote promptly. Each preview change still requires
    # two matching observations and an independent pre-click capture.
    poll = .25
    while not match.done and not desk.abort.wait(poll):
        if (not continuous or (play and match.started)) and time.monotonic() > deadline:
            match.stop("30 分钟未进入拍卖，已停止" if waiting else "本局已到 10 分钟时限")
            break
        current = binding.target() if binding else desk.foreground()
        if not current or (window and current != window):
            show_live()
        if window and current != window:
            if binding and not current and binding.reconnect(window):
                reader.reset_match()
                match.last_key = None
                if monitor:
                    monitor.update(binding.note)
                _log(monitor, binding.note)
                continue
            if not binding:
                window = _recover_startup(desk, window, current, reader, match, play, monitor)
                continue
            match.stop(binding.note)
            break
        if not current:
            if monitor:
                monitor.update(binding.note if binding else '等待游戏前台')
            if binding and binding.identity:
                if not continuous:
                    match.stop(binding.note)
                    break
                binding.detach()
            continue
        if play and not window:
            if desk.check_input_access(monitor,current) is False:
                match.stop(desk.note)
                break
            if monitor:
                monitor.trace('已锁定游戏前台')
        window = current
        if (monitor and monitor.emit and not match.started and opening.probes < 2
                and hasattr(reader, "opening_probe")):
            # Never install this shortcut during the independent click recheck.
            reader.opening_probe = partial(opening.probe, match=match)
            try:
                frame = (binding or desk).capture(window,reader)
            finally:
                reader.opening_probe = None
        else:
            frame = (binding or desk).capture(window,reader)
        if isinstance(frame, ForegroundChange):
            show_live()
            window = _recover_startup(desk, window, frame.current, reader, match, play, monitor)
            continue
        if frame is None:
            # The read-only binding may deliver frames only every 160 ms.
            # Ignore brief empty polls, never a loss notification or a new frame.
            gap = binding and not binding.note and (opening.previous or preview.previous)
            if not gap or time.monotonic() - cards_seen > (.35 if preview.previous else .45):
                show_live()
            match.last_rush_button = None
            note = (binding or desk).note
            if note:
                match.last_key = None
                if monitor:
                    monitor.update(note)
                    if play:
                        monitor.trace('暂停读屏', note)
            continue
        if frame.get("opening_only"):
            # Menu-only reads are never a first/second observation for Match.
            match.last_key = None
            poll = .05
            monitor.update("第 1 轮 · 线索购买 · 正在核实盘面")
            show_live(frame=frame)
            continue
        if monitor and play:
            monitor.observe_stage(frame.get('stage'))
        # The foreground capture already blocks for a brand-new frame. Keep
        # the short end-of-auction window for OCR and click rechecks.
        phase = frame.get("stage")
        poll = .25
        if play and (phase in REJECTION_STAGES or phase == "最终拍卖"):
            poll = .015
        elif phase == "线索购买" and frame.get("turn") == 1:
            poll = .05 if not match.snapshot_ready else .12
        elif phase == "线索拍卖" and monitor and monitor.emit:
            poll = .05
        elif phase == "线索拍卖" and play and match.public:
            poll = .06
        action = match.observe(frame)
        restored = match.snapshot_ready and not last_ready
        show_live(match.snapshot_ready, frame)
        if play and monitor and match.decision_note:
            token = (match.turn, match.stage, match.decision_note)
            if token not in reported:
                check = "终拍核验" if match.stage == "最终拍卖" else "线索核验"
                monitor.trace(check if action else "暂不点击",
                              f"第 {match.turn} 轮 · {match.stage} · {match.decision_note}")
                reported.add(token)
        if waiting and match.started:
            waiting = False
            deadline = time.monotonic()+600
        payment_note = ""
        if (play and match.started and match.result and not match.done
                and frame.get("stage") not in ("结算", *REJECTION_STAGES)):
            # A missing frame or a failed estimate cannot clear the pause.
            warnings = match.result.get("warnings")
            quantile = selected_quantile(match.result)
            reason = _payment_reason(warnings) if warnings and not quantile else ""
            payment = (match.turn, reason, quantile) if reason or quantile else None
            effective = match.result.get("effective_samples")
            samples = f" · 有效样本约 {effective}" if type(effective) is int else ""
            if quantile:
                payment_note = f" · 低样本终拍 {quantile}"
            elif reason:
                payment_note = " · 暂停自动付款" + samples
            if payment != payment_state:
                event = "低样本终拍" if quantile else "暂停自动付款" if reason else "恢复付款核验"
                info = f"{quantile} 数学上限 {match.result['bid_cap']:,}" if quantile else reason or "估价警告已解除"
                detail = f"第 {match.turn} 轮 · {match.stage} · {info}" + samples
                if monitor:
                    monitor.trace(event, detail)
                if not reason:
                    _log(monitor, event+" · "+detail)
                payment_state = payment
        if monitor:
            stage = frame.get('stage') or '等待拍卖界面'
            if (match.done or stage in ("结算", *REJECTION_STAGES)
                    or (not frame.get("stage") and match.last_submission and match.collision_after is not None)):
                monitor.update(match.status)
            elif not match.started:
                monitor.update(stage+' · '+match.status)
            elif stage == "抢拍公示":
                monitor.update("有人抢拍，暂停点击，等待购买页恢复或进入终拍")
            elif not match.result or not frame.get('stage'):
                monitor.update(match.status if not match.result else stage)
            else:
                mode = '记录中' if monitor.recording else '估价中'
                monitor.update(f'{mode} · 第 {match.turn} 轮 · {stage}'+payment_note,match.match_id)
        display = describe(match, action) + payment_note
        if binding and not match.started and not match.done:
            display = (frame.get("stage") or "等待拍卖界面")+" · "+display
        elif play and not match.started and not match.done:
            stage = frame.get("stage") or "等待拍卖界面"
            display = f"已锁定游戏前台 · {stage} · {display}"
        if monitor and monitor.emit and (restored or previous != display):
            advice = (match.decision_note, _action_text(action, match.result) if action else "")
            monitor.emit("advice", " · ".join(filter(None, advice)))
        if previous != display:
            if play and monitor and not match.started and not match.done:
                monitor.trace("入局核验", match.status)
            _log(monitor, display)
            previous = display
        if not (action and action.automatable and play):
            continue
        # Inference can outlast a price or a phase. Re-read all decision
        # inputs on a fresh frame and enforce freshness again at mouse-down.
        read_at = time.monotonic()
        fresh = desk.capture(window, reader)
        if isinstance(fresh, ForegroundChange):
            show_live()
            window = _recover_startup(desk, window, fresh.current, reader, match, play, monitor)
            continue
        if fresh is None or match.fingerprint(fresh) != match.fingerprint(frame):
            match.last_key = None
            if fresh and fresh.get("stage") == frame.get("stage") == "最终拍卖":
                # Keep the changed price as read one. It cannot authorize a
                # click without another matching read and a new recheck.
                match.observe(fresh)
            show_live(frame=fresh)
            if fresh and fresh.get("stage") == "抢拍公示":
                match.rush_closed = "notice"
            if fresh is None and monitor:
                monitor.update(desk.note)
                monitor.trace('暂停复核', desk.note)
            elif monitor:
                token = (match.turn, match.stage, action.name)
                if token not in reported:
                    reason = "点击前出现抢拍公示" if fresh.get("stage") == "抢拍公示" else "点击前画面变化"
                    monitor.trace('复核取消', f'第 {match.turn} 轮 · {action.name} · {reason}')
                    reported.add(token)
            continue
        rechecked = match.observe(fresh)
        show_live(match.snapshot_ready and rechecked == action, fresh)
        if rechecked != action:
            continue
        if not desk.click(window, action, read_at):
            show_live()
            note = getattr(desk, "note", "")
            if monitor and isinstance(note,str) and note:
                monitor.trace("点击取消",action.name+" · "+note)
            if (action.name in ("线索竞价", "购买", *ADJUSTMENTS, "确认出价", "最低出价", "关闭撞价提示")
                    and isinstance(note,str) and "画面已过期" in note):
                match.last_key = None
                if monitor:
                    monitor.trace("跳过旧报价",note)
                _log(monitor, f"{action.name}复核过期，未点击，重新读屏")
                continue
            match.stop(note if isinstance(note, str) and note else "窗口、按键或画面时效不符合要求，已停止")
            break
        if monitor:
            detail = "补购" if action.purchase_retry else action.name
            if action.name == "开始匹配" and match.match_requests:
                detail += f" · 重新匹配 · 本局第 {match.match_requests+1} 次"
            if action.slot:
                detail += f" · {action.slot} 号 · {action.cost:,} 币"
            elif action.name == "确认出价":
                detail += f" · {action.cost:,} 币 · 提交前剩余 {action.bid_left} 次"
            elif action.name == "最低出价":
                detail += f" · 预计 {action.cost:,} 币 · 提交前剩余 {action.bid_left} 次"
            elif action.name in ADJUSTMENTS:
                detail += f" · 目标预览 {action.cost:,} 币"
            if action.name in (*ADJUSTMENTS, "最低出价", "确认出价"):
                detail += f" · 剩余 {fresh['final']['seconds']} 秒"
            if action.name=="线索竞价":
                detail += f" · 剩余 {fresh['shop_seconds']} 秒"
                if match.public.note:
                    detail += " · " + match.public.note
            monitor.trace('已尝试点击', detail)
        match.acknowledge(action)
        show_live()
        match.last_key = None
        if action.name in (*ADJUSTMENTS, "关闭撞价提示"):
            desk.abort.wait(.02)
        elif action.name in ("最低出价", "确认出价", "线索竞价"):
            desk.abort.wait(.10)
        else:
            desk.abort.wait(.5)
    if not match.done:
        match.stop("F8 已停止")
    if match.status != previous:
        _log(monitor, match.status)
    return window


def next_game(desk, window, reader, binding=None, monitor=None, *, continuous=False, paired=True):
    """No new writer or input until two consecutive post-receipt opening views."""
    _log(monitor, "请手动返回选场并匹配下一局，等待离开结算画面…" if paired else
         "上局未结算，等待返回选场或重新绑定游戏…")
    deadline, previous = time.monotonic() + 600, None
    while not desk.abort.wait(.35):
        if not continuous and time.monotonic() >= deadline:
            _log(monitor, "等待下一局超时，已退出")
            if monitor:
                monitor.reason = "等待下一局超时"
            return False
        current = binding.target() if binding else desk.foreground()
        if current != window:
            if binding and binding.reconnect(window):
                previous = None
                reader.reset_match()
                if monitor:
                    monitor.update(binding.note)
                continue
            if binding and continuous:
                binding.detach()
                if monitor:
                    monitor.update('等待重新绑定游戏窗口')
                return True
            reason = binding.note if binding else window_change(desk, window, current)[0]+"，已退出"
            _log(monitor, reason)
            if monitor:
                monitor.reason = reason
            return False
        frame = (binding or desk).capture(window, reader)
        if isinstance(frame, ForegroundChange):
            reason = window_change(desk, window, frame.current)[0]+"，已退出"
            _log(monitor, reason)
            if monitor:
                monitor.reason = reason
            return False
        if monitor:
            message = '已配对，等待下一局' if paired else '上局未配对，等待返回选场'
            monitor.update((binding or desk).note if frame is None and (binding or desk).note else message)
        if frame is None:
            if not binding or binding.note:
                previous = None
            continue
        stage = frame.get("stage")
        opening = (stage in ("选场", "角色选择") or
                   (paired and stage == "线索购买" and frame.get("turn") == 1))
        if opening and stage == previous:
            return True
        previous = stage if opening else None
    _log(monitor, "F8 已停止")
    if monitor:
        monitor.reason = "F8 已停止"
    return False


def discard_event(*args, **kwargs):
    """Keep decisions in the running match only. No access to the local archive."""


def return_to_lobby(desk, window, reader, match, monitor, *, convert):
    """Only after settlement has been paired and flushed. Never start a new match here."""
    if not match.settled or not match.actual:
        return False
    reader.collect_boards = False
    clicked = set()
    previous = message = None
    deadline = time.monotonic()+120

    def stop(reason):
        _log(monitor, reason)
        if monitor:
            monitor.reason = reason
        return False

    def candidate(frame):
        stage = frame.get('stage')
        if stage=='结算' and frame.get('final_ready') and frame.get('total')==match.actual:
            if frame.get("return_button"):
                name, point = '返回大厅',frame["return_button"]
            else:
                name, point = '结算下一步',frame.get('next_button')
        elif stage=='结算返回':
            name, point = '返回大厅',frame.get('return_button')
        elif stage=='硬币领取':
            name, point = '领取硬币',frame.get('claim_button')
        elif (convert and match.won is not False and '结算下一步' in clicked
              and stage=='战利品选择'):
            name, point = '全部转币',frame.get('loot_button')
        elif convert and '全部转币' in clicked and stage=='转化确认':
            name, point = '确认转币',frame.get('convert_button')
        else:
            return
        if point and name not in clicked:
            return Action(name,*point)

    while not desk.abort.wait(.25):
        if time.monotonic()>deadline:
            return stop("结算返回超时，请检查当前界面，未开始下一局")
        current = desk.foreground()
        if current!=window:
            return stop(window_change(desk,window,current)[0]+"，停止结算操作")
        frame = desk.capture(window,reader)
        if isinstance(frame,ForegroundChange):
            return stop(window_change(desk,window,frame.current)[0]+"，停止结算操作")
        if not frame:
            previous = None
            waiting = "结算后 · 等待识别选物、转币或选场界面"
            if monitor:
                monitor.update(waiting)
            if message!=waiting:
                _log(monitor, waiting)
                if monitor:
                    monitor.trace("结算返回",waiting)
                message = waiting
            continue
        stage = frame.get("stage")
        if stage=="结算" and frame.get("final_ready") and frame.get("total")!=match.actual:
            return stop("结算箱值变化，停止以免串局")
        if stage=="选场" and frame.get("room_buttons"):
            if previous=="选场":
                _log(monitor, "已返回拍卖大厅")
                if monitor:
                    monitor.trace("已返回拍卖大厅")
                    monitor.reason = "已结算并返回大厅"
                return True
            previous = "选场"
            continue
        action = candidate(frame)
        status = "结算后 · "+(stage or "等待画面稳定")
        if stage in ("战利品选择","转化确认") and not action:
            status += " · 等待核实选物或转币状态" if convert else " · 请手动处理选物"
        if monitor:
            monitor.update(status)
        if status!=message:
            _log(monitor, status)
            if monitor:
                monitor.trace("结算返回",status)
            message = status
        if not action or previous!=action:
            previous = action
            continue
        previous = None
        read_at = time.monotonic()
        fresh = desk.capture(window,reader)
        if isinstance(fresh,ForegroundChange):
            return stop(window_change(desk,window,fresh.current)[0]+"，停止结算操作")
        if not fresh or candidate(fresh)!=action:
            continue
        if not desk.click(window,action,read_at):
            if monitor:
                monitor.trace("点击取消",action.name+" · "+desk.note)
            return stop(desk.note or "结算按钮复核失败，已停止")
        clicked.add(action.name)
        if monitor:
            monitor.trace("已尝试点击",action.name)
        _log(monitor, "已尝试"+action.name)
        desk.abort.wait(.45)
    return stop("F8 已停止")


def collect(args, predict, writer_factory=None, *, emit=None, bind_stop=None):
    check_live_agent(getattr(args, "agent", AGENT))
    from .desktop import Desktop
    from .status import Monitor
    from .window import BoundGame
    with Monitor(args.play,getattr(args,'record',True)) as monitor:
        monitor.emit = emit
        if emit:
            monitor.update("启动读屏")
        desk = Desktop()
        binding = None
        try:
            if bind_stop:
                bind_stop(desk.abort)
                if desk.abort.is_set():
                    monitor.reason = "已停止"
                    return monitor.reason
            if not args.play and not getattr(args,'foreground_only',False):
                binding = BoundGame(desk)
            if args.play and desk.check_input_access(monitor) is False:
                return monitor.reason
            if args.play and not getattr(args,'foreground_only',False):
                desk.enable_game_capture(monitor.capture_notice)
            run_batch(args,predict,writer_factory,desk,binding,monitor,emit=emit)
            return monitor.reason
        finally:
            desk.abort.set()
            if args.play:
                desk.close_capture()
            if binding:
                binding.close()


def _publish(writer, emit):
    def send(*args, **kwargs):
        emit('row', writer(*args, **kwargs))
    return send


def _panel_refresh(play, emit):
    """Rebuild the whitelisted view without appending a duplicate training event."""
    from auction.collection import Collector
    volatile = Collector(play=play, persist=False)

    def send(*args, **kwargs):
        row = volatile(*args, **kwargs)
        row.pop("seq")  # A UI-only revisit has no new archive sequence number.
        emit("row", row)
    return send


def run_batch(args,predict,writer_factory,desk,binding=None,monitor=None,*,emit=None):
    agent = getattr(args, "agent", AGENT)
    check_live_agent(agent)
    recording = getattr(args, "record", True)
    auto_match = args.play and getattr(args,"auto_match",False)
    convert = auto_match and getattr(args,"convert_rewards",False)
    public_cap = getattr(args,"public_bid_cap",0) if args.play else 0
    public_stop = getattr(args, "public_stop_seconds", DEFAULT_PUBLIC_STOP_SECONDS)
    check_public_stop(public_stop)
    normal_bid = getattr(args, "normal_bid", DEFAULT_NORMAL_BID)
    check_normal_bid(normal_bid)
    low_sample_bid = getattr(args, "low_sample_bid", DEFAULT_LOW_SAMPLE_BID)
    final_mode = getattr(args, "final_bid_mode", DEFAULT_FINAL_BID_MODE)
    minimum_seconds = getattr(args, "minimum_bid_seconds", DEFAULT_MINIMUM_BID_SECONDS)
    stop_seconds = getattr(args, "final_stop_seconds", DEFAULT_FINAL_STOP_SECONDS)
    check_final_options(final_mode, minimum_seconds, stop_seconds)
    if low_sample_bid not in LOW_SAMPLE_BIDS:
        raise ValueError("无法识别低样本终拍策略")
    if args.play and args.max_bid is None:
        raise ValueError("开启自动操作须指定每局终拍上限")
    if (recording and writer_factory is None) or (not recording and emit):
        from auction.collection import Collector
        writer_factory = partial(Collector, persist=recording)
    window, reader = None, None
    continuous = args.games==0
    limit = "不限局数" if continuous else f"最多 {args.games} 局"
    log = partial(_log, monitor)
    log(f"数学估价 · {agent} · {args.room} · {limit} · F8 停止 · "
        "简体中文、16:9 绝区零原生客户端")
    log(f"常规终拍 · {normal_bid.upper()} 扣除入场费与已付费用，向下取到合法档位")
    log("低样本终拍 · " + ("暂停付款" if low_sample_bid == "pause" else
        f"{low_sample_bid.upper()} 扣费取档 · 仅调整终拍上限，其他警告仍暂停"))
    if args.play:
        final_rule = (f"终拍被反超后按档跟价，上限 {args.max_bid:,} 币"
                      if args.max_bid else "终拍自动出价已关闭")
        log(f"自动操作已开启（实验性） · 每局个人线索预算 {args.clue_budget:,} 币 · "
            f"{final_rule}")
        if args.max_bid and final_mode == "minimum":
            log(f"优先最低出价 · 剩余 {minimum_seconds} 秒起 · 首口和接近上限时用固定价"
                " · 最低出价会直接提交，对手同时涨价仍可能超限")
        elif args.max_bid:
            log("终拍逐档加价 · 核实预览后确认")
        if args.max_bid:
            log(f"终拍少于 {stop_seconds} 秒停止出价 · 先调预览，点击前重新核价")
        if auto_match:
            log(f"自动匹配、准备和结算返回 · 匹配未开局退回选场时自动重排 · 每局入场费 {ROOMS[args.room][0]:,} 币 · "
                +("获拍后全部转竞拍硬币" if convert else "获拍后请手动选物"))
        if public_cap:
            log(f"公共线索自动竞价 · 每张上限 {public_cap:,} 币 · 下一口等于上限仍可拍 · "
                f"少于 {public_stop} 秒停 · 同时涨价仍可能超限")
        else:
            log("公共线索自动竞价已关闭，仅提示建议")
        log("请切回游戏并保持前台。开局前失焦或移动窗口可等候 30 秒恢复。"
            "核实开局或尝试点击后，失焦或客户区变化将停止操作。")
        if recording:
            log("自动操作诊断保存在 local/automation_diagnostics.jsonl")
    else:
        log("自动操作已关闭 · 由你操作，不点击")
        if binding:
            log("只读绑定游戏窗口 · 允许切换前台 · 请勿最小化游戏")
    if recording:
        log("数据采集已开启 · 本机保存对局及结算棋盘小图 · 结算时请将鼠标移出棋盘")
    else:
        log("数据采集已关闭 · 实时估价和建议仅供本次查看，历史记录不会更新")
    models = LiveModels(ROOMS[args.room][0], agent) if predict is math_predict else None
    try:
        for index in (count() if continuous else range(args.games)):
            if desk.abort.is_set():
                if monitor:
                    monitor.reason = "F8 已停止"
                break
            if index and not auto_match:
                # A receipt can stay visible indefinitely while the user is away.
                # Detect the next opening without repeatedly decoding its item art.
                reader.collect_boards = False
                if not next_game(desk,window,reader,binding,monitor,continuous=continuous,paired=match.settled):
                    break
                if binding:
                    window = binding.identity
            # Keep the same foreground lock and stop key, but never carry the
            # board cache, role, room, quote history or budget into another match.
            if reader is None:
                if monitor:
                    monitor.trace('加载识别模型')
                reader = ScreenReader()
                if emit and desk.abort.is_set():
                    if monitor:
                        monitor.reason = "F8 已停止"
                    break
            else:
                reader.reset_match()
            reader.collect_boards = recording
            reader.auto_match = auto_match
            reader.public_bid = bool(public_cap)
            writer = writer_factory(play=args.play) if recording or emit else discard_event
            archive = getattr(writer, "path", None) if recording else None
            archive = archive if isinstance(archive, Path) else None
            beta = (models.begin(writer, archive) if models else
                    Beta.live(ROOMS[args.room][0], agent, archive=archive))
            match = Match(partial(predict, use_ai=False), _publish(writer, emit) if emit else writer, args.room,
                          args.max_bid if args.max_bid is not None else 20_000_000,
                          args.clue_budget,agent=agent,auto_match=auto_match,public_bid_cap=public_cap,
                          public_stop_seconds=public_stop,
                          normal_bid=normal_bid, low_sample_bid=low_sample_bid, play=args.play, beta=beta,
                          final_bid_mode=final_mode, minimum_bid_seconds=minimum_seconds,
                          final_stop_seconds=stop_seconds,
                          refresh_snapshot=_panel_refresh(args.play, emit) if emit else None)
            try:
                progress = str(index+1) if continuous else f"{index+1}/{args.games}"
                if emit:
                    emit('game', progress)
                log(f"第 {progress} 局 · {match.status}")
                if monitor:
                    monitor.trace('等待游戏前台', f'第 {progress} 局')
                    if args.play:
                        monitor.trace('本局预算', f'个人线索共 {args.clue_budget:,} 币 · 公共线索每张 {public_cap:,} 币'
                                      + (f' · 少于 {public_stop} 秒停' if public_cap else ''))
                window = live(reader, match, args.play, desk=desk, window=window,
                              binding=binding,monitor=monitor,continuous=continuous)
            except KeyboardInterrupt:
                match.stop("用户中断")
                raise
            except Exception as exc:
                reason = "采集中断" if recording else "运行中断"
                match.stop(f"{reason}（{type(exc).__name__}）")
                raise
            finally:
                log(writer.close(match.status) if recording or emit else "本局未保存")
                if monitor:
                    monitor.reason = match.status
            if desk.abort.is_set() or match.status=="F8 已停止":
                break
            if recording and getattr(writer, "export_failed", False):
                if monitor:
                    monitor.reason = "已保存原始事件，数据整理失败"
                break
            if not match.settled and not (continuous and binding):
                break
            if models and (continuous or index+1 < args.games):
                models.exported(writer)
            if auto_match and not return_to_lobby(desk,window,reader,match,monitor,convert=convert):
                break
    finally:
        if models:
            models.close()
        if reader is not None:
            reader.close()


def main():
    parser = argparse.ArgumentParser(description="叶瞬光 · 纯数学估价。默认只读采集一局，F8 停止。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--play", action="store_true", help="开启实验性前台点击，需要指定 --max-bid")
    mode.add_argument("--replay", type=Path, nargs="+", help=f"离线读图或回放 ZIP，不点击，{NO_RECORD_NOTE}")
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument("--record", action="store_true", default=True,
                           help="实时模式保存本机对局并整理样本（默认开启）")
    recording.add_argument("--no-record", dest="record", action="store_false",
                           help=f"关闭实时采集，{NO_RECORD_NOTE}")
    parser.add_argument("--room", choices=ROOMS, default="新贵场")
    parser.add_argument("--agent", choices=LIVE_AGENTS, default=AGENT, help="实时代理人")
    parser.add_argument("--foreground-only",action="store_true",help="改用前台桌面截图，须移开遮挡游戏的其他窗口")
    parser.add_argument("--auto-match",action="store_true",help="自动匹配、准备、结算返回，按局数继续，每局消耗入场费")
    parser.add_argument("--convert-rewards",action="store_true",help="自动匹配模式下将本次获拍可选物品全部转成竞拍硬币")
    parser.add_argument("--public-bid-cap",type=int,default=0,help="公共线索自动竞价单卡上限，0 禁用")
    parser.add_argument("--public-stop-seconds", type=int, default=DEFAULT_PUBLIC_STOP_SECONDS,
                        help="公共线索剩余时间低于此秒数时停止竞价，1–60 秒，默认 3")
    parser.add_argument("--games", type=int, default=1, help="最多运行局数，0 不限局数，F8 停止，默认 1")
    parser.add_argument("--max-bid", type=int, default=None, help="终拍最高报价，包含被反超后的跟价，0 为禁用")
    parser.add_argument("--final-bid-mode", choices=FINAL_BID_MODES, default=DEFAULT_FINAL_BID_MODE,
                        help="step 逐档加价，minimum 优先最低出价（会直接提交，同时涨价可能超限）")
    parser.add_argument("--minimum-bid-seconds", type=int, default=DEFAULT_MINIMUM_BID_SECONDS,
                        help="优先最低出价模式从剩余多少秒开始，3–60 秒，默认 8 秒")
    parser.add_argument("--final-stop-seconds", type=int, default=DEFAULT_FINAL_STOP_SECONDS,
                        help="终拍剩余时间少于此秒数时停止出价，1–60 秒，默认 3 秒")
    parser.add_argument("--normal-bid", choices=NORMAL_BIDS, default=DEFAULT_NORMAL_BID,
                        help="常规终拍上限采用的箱值分位，默认 p25")
    parser.add_argument("--low-sample-bid", choices=LOW_SAMPLE_BIDS, default=DEFAULT_LOW_SAMPLE_BID,
                        help="仅有效样本不足时的终拍上限策略，默认 p50")
    parser.add_argument("--clue-budget", type=int, default=12000, help="每局个人线索预算，默认 12000")
    args = parser.parse_args()
    try:
        check_public_stop(args.public_stop_seconds)
        check_final_options(args.final_bid_mode, args.minimum_bid_seconds, args.final_stop_seconds)
    except ValueError as exc:
        parser.error(str(exc))
    if args.play and args.max_bid is None:
        parser.error("--play 需要显式传入 --max-bid，单位为币")
    if (args.auto_match or args.public_bid_cap) and not args.play:
        parser.error("--auto-match 和 --public-bid-cap 需要 --play")
    if args.convert_rewards and not args.auto_match:
        parser.error("--convert-rewards 需要 --auto-match")
    if not 0<=args.public_bid_cap<=20_000_000:
        parser.error("公共线索单卡竞价上限范围 0–20000000")
    if args.games < 0 or (args.replay and args.games != 1):
        parser.error("--games 要求非负整数，离线回放只支持一局")
    if not (0 <= args.clue_budget <= 100_000 and 0 <= (args.max_bid or 0) <= 20_000_000):
        parser.error("线索总预算范围 0–100000，终拍上限范围 0–20000000")
    if not args.replay and sys.platform != "win32":
        parser.error("实时读屏仅支持 Windows")
    from auction import predict
    if args.replay:
        print(f"离线回放 · 不点击，{NO_RECORD_NOTE}")
        limit = args.max_bid if args.max_bid is not None else 20_000_000
        beta = Beta.load(ROOMS[args.room][0], args.agent)
        match = Match(partial(predict, use_ai=False), discard_event,
                      args.room, limit, args.clue_budget, agent=args.agent, normal_bid=args.normal_bid,
                      low_sample_bid=args.low_sample_bid, beta=beta,
                      final_bid_mode=args.final_bid_mode, minimum_bid_seconds=args.minimum_bid_seconds,
                      final_stop_seconds=args.final_stop_seconds)
        offline(args.replay, ScreenReader(), match)
    else:
        collect(args, predict)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("用户停止")
    except ValueError as exc:
        print(exc)
