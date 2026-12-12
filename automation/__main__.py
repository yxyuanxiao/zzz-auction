"""Read a bound game window or operate only on a verified foreground game."""
import argparse
from itertools import count
from functools import partial
import json
import sys
import time
from pathlib import Path

from .session import Match, ROOMS
from .vision import ScreenReader


def describe(match, action):
    text = match.status
    if match.result and not match.done:
        repeated = [f"{r['id']} {r.get('reason') or '已知'}" for r in match.result.get('ranking',[])
                    if r.get('redundant')]
        if repeated:
            text += " · 跳过重复 " + "、".join(repeated)
    if action:
        text += f" · {action.name}"
        if action.slot:
            text += f" {action.slot} 号（{action.clue}）"
            choice = next((row for row in (match.result or {}).get("ranking", [])
                           if row.get("id") == action.clue), {})
            if choice.get("text"):
                text += " " + choice["text"]
        if action.cost:
            text += f" {action.cost:,} 币"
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


def live(reader, match, play, *, desk=None, window=None, binding=None, monitor=None, continuous=False):
    from .desktop import Desktop
    if desk is None:
        desk = Desktop()
    if play and binding is not None:
        raise ValueError('自动操作必须使用前台校验')
    previous = None
    # Waiting at the lobby must not consume the auction's own time limit.
    waiting = binding is not None and not match.started
    deadline = time.monotonic() + (1800 if waiting else 600)
    while not match.done and not desk.abort.wait(.25):
        if (not continuous or (play and match.started)) and time.monotonic() > deadline:
            match.stop("30 分钟未进入拍卖，已停止" if waiting else "本局已到 10 分钟时限")
            break
        current = binding.target() if binding else desk.foreground()
        if window and current != window:
            if binding and not current and binding.reconnect(window):
                reader.reset_match()
                match.last_key = None
                if monitor:
                    monitor.update(binding.note)
                print(binding.note,flush=True)
                continue
            match.stop(binding.note if binding else "游戏失去前台或客户区变化，已退出")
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
        window = current
        frame = (binding or desk).capture(window,reader)
        if frame is None:
            if binding.note:
                match.last_key = None
                if monitor:
                    monitor.update(binding.note)
            continue
        action = match.observe(frame)
        if waiting and match.started:
            waiting = False
            deadline = time.monotonic()+600
        if monitor:
            stage = frame.get('stage') or '等待拍卖界面'
            if match.done:
                monitor.update(match.status)
            elif not match.started:
                waits = [] if match.role_ok else ['叶瞬光']
                if not match.room_ok:
                    waits.append('场次')
                monitor.update(stage+' · 等待确认'+'和'.join(waits))
            elif not match.result or not frame.get('stage'):
                monitor.update(match.status if not match.result else stage)
            else:
                monitor.update(f'记录中 · 第 {match.turn} 轮 · {stage}',match.match_id)
        display = describe(match, action)
        if binding and not match.started and not match.done:
            display = (frame.get("stage") or "等待拍卖界面")+" · "+display
        if previous != display:
            print(display, flush=True)
            previous = display
        if not (action and action.automatable and play):
            continue
        # Inference can outlast a price or a phase. Re-read all decision
        # inputs on a fresh frame and enforce freshness again at mouse-down.
        read_at = time.monotonic()
        fresh = desk.capture(window, reader)
        if match.fingerprint(fresh) != match.fingerprint(frame):
            match.last_key = None
            continue
        if match.observe(fresh) != action:
            continue
        if not desk.click(window, action, read_at):
            match.stop("窗口、按键或画面时效不符合要求，已停止")
            break
        match.acknowledge(action)
        match.last_key = None
        desk.abort.wait(.5)
    if not match.done:
        match.stop("F8 已停止")
    if match.status != previous:
        print(match.status, flush=True)
    return window


def next_game(desk, window, reader, binding=None, monitor=None, *, continuous=False, paired=True):
    """No new writer or input until two consecutive post-receipt opening views."""
    print("请手动返回选场并匹配下一局，等待离开结算画面…" if paired else
          "上局未结算，等待返回选场或重新绑定游戏…", flush=True)
    deadline, previous = time.monotonic() + 600, None
    while not desk.abort.wait(.35):
        if not continuous and time.monotonic() >= deadline:
            print("等待下一局超时，已退出")
            if monitor:
                monitor.reason = "等待下一局超时"
            return False
        if (binding.target() if binding else desk.foreground()) != window:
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
            print(binding.note if binding else "游戏失去前台或客户区变化，已退出")
            if monitor:
                monitor.reason = binding.note if binding else "游戏窗口变化，已退出"
            return False
        frame = (binding or desk).capture(window, reader)
        if monitor:
            message = '已配对，等待下一局' if paired else '上局未配对，等待返回选场'
            monitor.update(binding.note if binding and binding.note else message)
        if frame is None:
            if binding and binding.note:
                previous = None
            continue
        stage = frame.get("stage")
        opening = (stage in ("选场", "角色选择") or
                   (paired and stage == "线索购买" and frame.get("turn") == 1))
        if opening and stage == previous:
            return True
        previous = stage if opening else None
    print("F8 已停止")
    if monitor:
        monitor.reason = "F8 已停止"
    return False


def discard_event(*args, **kwargs):
    """Keep decisions in the running match only. No access to the local archive."""


def collect(args, predict, writer_factory=None):
    from .desktop import Desktop
    from .status import Monitor
    from .window import BoundGame
    desk = Desktop()
    binding = None if args.play or getattr(args,'foreground_only',False) else BoundGame(desk)
    with Monitor(args.play,getattr(args,'record',True)) as monitor:
        try:
            return run_batch(args,predict,writer_factory,desk,binding,monitor)
        finally:
            if binding:
                binding.close()


def run_batch(args,predict,writer_factory,desk,binding=None,monitor=None):
    recording = getattr(args, "record", True)
    if args.play and args.max_bid is None:
        raise ValueError("开启自动操作须指定每局终拍上限")
    if recording and writer_factory is None:
        from auction.collection import Collector
        writer_factory = Collector
    window, reader = None, None
    continuous = args.games==0
    limit = "不限局数" if continuous else f"最多 {args.games} 局"
    print(f"数学估价 · {args.room} · {limit} · F8 停止 · "
          "简体中文、16:9 绝区零原生客户端")
    if args.play:
        print(f"自动操作已开启（实验性） · 每局线索总预算 {args.clue_budget:,} 币 · "
              f"每局终拍最多提交一次，上限 {args.max_bid:,} 币", flush=True)
    else:
        print("自动操作已关闭 · 由你操作，不点击", flush=True)
        if binding:
            print("只读绑定游戏窗口 · 允许切换前台 · 请勿最小化游戏",flush=True)
    if recording:
        print("数据采集已开启 · 本机保存对局并整理样本", flush=True)
    else:
        print("数据采集已关闭 · 建议仅显示在此控制台，面板中的历史记录不会更新", flush=True)
    for index in (count() if continuous else range(args.games)):
        if desk.abort.is_set():
            if monitor:
                monitor.reason = "F8 已停止"
            break
        if index:
            if not next_game(desk,window,reader,binding,monitor,continuous=continuous,paired=match.settled):
                break
            if binding:
                window = binding.identity
        # Keep the same foreground lock and stop key, but never carry the
        # board cache, role, room, quote history or budget into another match.
        if reader is None:
            reader = ScreenReader()
        else:
            reader.reset_match()
        writer = writer_factory(play=args.play) if recording else None
        match = Match(partial(predict, use_ai=False), writer if recording else discard_event, args.room,
                      args.max_bid if args.max_bid is not None else 20_000_000,
                      args.clue_budget)
        try:
            progress = str(index+1) if continuous else f"{index+1}/{args.games}"
            print(f"第 {progress} 局 · {match.status}", flush=True)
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
            if recording:
                print(writer.close(match.status), flush=True)
                if monitor:
                    monitor.reason = match.status
            else:
                print("本局未保存", flush=True)
        if desk.abort.is_set() or match.status=="F8 已停止":
            break
        if recording and getattr(writer, "export_failed", False):
            if monitor:
                monitor.reason = "已保存原始事件，数据整理失败"
            break
        if not match.settled and not (continuous and binding):
            break


def main():
    parser = argparse.ArgumentParser(description="叶瞬光 · 纯数学估价。默认只读采集一局，F8 停止。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--play", action="store_true", help="开启实验性前台点击，需要指定 --max-bid")
    mode.add_argument("--replay", type=Path, nargs="+", help="离线读图或回放 ZIP，不点击、不写入对局库")
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument("--record", action="store_true", default=True,
                           help="实时模式保存本机对局并整理样本（默认开启）")
    recording.add_argument("--no-record", dest="record", action="store_false",
                           help="实时模式仅显示控制台建议，不读写对局库或汇总")
    parser.add_argument("--room", choices=ROOMS, default="新贵场")
    parser.add_argument("--foreground-only",action="store_true",help="只读模式改用旧版前台截图")
    parser.add_argument("--games", type=int, default=1, help="最多运行局数，0 不限局数，F8 停止，默认 1")
    parser.add_argument("--max-bid", type=int, default=None, help="每局一次终拍提交上限，0 为禁用")
    parser.add_argument("--clue-budget", type=int, default=12000, help="每局线索总预算，默认 12000")
    args = parser.parse_args()
    if args.play and args.max_bid is None:
        parser.error("--play 需要显式传入 --max-bid，单位为币")
    if args.games < 0 or (args.replay and args.games != 1):
        parser.error("--games 要求非负整数，离线回放只支持一局")
    if not (0 <= args.clue_budget <= 100_000 and 0 <= (args.max_bid or 0) <= 20_000_000):
        parser.error("线索总预算范围 0–100000，终拍上限范围 0–20000000")
    if not args.replay and sys.platform != "win32":
        parser.error("实时读屏仅支持 Windows")
    from auction import predict
    if args.replay:
        print("离线回放 · 不点击，不读写实战库或统计")
        limit = args.max_bid if args.max_bid is not None else 20_000_000
        match = Match(partial(predict, use_ai=False), discard_event,
                      args.room, limit, args.clue_budget)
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
