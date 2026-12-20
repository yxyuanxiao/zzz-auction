"""Offline tests. No desktop APIs, no real clicks and no writes to matches.jsonl."""
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .session import AGENT, Match, board, facts


def purchase(turn=1):
    return dict(stage="线索购买", turn=turn, roles=[AGENT], shop_seconds=20,
                spent=0, wallet=3_000_000, stats=[],
                marks=[dict(x=1, y=2, w=2, h=3, cat="工业物资", q="S")],
                offers=[{"slot": i, "id": key, "cost": 3000, "buy_enabled": True,
                         "remaining_purchases": 1} for i, key in enumerate([8205, 8002, 8206], 1)])


def final():
    return dict(stage="最终拍卖", roles=[AGENT], wallet=3_000_000, spent=3000,
                marks=purchase()["marks"], confirm_bid=True,
                final=dict(highest=1_250_000, preview=1_500_000, step=250_000,
                           left=2, seconds=10, leading=False))


def stable(match, frame):
    match.observe(frame)
    return match.observe(frame)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.warnings = []

        def save(mid, state, result, **kw):
            self.log.append(dict(mid=mid, state=state, result=result, **kw))

        def predict(state):
            return dict(median=2_500_000, bid_cap=1_750_000, warnings=self.warnings,
                        ranking=[{"id": k, "score": 20000 if k == 8002 else -500,
                                  "cost": state["costs"][str(k)]} for k in state["options"]])

        self.match = Match(predict, save, max_bid=1_500_000, clue_budget=3000)

    def test_unsupported_agent_rejected_before_opening_desktop(self):
        from .__main__ import collect
        with self.assertRaisesRegex(ValueError, "仅支持叶瞬光"):
            Match(self.match.predict, Mock(), agent="雅")
        with patch("automation.desktop.Desktop") as desktop:
            with self.assertRaisesRegex(ValueError, "仅支持叶瞬光"):
                collect(SimpleNamespace(agent="卡芙卡"), self.match.predict)
            desktop.assert_not_called()

    def test_only_first_three_shops_wait_for_skill(self):
        for turn in (1, 2, 3, 4):
            with self.subTest(turn=turn):
                m = Match(self.match.predict, Mock(), agent="叶瞬光", play=True)
                start = dict(purchase(turn), shop_seconds=27)
                action = stable(m, start)
                if turn < 4:
                    self.assertIsNone(action)
                    self.assertIn("品类揭示", m.decision_note)
                    action = stable(m, dict(start, shop_seconds=24))
                self.assertEqual(action.clue, 8002)
                self.assertEqual(m.state["agent"], "叶瞬光")
                if turn < 4:
                    self.assertIsNone(stable(m, dict(start, shop_seconds=23, own_category_banner=True)))

    def test_requires_repeated_read_and_never_buys_twice(self):
        m = self.match
        self.assertIsNone(m.observe(purchase()))
        action = m.observe(purchase())
        self.assertTrue(action.automatable)
        self.assertEqual((action.slot, action.clue, action.cost), (2, 8002, 3000))
        m.acknowledge(action)
        self.assertIsNone(m.observe(purchase()))
        self.assertEqual(self.log[-1]["selected_clue"], 8002)
        self.assertIsNone(stable(m, purchase(2)))
        self.assertEqual({x["state"]["round"] for x in self.log}, {1, 2})

    def test_low_memory_disables_stale_action_and_waits_for_fresh_pair(self):
        m = self.match
        self.assertIsNotNone(stable(m,purchase()))
        original = m.predict
        m.predict = Mock(side_effect=MemoryError())
        self.assertIsNone(stable(m,purchase(2)))
        self.assertIn('内存紧张',m.status)
        self.assertIsNone(m.result)
        self.assertEqual(len(self.log),1)
        m.predict = original
        self.assertIsNone(m.observe(purchase(2)))
        self.assertIsNotNone(m.observe(purchase(2)))
        self.assertEqual(len(self.log),2)
        m.writer = Mock(side_effect=MemoryError())
        with self.assertRaisesRegex(RuntimeError,'无法写入'):
            stable(m,purchase(3))

    def test_unknown_agent_and_room_mismatch(self):
        f = purchase()
        f["roles"] = [""]
        self.assertIsNone(stable(self.match, f))
        self.assertFalse(self.log)
        f = purchase()
        for offer in f["offers"]:
            offer.update(cost=6000)
        self.assertIsNone(stable(self.match, f))
        self.assertTrue(self.match.done)

    def test_wrong_role_exits(self):
        f = purchase()
        f["roles"] = ["妮可"]
        self.assertIsNone(stable(self.match, f))
        self.assertTrue(self.match.done)

    def test_auction_dynamic_price_only_advisory(self):
        from .desktop import Desktop
        f = purchase()
        f["stage"] = "线索拍卖"
        for offer in f["offers"]:
            offer.update(bid_enabled=True, cost=2200)
        stable(self.match, purchase())
        action = stable(self.match, f)
        self.assertEqual((action.slot, action.cost), (2, 2200))
        self.assertFalse(action.automatable)
        self.assertFalse(Desktop.click(None, None, action, 0))

    def test_preview_and_public_auction_never_click(self):
        from .__main__ import live

        for play in (False, True):
            self.setUp()
            stable(self.match, purchase())
            f = purchase()
            if play:
                f["stage"] = "线索拍卖"
                for offer in f["offers"]:
                    offer.update(bid_enabled=True)
            with patch("automation.desktop.Desktop") as device, patch("builtins.print"):
                desk = device.return_value
                desk.abort.wait.side_effect = [False, False, True]
                desk.foreground.return_value = (1, 1, (0, 0, 1280, 720))
                desk.capture.return_value = f
                live(None, self.match, play)
                desk.click.assert_not_called()

    def test_quote_changed_after_inference(self):
        from .__main__ import live

        with patch("automation.desktop.Desktop") as device, patch("builtins.print"):
            desk = device.return_value
            desk.abort.wait.side_effect = [False, False, True]
            desk.foreground.return_value = (1, 1, (0, 0, 1280, 720))
            changed = final()
            changed["final"]["preview"] += 250000
            desk.capture.side_effect = [final(), final(), changed]
            live(None, self.match, True)
            self.assertEqual(desk.capture.call_count, 3)
            desk.click.assert_not_called()

    def test_final_guard_and_dedup(self):
        f = final()
        m = self.match
        for changes in ({"highest": 1_500_000, "preview": 1_750_000},
                        {"left": 0}, {"seconds": 2}, {"leading": True}, {"highest": None}):
            self.assertIsNone(stable(m, dict(f, final=dict(f["final"], **changes))))
        self.assertIsNone(stable(m, dict(f, confirm_bid=False)))
        self.assertIsNone(stable(m, dict(f, wallet=700000)))
        action = stable(m, f)
        self.assertEqual((action.name, action.cost), ("确认出价", 1_500_000))
        m.acknowledge(action)
        self.assertIsNone(stable(m, f))

    def test_model_warning_prevents_all_payments(self):
        self.warnings.append("有效样本不足")
        self.assertIsNone(stable(self.match, purchase()))
        self.assertIsNone(stable(self.match, final()))

    def test_warning_only_allows_verified_free_continue_once(self):
        self.warnings.append("有效样本不足")
        m = self.match
        f = dict(purchase(), can_continue=True)
        self.assertIsNone(stable(m, f))  # A button alone cannot skip an unbought clue.
        for o in f["offers"]:
            o.update(buy_enabled=False, remaining_purchases=0)
        f["offers"][1]["obtained"] = True
        for change in (dict(can_continue=False), dict(own_category_banner=True),
                       dict(shop_seconds=25), dict(shop_seconds=2), dict(stage="线索拍卖")):
            self.assertIsNone(stable(m, dict(f, **change)))
        # Free navigation uses the confirmed receipt, not a money reading.
        f.update(wallet=None, spent=None)
        self.assertIsNone(m.observe(f))
        action = m.observe(f)
        self.assertEqual((action.name, action.cost), ("继续", 0))
        m.acknowledge(action)
        self.assertIsNone(stable(m, f))
        self.assertIsNone(stable(m, purchase(2)))
        self.assertEqual(m.reserved, 0)

    def test_settlement_is_label_only(self):
        stable(self.match, purchase())
        stable(self.match, final())
        m = self.match
        stable(m, dict(stage="结算", final_ready=True, total=2_550_000,
                       own_expense=2_116_000, own_won=True, marks=[dict(price=99_999)]))
        self.assertEqual(len({x["mid"] for x in self.log}), 1)
        self.assertEqual(self.log[-2]["state"], self.log[-1]["state"])
        self.assertEqual(self.log[-1]["actual"], 2_550_000)
        self.assertEqual(self.log[-1]["expense"], 2_116_000)
        self.assertIsNone(self.log[-1]["bid"])
        self.assertTrue(m.done)
        self.assertIsNone(stable(m, purchase()))

    def test_only_exact_evidence(self):
        self.assertEqual(dict(facts([
            dict(scope="珠宝饰品", kind="单件均价", value=12345.67),
            dict(scope="Z", kind="件数", value=1),
            dict(scope="战术装备", kind="总价", value=300000, upper=310000),
            dict(scope="全部", kind="最高品质", value=4)])),
            {"8511": 12345.67, "8206": 1, "8001": "Z"})
        rows = purchase()["marks"]
        self.assertEqual(board(rows + [dict(x=9, y=10, w=0, h=0)])[1], 38)
        with self.assertRaises(ValueError):
            board(rows * 2)

    def test_role_dialog(self):
        m = self.match
        f = dict(stage="角色选择", selected="雅", available={AGENT: [412, 557]})
        self.assertEqual(stable(m, f).name, "选择角色")
        self.assertIsNone(stable(m, dict(f, selected=AGENT, confirm=False)))
        self.assertEqual(stable(m, dict(f, selected=AGENT, confirm=True)).name, "确定角色")

    def test_separate_attempt_and_confirmations(self):
        m = self.match
        f = purchase()
        f["offers"][0]["text"] = "不保存的识别原文"
        m.acknowledge(stable(m, f))
        first, attempt = self.log
        self.assertEqual((attempt["event"], attempt["slot"], attempt["selected_clue"]),
                         ("action", 2, 8002))
        self.assertEqual(first["event"], "snapshot")
        self.assertEqual(first["confirmed_clues"], [])
        self.assertEqual(first["state"]["items"][0]["x"], 1)
        self.assertEqual(first["state"]["items"][0]["y"], 2)
        f = purchase()
        f["offers"][1]["obtained"] = True
        stable(m, f)
        self.assertEqual(self.log[-1]["confirmed_clues"], [8002])
        m.acknowledge(stable(m, final()))
        self.assertEqual(self.log[-1]["submitted_bid"], 1_500_000)
        self.assertIsNone(self.log[-2]["confirmed_bid"])
        f = final()
        f["final"].update(seats=[1], bids=[1_500_000], left=1, highest=1_500_000, leading=True)
        stable(m, f)
        self.assertEqual(self.log[-1]["confirmed_bid"], 1_500_000)
        self.assertEqual(self.log[-1]["final"]["left"], 1)
        count = len(self.log)
        stable(m, dict(f, final=dict(f["final"], seconds=9)))
        self.assertEqual(count, len(self.log))
        raw = json.dumps(self.log, ensure_ascii=False)
        self.assertNotIn("wallet", raw)
        self.assertNotIn("不保存的识别原文", raw)

    def test_table_updates_immediately_and_preserves_earlier_view(self):
        stable(self.match, purchase(2))
        stable(self.match, dict(stage="表格", stats=[
            dict(kind="件数", scope="Z", value="1"),
            dict(kind="总价", scope="S", value="244000", upper=245000)]))
        first, table = self.log
        self.assertNotIn("8206", first["state"]["known"])
        self.assertEqual(table["state"]["round"], 2)
        self.assertEqual(table["state"]["known"]["8206"], 1)
        self.assertNotIn("8304", table["state"]["known"])
        self.assertEqual(table["stats"][1]["upper"], 245000)
        self.assertEqual(table["stage"], "表格")


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(room="新贵场", games=2, play=False,
                                    max_bid=None, clue_budget=12000,foreground_only=True)
        self.writers = [Mock(export_failed=False), Mock(export_failed=False)]
        self.factory = Mock(side_effect=self.writers)
        self.predict = Mock(return_value=dict(median=2_500_000, bid_cap=1_750_000,
                                              warnings=[], ranking=[]))
        self.desk = Mock()
        self.desk.abort.is_set.return_value = False
        self.desk.abort.wait.return_value = False
        self.window = (1, 1, (0, 0, 1280, 720))
        self.desk.foreground.return_value = self.window
        self.end = dict(stage="结算", final_ready=True, total=2_550_000)
        self.first = [purchase(), purchase(), self.end, self.end]

    def run_frames(self, frames):
        from .__main__ import collect

        with patch("automation.status.Monitor"), patch("automation.desktop.Desktop", return_value=self.desk), \
                patch("automation.__main__.ScreenReader"), patch("builtins.print"):
            self.desk.capture.side_effect = frames
            collect(self.args, self.predict, self.factory)
        self.desk.click.assert_not_called()

    def test_wait_for_exit_reset_and_disable_ai(self):
        first = purchase()
        first["stats"] = [dict(scope="Z", kind="件数", value=2)]
        # A spurious lobby frame surrounded by receipts is insufficient.
        lobby = dict(stage="选场")
        self.run_frames([first, first, self.end, self.end, self.end, lobby, self.end,
                         {}, lobby, lobby] + self.first)
        a, b = self.writers
        self.assertEqual(self.factory.call_count, 2)
        self.assertNotEqual(a.call_args.args[0], b.call_args.args[0])
        self.assertEqual(a.call_args.args[1]["known"]["8206"], 2)
        self.assertNotIn("8206", b.call_args.args[1]["known"])
        self.assertTrue(all(c.kwargs["use_ai"] is False for c in self.predict.call_args_list))
        for w in self.writers:
            self.assertEqual(w.call_args.kwargs["event"], "settlement")
            self.assertEqual(w.call_count, 2)
            w.close.assert_called_once()

    def test_second_game_revalidates_agent(self):
        second = purchase()
        second["roles"] = ["妮可"]
        self.run_frames(self.first + [second] * 4)
        self.writers[1].assert_not_called()
        self.assertIn("妮可", self.writers[1].close.call_args.args[0])

    def test_focus_loss_or_stop_prevents_next_match(self):
        self.desk.foreground.side_effect = [self.window, self.window, None]
        self.run_frames(self.first)
        self.factory.assert_called_once()
        self.assertIn("失去前台", self.writers[0].close.call_args.args[0])

    def test_f8_during_settlement_wait_never_creates_writer(self):
        self.desk.abort.wait.side_effect = [False] * 6 + [True]
        self.run_frames(self.first + [self.end] * 2)
        self.factory.assert_called_once()
        self.writers[0].close.assert_called_once()

    def test_timeout_closes_incomplete_match(self):
        with patch("automation.__main__.time.monotonic", side_effect=[0., 601.]):
            self.run_frames([])
        self.factory.assert_called_once()
        self.assertIn("时限", self.writers[0].close.call_args.args[0])

    def test_exception_closes_writer_without_retry(self):
        self.writers[0].side_effect = ValueError("写入失败")
        with self.assertRaises(RuntimeError):
            self.run_frames(self.first)
        self.factory.assert_called_once()
        self.assertIn("采集中断", self.writers[0].close.call_args.args[0])

    def test_export_error_stops_after_first_match(self):
        self.writers[0].export_failed = True
        self.run_frames(self.first)
        self.factory.assert_called_once()
        self.writers[0].close.assert_called_once()

    def test_all_four_live_modes_click_and_record_independently(self):
        from .__main__ import collect

        for play in (False, True):
            for record in (False, True):
                with self.subTest(play=play, record=record):
                    self.setUp()
                    self.args.play, self.args.record = play, record
                    self.args.max_bid, self.args.games = 0, 1
                    self.predict.return_value["ranking"] = [
                        {"id": 8002, "score": 50000, "cost": 3000}]
                    self.desk.capture.side_effect = [purchase()] * 3 + [self.end] * 2
                    with patch("automation.status.Monitor"), patch("automation.desktop.Desktop", return_value=self.desk), \
                            patch("automation.__main__.ScreenReader"), patch("builtins.print") as out:
                        collect(self.args, self.predict, self.factory)
                    self.assertEqual(self.desk.click.call_count, int(play))
                    self.assertEqual(self.factory.call_count, int(record))
                    self.assertEqual(self.writers[0].close.call_count, int(record))
                    self.assertTrue(self.predict.called)
                    messages = " ".join(str(c.args[0]) for c in out.call_args_list)
                    self.assertIn("购买 2 号", messages)
                    events = [c.kwargs["event"] for c in self.writers[0].call_args_list]
                    if record:
                        self.assertEqual(events[-1], "settlement")
                        self.assertEqual("action" in events, play)
                    else:
                        self.assertFalse(events)
                        self.assertIn("本局未保存", messages)

    def test_no_record_two_games_has_no_archive_dependency(self):
        from .__main__ import collect

        self.args.record = False
        self.desk.capture.side_effect = self.first + [dict(stage="选场")] * 2 + self.first
        forbidden = AssertionError("不应访问实战库")
        with patch("automation.status.Monitor"), patch("automation.desktop.Desktop", return_value=self.desk), \
                patch("automation.__main__.ScreenReader"), patch("builtins.print"), \
                patch.dict(sys.modules, {"auction.collection": None}), \
                patch("pathlib.Path.open", side_effect=forbidden), \
                patch("pathlib.Path.exists", side_effect=forbidden), \
                patch("pathlib.Path.mkdir", side_effect=forbidden):
            collect(self.args, self.predict)
        self.assertEqual(self.predict.call_count, 2)
        self.desk.click.assert_not_called()


class LauncherTests(unittest.TestCase):
    def test_cli_defaults_and_overrides(self):
        from .__main__ import main
        for options, expected in [
            ([], (False, True)), (["--record"], (False, True)),
            (["--no-record"], (False, False)),
            (["--play", "--max-bid", "0"], (True, True)),
            (["--play", "--max-bid", "0", "--no-record"], (True, False)),
        ]:
            with self.subTest(options=options), \
                    patch.object(sys, "argv", ["automation", *options]), \
                    patch.object(sys, "platform", "win32"), patch("automation.__main__.collect") as run:
                main()
                args = run.call_args.args[0]
                self.assertEqual((args.play, args.record), expected)

    def test_replay_never_enables_archive(self):
        from .__main__ import main

        with patch.object(sys, "argv", ["automation", "--record", "--replay", "x.png"]), \
                patch("automation.__main__.collect") as run, patch("builtins.print"), \
                patch("automation.__main__.ScreenReader"), patch("automation.__main__.offline") as replay, \
                patch.dict(sys.modules, {"auction.collection": None}):
            main()
        run.assert_not_called()
        replay.assert_called_once()
        self.assertEqual(replay.call_args.args[2].writer.__name__, "discard_event")

    def test_interactive_switches_never_load_summary_at_start(self):
        import start_collect

        for play in (False, True):
            for record in (False, True):
                inputs = ["2" if play else "1", "2" if record else "1", "", ""]
                if play:
                    inputs.extend(["", "", "", ""])
                with self.subTest(play=play, record=record), \
                        patch("builtins.input", side_effect=inputs), patch("builtins.print"), \
                        patch("start_collect.collect") as run, \
                        patch.dict(sys.modules, {"auction.collection": None}), \
                        patch("pathlib.Path.open", side_effect=AssertionError("实战库不应打开")):
                    start_collect.main()
                    args = run.call_args.args[0]
                    self.assertEqual((args.play, args.record), (play, record))
                    self.assertEqual(args.max_bid, 0 if play else None)
                    self.assertEqual((args.auto_match, args.convert_rewards, args.public_bid_cap), (False, False, 0))

    def test_interactive_defaults_and_explicit_flows(self):
        import start_collect
        from panel_settings import Settings

        for flow, auto_match, convert in [("", False, False), ("1", False, False),
                                          ("2", True, True), ("3", True, False)]:
            with self.subTest(flow=flow), patch("builtins.print"), \
                    patch("builtins.input", side_effect=["2", "", "", "", "", "", "", flow]), \
                    patch("start_collect.collect") as run:
                start_collect.main()
                args = run.call_args.args[0]
                self.assertEqual((args.auto_match, args.convert_rewards), (auto_match, convert))
                if not flow:
                    self.assertEqual(args, Settings(play=True).to_args())

    def test_interactive_enter_keeps_manual_control(self):
        import start_collect

        with patch("builtins.print"), patch("builtins.input", side_effect=[""] * 4), \
                patch("start_collect.collect") as run:
            start_collect.main()
        args = run.call_args.args[0]
        self.assertFalse(args.play or args.auto_match or args.convert_rewards)
        self.assertEqual((args.record, args.games, args.room), (True, 1, "新贵场"))


if __name__ == "__main__":
    unittest.main()
