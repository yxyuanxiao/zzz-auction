"""Full match scheduling and identity gates, using simulated windows only."""
import json
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from auction.collection import Collector
from .__main__ import live, main, run_batch, return_to_lobby
from .session import Match
from .status import Monitor
from .test_public_bids import auction, ranking
from .test_session import purchase, final, stable

LOBBY = dict(stage="选场",room_buttons={"新贵场":(640,435)},selected_room="新贵场",
             selected="叶瞬光",match_button=(1153,726),role_button=(1190,617))
READY = dict(stage="匹配成功",selected_room="新贵场",selected="叶瞬光",ready_button=(751,567))
QUEUED = dict(stage="匹配中", queue_active=True)
END = dict(stage="结算",final_ready=True,total=1930000,own_won=True,next_button=(640,629))
LOOT = dict(stage="战利品选择",loot_button=(752,594))
CONVERT = dict(stage="转化确认",convert_button=(740,523))
CLAIM = dict(stage="硬币领取",claim_button=(651,527))
WINDOW = (20,88,(0,0,2560,1440))


def estimate(state, **kwargs):
    return dict(ranking(state.get("costs",{}).get("8205",3000)),
                mean=1800000,median=1740000,low=1200000,high=2100000,bid_cap=1250000)


class Identity(TestCase):
    def test_cli_requires_explicit_auto_options(self):
        with patch("sys.platform","win32"),patch("automation.__main__.collect") as collect:
            for options in (["--auto-match"],["--public-bid-cap","12000"],
                            ["--public-stop-seconds","0"],["--public-stop-seconds","61"],
                            ["--play","--max-bid","0","--convert-rewards"],
                            ["--play","--max-bid","0","--public-bid-cap","-1"]):
                with patch("sys.argv",["automation",*options]),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                    main()
            collect.assert_not_called()
            with patch("sys.argv",["automation","--play","--max-bid","4000000","--auto-match",
                                   "--convert-rewards","--games","0","--public-bid-cap","18000",
                                   "--public-stop-seconds","2"]):
                main()
            args = collect.call_args.args[0]
            self.assertEqual((args.games,args.public_bid_cap,args.max_bid),(0,18000,4000000))
            self.assertEqual(args.public_stop_seconds,2)
            self.assertTrue(args.auto_match and args.convert_rewards)

    def test_signals_can_stabilize_independently_but_actions_still_need_stable_frame(self):
        predict = Mock(side_effect=estimate)
        m = Match(predict,Mock())
        self.assertIsNone(m.observe(purchase()))
        self.assertIsNone(m.observe(dict(purchase(),wallet=4000000)))
        self.assertTrue(m.role_ok and m.room_ok)
        self.assertIn("稳定",m.status)
        predict.assert_not_called()
        m.observe(dict(purchase(),wallet=4000000))
        predict.assert_called_once()

    def test_diagnostic_distinguishes_missing_role_room_or_turn(self):
        m = Match(estimate,Mock())
        stable(m,dict(purchase(),roles=[""]))
        self.assertTrue(m.room_ok)
        self.assertIn("未读到 1P 头像",m.status)
        m = Match(estimate,Mock())
        stable(m,dict(purchase(),offers=[]))
        self.assertIn("叶瞬光已确认",m.status)
        self.assertIn("未读到场次",m.status)
        stable(m,purchase(0))
        self.assertIn("回合数",m.status)
        self.assertFalse(m.started)

    def test_late_attach_and_conflicting_evidence(self):
        for frame in [dict(purchase(2),stage="公共线索",fee=150000),
                      dict(purchase(4),stage="线索拍卖",fee=50000),final()]:
            m = Match(estimate,Mock())
            stable(m,frame)
            self.assertTrue(m.started)
        m = Match(estimate,Mock())
        stable(m,dict(purchase(2),stage="公共线索",fee=300000))
        self.assertTrue(m.done)
        m = Match(estimate,Mock())
        stable(m,dict(purchase(2),stage="公共线索",fee=111111))
        self.assertFalse(m.room_ok)

    def test_room_and_agent_before_paid_match(self):
        m = Match(estimate,Mock(),auto_match=True)
        self.assertIsNone(stable(m,dict(LOBBY,selected_room="大众场",room_buttons={})))
        action = stable(m,dict(LOBBY,selected_room="大众场"))
        self.assertEqual(action.name,"选择场次")
        m.acknowledge(action)
        self.assertEqual(stable(m,dict(LOBBY,selected="妮可")).name,"打开角色选择")
        action = stable(m,LOBBY)
        self.assertEqual((action.name,action.cost),("开始匹配",50000))
        m.acknowledge(action)
        self.assertIsNone(stable(m,LOBBY))
        self.assertIsNone(stable(m,dict(READY,selected="")))
        self.assertIsNone(stable(m,dict(READY,selected_room="富豪场")))
        self.assertTrue(m.done)
        m = Match(estimate,Mock())
        self.assertIsNone(stable(m,LOBBY))
        self.assertIsNone(stable(m,READY))

    def test_retry_requires_proven_transition_and_same_verified_lobby(self):
        writer = Mock()
        m = Match(estimate,writer,auto_match=True)
        m.acknowledge(stable(m,LOBBY))
        for frame in (LOBBY, {}, dict(stage="匹配中"), LOBBY):
            self.assertIsNone(stable(m,frame))
        m.acknowledge(stable(m,READY))
        for frame in (READY, dict(stage="匹配中"), READY, dict(LOBBY,match_button=None),
                      dict(LOBBY,selected="妮可"),dict(LOBBY,selected_room="富豪场"),
                      dict(LOBBY,room_buttons={}),dict(LOBBY,selected_room=None)):
            self.assertIsNone(stable(m,frame))
        again = stable(m,LOBBY)
        self.assertIn("重新匹配",m.status)
        self.assertEqual((again.name,again.cost),("开始匹配",50000))
        self.assertIsNone(stable(m,READY))  # preview did not send the retry
        m.acknowledge(stable(m,LOBBY))
        self.assertIsNone(stable(m,LOBBY))
        self.assertEqual(stable(m,READY).name,"准备")
        self.assertEqual(m.match_requests,2)
        self.assertFalse(m.started)
        writer.assert_not_called()

    def test_requeue_before_ready_and_automatic_queue_after_ready(self):
        m = Match(estimate,Mock(),auto_match=True)
        m.acknowledge(stable(m,LOBBY))
        self.assertIsNone(stable(m,QUEUED))
        m.acknowledge(stable(m,LOBBY))
        self.assertIsNone(stable(m,dict(READY,ready_button=None)))
        m.acknowledge(stable(m,LOBBY))
        m.acknowledge(stable(m,READY))
        # If the game has already started another search, only press ready.
        self.assertIsNone(stable(m,QUEUED))
        self.assertIsNone(stable(m,QUEUED))
        m.acknowledge(stable(m,READY))
        self.assertIsNone(stable(m,READY))
        stable(m,purchase())
        self.assertIsNone(stable(m,LOBBY))
        self.assertTrue(m.done)
        self.assertEqual(m.match_requests,3)
        self.assertEqual(len(m.actions),2)

    def test_manual_match_never_requeues(self):
        m = Match(estimate,Mock(),auto_match=False)
        for frame in (LOBBY, QUEUED, READY, LOBBY, READY):
            self.assertIsNone(stable(m,frame))


class AutoFlow(TestCase):
    def setUp(self):
        self.desk = Mock()
        self.desk.foreground.return_value = WINDOW
        self.desk.abort.wait.return_value = self.desk.abort.is_set.return_value = False
        self.desk.click.return_value = True
        self.args = SimpleNamespace(play=True,record=True,room="新贵场",games=2,
                                    clue_budget=0,max_bid=0,public_bid_cap=5200,
                                    auto_match=True,convert_rewards=True)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"matches.jsonl"

    def run_flow(self, frames, predict=estimate):
        self.desk.capture.side_effect = frames
        with patch("automation.__main__.ScreenReader"),patch("builtins.print"):
            run_batch(self.args,predict,lambda play:Collector(play,self.path),self.desk,monitor=Mock())
        return [c.args[1].name for c in self.desk.click.call_args_list]

    def test_two_games_conversion_then_loss_return_without_extra_match(self):
        first = [LOBBY]*3+[READY]*3+[purchase()]*2+[auction()]*3
        conversion = [LOOT]*3+[CONVERT]*3+[CLAIM]*3
        won = first+[END]*5+conversion+[LOBBY]*2
        lost = first+[dict(END,own_won=False,total=2120000)]*5+[LOBBY]*2
        actions = self.run_flow(won+lost)
        common = ["开始匹配","准备","线索竞价","结算下一步"]
        self.assertEqual(actions,common+["全部转币","确认转币","领取硬币"]+common)
        data = self.path.parent/"dataset"
        summary = json.loads((data/"summary.json").read_bytes())
        self.assertEqual(summary["complete"],2)
        decisions = [json.loads(s) for s in (data/"decisions.jsonl").read_bytes().splitlines()]
        bids = [d for d in decisions if d["observation"]["stage"]=="线索拍卖"]
        self.assertEqual([r["label"]["attempt"]["selected_cost"] for r in bids],[2600,2600])
        self.assertTrue(all(r["label"]["confirmed_clues"] is None for r in bids))
        self.assertEqual(len({d["match_id"] for d in bids}),2)

    def test_twice_declined_then_played_counts_as_one_game(self):
        self.args.games = 1
        # Extra frames mimic delayed button removal. They must not click twice.
        attempts = ([LOBBY]*5 + [READY]*6)*3
        finish = [purchase()]*2 + [dict(END,own_won=False)]*5 + [LOBBY]*2
        self.assertEqual(self.run_flow(attempts+finish),["开始匹配","准备"]*3+["结算下一步"])
        summary = json.loads((self.path.parent/"dataset"/"summary.json").read_bytes())
        self.assertEqual((summary["complete"],summary["incomplete"]),(1,0))
        events = [json.loads(line) for line in self.path.read_bytes().splitlines()]
        self.assertEqual(len({r["match_id"] for r in events}),1)
        self.assertEqual([r["event"] for r in events],["snapshot","settlement"])

    def test_rematch_recheck_changed_and_ready_still_visible(self):
        self.args.games = 1
        frames = [LOBBY]*3 + [READY]*3 + [LOBBY]*2 + [READY]*4
        frames += [LOBBY]*3 + [READY]*3 + [purchase()]*2 + [dict(END,own_won=False)]*5 + [LOBBY]*2
        self.assertEqual(self.run_flow(frames),["开始匹配","准备"]*2+["结算下一步"])

    def test_focus_loss_on_return_to_lobby_never_rematches(self):
        self.args.games = 1
        self.desk.foreground.side_effect = [WINDOW]*5 + [None]
        self.assertEqual(self.run_flow([LOBBY]*3+[READY]*3+[LOBBY]),["开始匹配","准备"])
        self.assertFalse(self.path.exists())

    def test_manual_rewards_or_loss_cannot_convert(self):
        match = SimpleNamespace(settled=True,actual=END["total"])
        for convert,won in [(False,True),(True,False)]:
            match.won = won
            self.desk.reset_mock()
            self.desk.capture.side_effect = [END]*3+[LOOT]*3+[CONVERT]*3+[LOBBY]*2
            with patch("builtins.print"):
                self.assertTrue(return_to_lobby(self.desk,WINDOW,Mock(),match,Mock(),convert=convert))
            self.assertEqual([c.args[1].name for c in self.desk.click.call_args_list],["结算下一步"])

    def test_changed_price_and_unrelated_confirmation_do_not_click(self):
        self.args.games = 1
        changed = dict(auction(),shop_seconds=2)
        frames = [purchase()]*2+[auction()]*2+[changed]+[END]*2
        self.assertEqual(self.run_flow(frames+[CONVERT]*3+[dict(END,total=1240000)]),[])

    def test_public_stop_is_independent_and_checked_at_click(self):
        self.args.games = 1
        self.args.public_bid_cap = 2600
        self.args.public_stop_seconds = 2
        self.args.final_stop_seconds = 6
        boundary = dict(auction(),shop_seconds=2)
        for seconds, expected in ((2, ["线索竞价","结算下一步"]), (1, ["结算下一步"]), (None, ["结算下一步"])):
            with self.subTest(seconds=seconds):
                self.desk.reset_mock()
                frames = [purchase()]*2 + [boundary]*2 + [dict(boundary,shop_seconds=seconds)]
                self.assertEqual(self.run_flow(frames + [END]*5 + [LOBBY]*2),expected)

    def test_warning_pauses_payments_once_and_recovers_on_fresh_estimate(self):
        def predict(state):
            if state["round"] == 2:
                return dict(estimate(state), warnings=["有效样本不足，敏感原文"],
                            bid_cap=0, effective_samples=38)
            return dict(estimate(state), effective_samples=65)

        m = Match(predict, Mock(), public_bid_cap=5200)
        bought = dict(purchase(2), can_continue=True, spent=3000)
        for offer in bought["offers"]:
            offer.update(buy_enabled=False, remaining_purchases=0)
        bought["offers"][0]["obtained"] = True
        # On the third read, the button vanished. Only a fresh triple may click.
        frames = [purchase(2)]*4 + [bought]*2 + [dict(bought, can_continue=False)] + [bought]*3
        frames += [dict(auction(), turn=2)]*3 + [dict(purchase(3), spent=3000)]*3 + [END]*2
        self.desk.capture.side_effect = frames
        monitor = Monitor(True, True, self.path.parent/"status.json")
        with patch("builtins.print") as output:
            live(Mock(), m, True, desk=self.desk, monitor=monitor)
        self.assertEqual([call.args[1].name for call in self.desk.click.call_args_list], ["继续", "购买"])
        lines = (self.path.parent/"automation_diagnostics.jsonl").read_text(encoding="utf8")
        self.assertNotIn("敏感原文", lines)
        events = [json.loads(line) for line in lines.splitlines()]
        pauses = [e for e in events if e["event"]=="暂停自动付款"]
        self.assertEqual(len(pauses), 1)
        self.assertIn("有效样本不足", pauses[0]["detail"])
        self.assertIn("有效样本约 38", pauses[0]["detail"])
        self.assertEqual(sum(e["event"]=="恢复付款核验" for e in events), 1)
        self.assertIn("暂停自动付款 · 有效样本约 38", str(output.call_args_list))
        self.assertIn("恢复付款核验", str(output.call_args_list))

    def test_fallback_quote_rises_at_click_recheck_then_third_card_is_verified(self):
        self.args.games = 1
        def score(state,**kwargs):
            result = estimate(state,**kwargs)
            result["ranking"] = [dict(id=clue,cost=state["costs"][str(clue)],score=gain)
                                 for clue,gain in ((8205,40000),(14001,20000),(8001,1000))
                                 if clue in state["options"]]
            return result
        outbid = auction()
        outbid["offers"][0].update(bid=5200,cost=7800)
        raised = auction()
        raised["offers"][0].update(bid=5200,cost=7800)
        raised["offers"][1].update(bid=4400,cost=6600)
        # Slot two becomes unaffordable on the third, pre-click read. The
        # cheaper slot three must receive two new reads and its own recheck.
        frames = [purchase()]*2+[auction()]*3+[outbid]*2+[raised]*4+[END]*5+[LOBBY]*2
        self.run_flow(frames,score)
        actions = [c.args[1] for c in self.desk.click.call_args_list]
        self.assertEqual([(a.slot,a.cost) for a in actions if a.name=="线索竞价"],[(1,2600),(3,1400)])
        decisions = (self.path.parent/"dataset/decisions.jsonl").read_bytes().splitlines()
        bids = [r for r in map(json.loads,decisions) if r["observation"]["stage"]=="线索拍卖"]
        self.assertEqual([a["slot"] for a in bids[0]["label"]["attempts"]],[1,3])

    def test_unlimited_mode_honors_stop_before_next_game(self):
        self.args.games = 0
        self.desk.abort.is_set.side_effect = [False,False,True]
        frames = [LOBBY]*3+[READY]*3+[purchase()]*2+[END]*5+[LOBBY]*2
        self.assertEqual(self.run_flow(frames),["开始匹配","准备","结算下一步"])

    def test_third_frame_and_focus_are_checked_before_converting(self):
        f = [purchase()]*2+[END]*5+[LOOT,LOOT,{}]+[CONVERT]*3+[LOBBY]*2
        self.args.games = 1
        self.assertEqual(self.run_flow(f),["结算下一步"])
        self.desk.reset_mock()
        self.desk.foreground.side_effect = [WINDOW]*4+[None]
        self.assertEqual(self.run_flow([purchase()]*2+[END]*2),[])
