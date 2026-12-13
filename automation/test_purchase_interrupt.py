"""Replay interrupted personal shops with fake time and no desktop I/O."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from .__main__ import live
from .session import Match
from .test_clue_costs import estimate, shop
from .test_session import final, stable


def third_round():
    # Slot 1 scored highest, but only slots 2 and 3 had verified buttons.
    frame = dict(shop(3,9600), shop_seconds=22, can_continue=True)
    for offer, clue in zip(frame["offers"], (8001,2405,7006)):
        offer.update(id=clue, buy_enabled=offer["slot"] != 1)
    return frame


def ranked(state):
    result = estimate(state)
    for card in result["ranking"]:
        card["score"] = {8001:52181, 2405:-3000, 7006:30298}.get(card["id"], -1)
    return result


class InterruptedPurchaseTests(TestCase):
    def setUp(self):
        timer = patch("automation.clue_costs.monotonic", return_value=0)
        self.now = timer.start()
        self.addCleanup(timer.stop)

    def test_button_temporarily_obscured_and_alternative_after_wait(self):
        m = Match(ranked, Mock())
        stable(m,shop(1,3000,True))
        stable(m,shop(2,8200,True))
        f = third_round()
        self.assertIsNone(stable(m,f))
        self.assertIsNone(stable(m,dict(f,shop_seconds=21)))
        candidate = stable(m,dict(f,shop_seconds=20))
        self.assertEqual((candidate.slot,candidate.clue), (3,7006))
        self.assertIn("改选", m.decision_note)
        restored = deepcopy(f)
        restored["offers"][0]["buy_enabled"] = True
        self.assertEqual(stable(m,dict(restored,shop_seconds=19)).slot,1)
        self.assertFalse(m.costs.attempted)  # Previews do not commit a choice.

    def test_fallback_requires_usable_positive_nonduplicate(self):
        for edit in ("duplicate","quota","price","button","wallet","unknown"):
            with self.subTest(edit=edit):
                def predict(state):
                    result = ranked(state)
                    if edit == "duplicate":
                        result["ranking"][-1]["redundant"] = True
                    return result
                f = third_round()
                if edit == "quota":
                    f["offers"][2]["remaining_purchases"] = 0
                elif edit == "price":
                    f["offers"][2]["cost"] = 6000
                elif edit == "button":
                    f["offers"][2]["buy_enabled"] = False
                elif edit == "wallet":
                    f["wallet"] = None
                elif edit == "unknown":
                    f["offers"][1]["purchase_limit"] = None
                m = Match(predict,Mock(),clue_budget=15000)
                self.assertIsNone(stable(m,f))
                self.assertIsNone(stable(m,dict(f,shop_seconds=10)))

    def attempted(self):
        self.now.return_value = 0
        m = Match(estimate,Mock(),clue_budget=3000)
        f = shop(1,0)
        m.acknowledge(stable(m,f))
        self.assertIsNone(stable(m,dict(stage="抢拍公示",turn=0)))
        self.assertIn("暂停点击",m.status)
        self.assertIsNone(stable(m,dict(f,shop_seconds=17)))
        self.now.return_value = 3
        return m

    def test_one_retry_only_after_fresh_timer_and_same_card(self):
        m = self.attempted()
        f = dict(shop(1,0),shop_seconds=17)
        self.assertIsNone(stable(m,f))  # Frozen countdown.
        self.now.return_value = 1.5
        self.assertIsNone(stable(m,dict(f,shop_seconds=16)))
        self.now.return_value = 3
        retry = stable(m,dict(f,shop_seconds=15))
        self.assertEqual((retry.name,retry.slot,retry.clue,retry.cost),("购买",3,8206,3000))
        self.assertTrue(retry.purchase_retry)
        self.assertIn("补购",m.decision_note)
        m.acknowledge(retry)
        self.assertTrue(m.writer.call_args.kwargs["purchase_retry"])
        self.now.return_value = 8
        self.assertIsNone(stable(m,dict(f,shop_seconds=12)))
        self.assertIsNone(stable(m,dict(f,shop_seconds=10)))
        self.assertEqual((m.reserved,m.spent),(3000,0))
        self.assertEqual(stable(m,shop(1,3000,True)).name, "继续")
        self.assertEqual((m.reserved,m.spent),(3000,3000))
        self.assertIsNone(stable(m,shop(2,3000)))
        self.assertNotIn("wallet",str(m.writer.call_args_list))

    def test_no_retry_on_ambiguous_or_paid_shop(self):
        for edit in ("spent","paid","unknown","balance","missing","limit","slot","price","time","disabled","warning"):
            with self.subTest(edit=edit):
                m = self.attempted()
                f = dict(shop(1,0),shop_seconds=14)
                if edit=="spent":
                    f["spent"] = 3000
                elif edit=="paid":
                    f["offers"][2].update(obtained=True, remaining_purchases=0, buy_enabled=False)
                elif edit=="unknown":
                    f["spent"] = None
                elif edit=="balance":
                    f["wallet"] -= 3000
                elif edit=="missing":
                    f["wallet"] = None
                elif edit=="limit":
                    f["offers"][2]["purchase_limit"] = 2
                elif edit=="slot":
                    f["offers"][2]["id"] = 8001
                elif edit=="price":
                    f["offers"][2]["cost"] = 0
                elif edit=="time":
                    f["shop_seconds"] = 2
                elif edit=="disabled":
                    f["offers"][2]["buy_enabled"] = False
                elif edit=="warning":
                    m.result["warnings"] = ["有效样本不足"]
                self.assertIsNone(stable(m,f))
                if edit in ("paid","balance","spent","limit","slot"):
                    self.assertIsNone(stable(m,dict(shop(1,0),shop_seconds=10)))

    def test_interrupted_shop_that_has_ended_never_reopens(self):
        m = self.attempted()
        self.assertIsNone(stable(m,final()))
        self.assertIsNone(stable(m,dict(shop(1,0),shop_seconds=7)))
        self.assertEqual(m.reserved,3000)

    def test_live_rechecks_receipt_before_retry(self):
        for paid in (True,False):
            with self.subTest(paid=paid):
                desk = Mock()
                desk.abort.is_set.return_value = desk.abort.wait.return_value = False
                desk.foreground.return_value = (1,1,(0,0,1280,720))
                desk.click.return_value = True
                m = Match(estimate,Mock(),clue_budget=3000)
                f = shop(1,0)
                retry = dict(f,shop_seconds=13)
                receipt = shop(1,3000,True)
                end = dict(stage="结算",final_ready=True,total=1500000)
                frames = iter([f]*3+[dict(stage="抢拍公示")]*2+[dict(f,shop_seconds=16)]*2+
                              [retry,receipt if paid else retry]+[receipt]*3+[end]*2)
                def capture(*args):
                    self.now.return_value += .5
                    return next(frames)
                self.now.return_value = 0
                desk.capture.side_effect = capture
                with patch("builtins.print"):
                    live(Mock(),m,True,desk=desk)
                actual = [c.args[1].name for c in desk.click.call_args_list]
                self.assertEqual(actual,["购买","继续"] if paid else ["购买","购买","继续"])
                self.assertEqual((m.spent,m.reserved),(3000,3000))
