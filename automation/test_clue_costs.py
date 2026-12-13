"""Reproduce later-round decisions without local match files or desktop access."""
from unittest import TestCase
from unittest.mock import Mock

from .session import Match, metadata
from .test_session import purchase, stable, final
from .test_public_bids import auction, listing


def estimate(state):
    return dict(median=1600000, bid_cap=1500000, warnings=[],
                ranking=[dict(id=k, cost=state["costs"][str(k)],
                              score=30000 if k in (8206, 5002) else -100)
                         for k in state["options"]])


def shop(turn, spent, bought=False):
    frame = dict(purchase(turn), spent=spent, can_continue=bought)
    for offer in frame["offers"]:
        offer.update(purchase_limit=1, remaining_purchases=0 if bought else 1,
                     obtained=bought and offer["slot"]==3, buy_enabled=not bought, locked=bought)
    return frame


def receipt(turn, spent, clue, bid):
    offer = dict(listing(1, clue, 2*bid), who=1, won=True, bid=bid, locked=True, bid_enabled=False)
    return dict(auction(), turn=turn, spent=spent, offers=[offer])


class ClueCostTests(TestCase):
    def opening(self, budget=12000):
        m = Match(estimate, Mock(), clue_budget=budget, public_bid_cap=5000, max_bid=4000000)
        for turn, before, after, clue, bid in [(1,0,4800,8203,1800),(2,4800,None,8514,2200)]:
            pick = stable(m,shop(turn,before))
            self.assertEqual((pick.name,pick.slot),("购买",3))
            m.acknowledge(pick)
            m.acknowledge(stable(m,shop(turn,before+3000,True)))
            stable(m,receipt(turn,after,clue,bid))
        self.assertEqual(m.spent,10000)
        self.assertEqual(m.reserved,6000)
        return m

    def test_four_personal_buys_plus_public_spending_with_or_without_counter(self):
        for missing in (False,True):
            with self.subTest(missing=missing):
                m = self.opening()
                for turn, total in [(3,10000),(4,13000)]:
                    frame = shop(turn,None if missing else total)
                    pick = stable(m,frame)
                    self.assertEqual((pick.name,pick.slot,pick.cost),("购买",3,3000))
                    m.acknowledge(pick)
                    self.assertIsNone(stable(m,frame))
                    self.assertEqual(m.spent,total)  # attempts are not receipts
                    paid = shop(turn,None if missing else total+3000,True)
                    forward = stable(m,dict(paid,wallet=None))
                    self.assertEqual((forward.name,forward.cost),("继续",0))
                    m.acknowledge(forward)
                    if turn == 3:
                        self.assertIsNone(stable(m,dict(auction(),turn=3,spent=None)))
                        self.assertIn("没有正分",m.status)
                self.assertEqual((m.reserved,m.spent),(12000,16000))
                f = dict(auction(), turn=4, spent=None)
                f["offers"][2] = listing(3,5002,2200)
                self.assertIsNone(stable(m,dict(f,wallet=None)))
                self.assertIsNone(stable(m,dict(f,wallet=2199)))
                pick = stable(m,dict(f,wallet=2200))
                self.assertEqual((pick.name,pick.slot,pick.cost),("线索竞价",3,2200))
                self.assertIsNone(stable(m,dict(final(),spent=None)))
                self.assertIn("终拍等待核实",m.status)
                self.assertEqual(stable(m,dict(final(),spent=18200)).name,"确认出价")

    def test_missing_cost_never_uses_stale_amount_or_balance_to_grant_credit(self):
        m = self.opening(6000)
        self.assertIsNone(stable(m,shop(3,None)))
        self.assertIn("个人线索预算余 0",m.status)
        m = self.opening()
        self.assertIsNone(stable(m,dict(shop(3,None),wallet=None)))
        self.assertIn("余额未核实",m.status)
        self.assertIsNone(stable(m,dict(shop(3,None),wallet=2999)))
        m = Match(estimate,Mock())
        self.assertIsNone(stable(m,shop(3,None)))
        self.assertEqual(stable(m,shop(3,4000,True)).name,"继续")
        self.assertIsNone(stable(m,shop(4,None)))
        self.assertIn("无法核实",m.status)

    def test_manual_receipts_and_unconfirmed_auctions(self):
        m = Match(estimate, Mock(), clue_budget=3000)
        stable(m,shop(1,3000,True))
        won = receipt(1,3000,8203,1800)
        won["offers"][0]["won"] = False
        stable(m,won)
        self.assertEqual(m.costs.receipts,3000)
        won["offers"][0].update(won=True,who=0)
        stable(m,won)
        self.assertEqual(m.costs.receipts,3000)
        stable(m,receipt(1,4800,8203,1800))
        stable(m,receipt(1,4800,8203,1800))
        self.assertEqual(m.costs.receipts,4800)
        self.assertIsNone(stable(m,shop(2,4800)))
        self.assertEqual(m.reserved,0)

    def test_record_readability_without_recording_balance(self):
        data = metadata(dict(shop(3,None),wallet=123456789))
        self.assertFalse(data["spend_read"])
        self.assertTrue(data["balance_read"])
        self.assertNotIn("123456789",str(data))
        self.assertEqual(data["offers"][0]["purchase_limit"],1)
