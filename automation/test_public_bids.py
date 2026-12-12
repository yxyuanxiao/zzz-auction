"""No real clicks. The OCR responses and all auction states are synthetic."""
from unittest import TestCase
from unittest.mock import Mock

from auction.metadata import CLUES
from .public_bids import PublicBids, verify_quotes
from .session import Match, metadata
from .test_session import purchase, stable


def listing(slot, clue, cost):
    return dict(slot=slot, id=clue, cost=cost, who=0, bid=None, bid_enabled=True,
                locked=False, closing=False, obtained=False, won=False, quote_verified=True)


def auction():
    return dict(stage="线索拍卖", turn=1, shop_seconds=10, wallet=1_000_000, spent=3000,
                roles=["叶瞬光"], offers=[listing(1,8205,2600), listing(2,14001,2200),
                                        listing(3,8001,1400)])


def ranking(cost=2600, score=50000):
    return dict(warnings=[], ranking=[dict(id=8205, cost=cost, score=score, redundant=False)])


class PublicBidTests(TestCase):
    def test_first_choice_already_over_budget_uses_positive_runner_up(self):
        b = PublicBids(5000,50000)
        r = ranking()
        r["ranking"].append(dict(id=14001,cost=2200,score=100))
        self.assertEqual(b.choose(auction(),r,1),(2,14001,2200))
        self.assertFalse(b.attempts)

    def test_over_budget_selects_next_verified_positive_card(self):
        # Elite room. The highest score among alternatives is not a safe
        # button until the next-price read is independently verified.
        b = PublicBids(5000,50000)
        b.acknowledge(1,1,8001,2800)
        f = auction()
        f["offers"] = [listing(1,8001,5600),listing(2,2404,1800),listing(3,7006,1800)]
        f["offers"][0]["bid"] = 4200
        f["offers"][2]["quote_verified"] = False
        r = dict(ranking=[dict(id=8001,cost=5600,score=59259),
                          dict(id=7006,cost=1800,score=12854),dict(id=2404,cost=1800,score=12021)])
        self.assertEqual(b.choose(f,r,1),(2,2404,1800))
        self.assertIn("改拍 2 号",b.note)
        self.assertEqual(b.attempts[1],(1,8001,2800))
        f["offers"][2]["quote_verified"] = True
        self.assertEqual(b.choose(f,r,1),(3,7006,1800))
        r["ranking"][1]["redundant"] = True
        r["ranking"][2]["score"] = 1
        self.assertEqual(b.choose(f,r,1),(2,2404,1800))
        for score in (0,-1):
            r["ranking"][2]["score"] = score
            self.assertIsNone(b.choose(f,r,1))
            self.assertIn("跳过",b.note)

    def test_no_switch_until_outbid_and_budget_exceeded(self):
        b = PublicBids(12000,50000)
        b.acknowledge(1,1,8205,2600)
        f = auction()
        r = ranking(7800,5000)
        r["ranking"].append(dict(id=14001,cost=2200,score=100000))
        old = f["offers"][0]
        self.assertIsNone(b.choose(f,r,1))
        old.update(bid=2600,cost=5200)
        self.assertIsNone(b.choose(f,r,1))
        old.update(bid=5200,cost=7800)
        self.assertEqual(b.choose(f,r,1),(1,8205,7800))
        # At 10,400 the next quote fits, but there is no room for the extra tick.
        old.update(bid=7800,cost=10400)
        r["ranking"][0]["cost"] = 10400
        self.assertEqual(b.choose(f,r,1),(2,14001,2200))
        for change in (dict(quote_verified=False),dict(cost=10401),dict(id=None),
                       dict(who=1),dict(bid=None),dict(id=14001),dict(bid_enabled=False)):
            f["offers"][0] = dict(old,**change)
            self.assertIsNone(b.choose(f,r,1))

    def test_switch_order_uses_net_scores_and_all_card_checks(self):
        b = PublicBids(5400,50000)
        b.acknowledge(1,1,8205,2600)
        f = auction()
        f["offers"][0].update(bid=5200,cost=7800)
        r = dict(ranking=[dict(id=8001,cost=1400,score=2900),dict(id=14001,cost=2200,score=3000)])
        self.assertEqual(b.choose(f,r,1),(2,14001,2200))
        for change in (dict(locked=True),dict(quote_verified=False),dict(bid_enabled=False),
                       dict(closing=True),dict(cost=4400,bid=2200)):
            offers = list(f["offers"])
            offers[1] = dict(offers[1],**change)
            self.assertEqual(b.choose(dict(f,offers=offers),r,1),(3,8001,1400))
        self.assertEqual(b.choose(dict(f,wallet=4000),r,1),(3,8001,1400))
        self.assertIsNone(b.choose(dict(f,wallet=2799),r,1))
        self.assertIsNone(b.choose(dict(f,shop_seconds=2),r,1))
        self.assertIsNone(b.choose(f,dict(r,warnings=["复核"]),1))
        r["ranking"][0]["reason"] = "可由其他线索推导"
        r["ranking"][1]["cost"] = 4400
        self.assertIsNone(b.choose(f,r,1))

    def test_second_outbid_can_switch_again_but_not_back_to_old_card(self):
        b = PublicBids(5400,50000)
        f = auction()
        r = dict(ranking=[dict(id=8205,cost=2600,score=9000),dict(id=14001,cost=2200,score=7000),
                          dict(id=8001,cost=1400,score=4000)])
        b.acknowledge(1,1,8205,2600)
        f["offers"][0].update(bid=5200,cost=7800)
        self.assertEqual(b.choose(f,r,1),(2,14001,2200))
        b.acknowledge(1,2,14001,2200)
        self.assertIsNone(b.choose(f,r,1))
        f["offers"][0] = listing(1,8205,2600)  # stale frame with a cheaper quote
        f["offers"][1].update(bid=4400,cost=6600)
        self.assertEqual(b.choose(f,r,1),(3,8001,1400))
        b.acknowledge(1,3,8001,1400)
        f["offers"][2].update(bid=1400,who=1,won=True)
        self.assertIsNone(b.choose(f,r,1))
        f["offers"][2].update(bid=4200,cost=5600,who=0,won=False)
        self.assertIsNone(b.choose(f,r,1))
        self.assertEqual(b.choose(dict(auction(),turn=2),r,2),(1,8205,2600))

    def test_per_card_cap_and_one_step_headroom(self):
        f = auction()
        for cap in (0, 2599, 2600, 5199):
            self.assertIsNone(PublicBids(cap,50000).choose(f,ranking(),1))
        policy = PublicBids(5200,50000)
        self.assertEqual(policy.choose(f,ranking(),1), (1,8205,2600))
        self.assertIsNone(policy.choose(dict(f,wallet=5199),ranking(),1))
        self.assertIsNone(policy.choose(f,ranking(score=2600),1))
        self.assertIsNone(policy.choose(f,ranking(cost=5200),1))
        self.assertIsNone(PublicBids(20000,100000).choose(f,ranking(),1))
        f["offers"][0].update(cost=15000,bid=10000)
        self.assertEqual(PublicBids(20000,100000).choose(f,ranking(15000),1), (1,8205,15000))

    def test_rejects_uncertain_or_unavailable_offers(self):
        b = PublicBids(100000,50000)
        for change in (dict(stage="公共线索"),dict(turn=2),dict(offers=[]),dict(shop_seconds=None),
                       dict(shop_seconds=2),dict(wallet=None),dict(spent=None)):
            self.assertIsNone(b.choose(dict(auction(),**change),ranking(),1))
        for change in (dict(cost=None),dict(cost=True),dict(id=None),dict(bid_enabled=False),
                       dict(locked=True),dict(quote_verified=False),dict(closing=True),
                       dict(cost=5200,bid=None),dict(cost=5200,bid=1500),dict(cost=5200,bid=5200)):
            f = auction()
            f["offers"][0].update(change)
            self.assertIsNone(b.choose(f,ranking(change.get("cost",2600)),1))
        for change in (dict(won=True),dict(who=1),dict(obtained=True),dict(id=8205),dict(slot=1)):
            f = auction()
            f["offers"][2].update(change)
            self.assertIsNone(b.choose(f,ranking(),1))
        self.assertIsNone(b.choose(auction(),dict(ranking(),warnings=["请复核"]),1))
        result = ranking()
        result["ranking"][0]["redundant"] = True
        self.assertIsNone(b.choose(auction(),result,1))

    def test_best_net_and_confirmed_outbid_only(self):
        b = PublicBids(12000,50000)
        f = auction()
        r = ranking()
        r["ranking"].append(dict(id=14001,cost=2200,score=49900))
        self.assertEqual(b.choose(f,r,1), (2,14001,2200))
        b.acknowledge(1,2,14001,2200)
        self.assertIsNone(b.choose(f,r,1))
        f["offers"][1].update(bid=2200,cost=4400)
        r["ranking"][1].update(cost=4400)
        self.assertIsNone(b.choose(f,r,1))
        f["offers"][1].update(bid=4400,cost=6600)
        r["ranking"][1].update(cost=6600)
        self.assertEqual(b.choose(f,r,1), (2,14001,6600))
        b.acknowledge(1,2,14001,6600)
        self.assertIsNone(b.choose(f,r,1))
        self.assertEqual(b.choose(dict(f,turn=2),ranking(),2), (1,8205,2600))

    def test_over_cap_receipt_disables_automatic_bids_for_match(self):
        b = PublicBids(8000,50000)
        b.acknowledge(1,1,8205,5200)
        f = auction()
        f["offers"][0].update(who=1,bid=10400,cost=13000,obtained=True)
        b.observe(f,1)
        self.assertIn("超过上限",b.warning)
        self.assertIsNone(b.choose(dict(auction(),turn=2),ranking(),2))
        self.assertIsNotNone(PublicBids(8000,50000).choose(auction(),ranking(),1))

    def test_reordered_receipt_with_only_next_quote_can_stop_bids(self):
        b = PublicBids(8000,50000)
        b.acknowledge(1,3,8205,5200)
        f = auction()
        f["offers"][0].update(who=1,cost=13000,won=True,obtained=True)
        b.observe(f,1)
        self.assertIn("超过上限",b.warning)

    def test_match_click_ack_is_distinct_from_purchase_and_confirmation(self):
        def predict(state):
            return dict(ranking(state["costs"].get("8205",3000)),median=1000000,bid_cap=500000)
        log = Mock()
        m = Match(predict,log,clue_budget=0,public_bid_cap=12000)
        self.assertIsNone(stable(m,purchase()))
        f = auction()
        bid = stable(m,f)
        self.assertTrue(bid.automatable)
        self.assertEqual((bid.name,bid.x,bid.y,bid.cost),("线索竞价",1128,319,2600))
        m.acknowledge(bid)
        self.assertEqual(m.reserved,0)
        self.assertEqual(log.call_args.kwargs["selected_cost"],2600)
        self.assertFalse(metadata(f)["confirmed_clues"])
        self.assertIsNone(stable(m,f))
        f["offers"][0].update(cost=7800,bid=5200)
        self.assertEqual(stable(m,f).cost,7800)


class QuoteRecognitionTests(TestCase):
    def setUp(self):
        import numpy as np
        self.image = np.zeros((800,1280,3),np.uint8)
        self.image[310:316,937:940] = (220,140,25)
        self.offers = auction()["offers"]
        self.offers[0].update(cost=5200)
        self.offers[1]["bid_enabled"] = self.offers[2]["bid_enabled"] = False
        self.reader = Mock()
        self.market = [dict(o) for o in self.offers]
        self.market[0].update(who=2, bid=2600, bidders=[2,4])
        self.reader.evidence.offers.return_value = self.market
        self.reads = [("2,600",.92),(CLUES[8205]["preview"],.98),("竞价",.95),("5,200",.93)]

    def verify(self):
        self.reader.reader.read.side_effect = self.reads
        verify_quotes(self.image,self.reader,self.offers)
        return self.offers[0]["quote_verified"]

    def test_separate_ocr_and_no_rival_identity_in_result(self):
        self.assertTrue(self.verify())
        self.assertEqual(self.offers[0]["bid"],2600)
        self.assertEqual(self.offers[0]["who"],0)
        self.assertNotIn("bidders",self.offers[0])
        self.assertFalse(self.offers[1]["quote_verified"])

    def test_conflicting_reads_fail_closed(self):
        for index,text in enumerate(("260","误读线索","购买","5,20")):
            old = self.reads[index]
            self.reads[index] = (text,1.0)
            self.assertFalse(self.verify())
            self.reads[index] = old
        self.market[2]["who"] = 1
        self.assertFalse(self.verify())
        self.market[2]["who"] = 0
        self.image[:] = 0
        self.assertFalse(self.verify())
