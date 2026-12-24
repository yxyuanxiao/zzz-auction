"""Moving public prices, with a simulated desktop and no persistent collector."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from auction import predict
from auction.card_order import order_key, reprice
from .__main__ import live
from .session import Match
from .status import Monitor
from .test_public_bids import auction
from .test_session import purchase, stable


def market(a=2600, b=2200, **fields):
    frame = auction()
    for offer, price, step in zip(frame["offers"], (a, b), (2600, 2200)):
        offer.update(cost=price, bid=price-step or None)
    frame["offers"][0].update(fields)
    return frame


def estimate(state):
    rows = []
    for key in state["options"]:
        gain = {8205: 13000, 14001: 10000}.get(key, 0)
        price = state["costs"][str(key)]
        rows.append(dict(id=key, gain=gain, cost=price, score=gain-price, redundant=not gain))
    rows.sort(key=lambda r: order_key(r["score"], r["cost"], r["id"]))
    return dict(engine="math-test", median=2000000, bid_cap=1500000, warnings=[], ranking=rows)


class PublicPreviewTests(TestCase):
    def simulate(self, frames, play=False):
        self.predict = Mock(side_effect=estimate)
        match = Match(self.predict, Mock(), play=play, public_bid_cap=8000 if play else 0, clue_budget=0)
        stable(match, purchase())
        self.desk = Mock()
        self.desk.foreground.return_value = (1, 1, (0, 0, 1280, 720))
        self.desk.note = ""
        self.desk.abort.wait.side_effect = lambda _: self.desk.capture.call_count >= len(frames)
        self.desk.capture.side_effect = frames
        monitor = Monitor(play, False)
        self.events = []
        monitor.emit = lambda kind, value: self.events.append((kind, value))
        live(None, match, play, desk=self.desk, monitor=monitor)
        self.desk.click.assert_not_called()
        self.snapshots = [c for c in match.writer.call_args_list if c.kwargs.get("event") == "snapshot"]
        return [v for k, v in self.events if k == "public_preview"]

    def test_continuous_bidding_reorders_without_waiting_for_two_entire_frames(self):
        frames = [market(), market(), market(5200), market(5200, 4400), market(7800, 4400)]
        for f in frames:
            for o in f["offers"]:  # Manual mode does not read rival badges.
                o.pop("quote_verified")
                o["bid"] = None
        cards = self.simulate(frames)
        self.assertEqual([v["order"] for v in cards], [[1, 2], [2, 1], [1, 2], [2, 1]])
        self.assertEqual([v for k,v in self.events if k == "ready"], [True, False])
        self.assertEqual(self.predict.call_count, 2)  # purchase and first stable market
        self.assertEqual(len(self.snapshots), 2)
        self.assertEqual(self.snapshots[-1].args[2]["ranking"][0]["score"], 10400)
        self.assertEqual(cards[1]["cards"][0]["cost"], 2200)
        self.assertEqual(cards[1]["cards"][1]["score"], 7800)
        self.assertTrue(cards[1]["cards"][1]["estimate"])
        self.assertNotIn("cost", cards[1]["cards"][1])
        self.assertEqual(cards[2]["cards"][0]["cost"], 5200)
        self.assertEqual(self.desk.abort.wait.call_args_list[1].args, (.05,))

    def test_bound_capture_waits_between_packets_but_clears_on_loss_or_timeout(self):
        for last, note in ((.43, "窗口已最小化"), (.78, "")):
            with self.subTest(note=note), patch("automation.__main__.time.monotonic", return_value=0) as clock:
                match = Match(estimate, Mock(), play=False)
                stable(match, purchase())
                desk, binding = Mock(), Mock(note="")
                binding.target.return_value = (1, 1)
                frames = [(0, market()), (.05, None), (.16, market()), (.22, None),
                          (.32, market(5200)), (.38, None), (last, None)]
                def capture(*args):
                    when, frame = frames.pop(0)
                    clock.return_value = when
                    if not frames:
                        binding.note = note
                    return frame
                binding.capture.side_effect = capture
                desk.abort.wait.side_effect = lambda _: not frames
                events = []
                monitor = Monitor(False, False)
                monitor.emit = lambda k, v: events.append((clock.return_value, k, v))
                live(None, match, False, desk=desk, binding=binding, monitor=monitor)
                self.assertEqual([(t, v) for t,k,v in events if k == "ready"], [(.16, True), (.32, False)])
                self.assertEqual([(t, v and v["order"]) for t,k,v in events if k == "public_preview"],
                                 [(.16, [1, 2]), (.32, [2, 1]), (last, None)])
                desk.click.assert_not_called()

    def test_auction_opens_in_motion_without_a_stable_auction_snapshot(self):
        for play in (True, False):
            frames = [market(), market(5200), market(7800), market(10400)]
            values = self.simulate(frames, play)
            self.assertEqual(len(values), 3)
            self.assertTrue(all(v["initial"] for v in values))
            self.assertEqual(values[-1]["order"], [2] if play else [2, 1])
            self.assertEqual(len(self.snapshots), 1)
            self.assertEqual(self.predict.call_count, 2)
            self.assertTrue(all("cost" not in c for v in values for c in v["cards"]))

    def test_bad_slot_or_button_cannot_reuse_earlier_score_or_silence_neighbors(self):
        for change in (dict(cost=None), dict(cost=4700), dict(bid=5200), dict(locked=True),
                       dict(closing=True), dict(id=8106), dict(bid_enabled=False)):
            with self.subTest(change=change):
                values = self.simulate([market(), market(), market(5200, **change)])
                self.assertEqual(values[-1]["order"], [2])
                self.assertNotIn("score", next(c for c in values[-1]["cards"] if c["slot"] == 1))
        for interruption in (None, dict(stage="线索出价过低"), dict(market(), turn=2)):
            values = self.simulate([market(), market(), market(5200), interruption])
            self.assertIsNone(values[-1])
        values = self.simulate([market(), market(), market(5200, who=1)])
        self.assertFalse(values[-1]["order"])

    def test_preclick_change_updates_reference_but_never_arms_a_payment(self):
        # Read 3 is the paid action recheck. Keep changing prices after it.
        values = self.simulate([market(), market(), market(5200), market(7800),
                                market(10400, quote_verified=False), None], play=True)
        self.assertEqual(values[1]["order"], [2, 1])
        self.assertEqual(values[-2]["order"], [2])
        self.assertIsNone(values[-1])
        self.assertEqual(len(self.snapshots), 2)
        self.assertNotIn("wallet", str(values))

    def test_unverified_buttons_remain_reference_only_and_duplicates_have_no_order(self):
        frame = market()
        for o in frame["offers"]:
            o["quote_verified"] = False
        ambiguous = deepcopy(frame)
        ambiguous["offers"][0]["id"] = 14001
        values = self.simulate([frame]*3 + [ambiguous], play=True)
        self.assertEqual(values[0]["order"], [1, 2])
        self.assertTrue(all(c.get("estimate") for c in values[0]["cards"][:2]))
        self.assertFalse(values[-1]["order"])
        self.assertEqual(len(self.snapshots), 2)

    def test_stable_new_price_reuses_only_an_identical_board_and_preserves_old_rows(self):
        changed = dict(market(5200), stats=[dict(scope="全部", kind="件数", value=23)])
        self.simulate([market()]*2 + [market(5200)]*2 + [changed]*2)
        self.assertEqual(self.predict.call_count, 3)
        self.assertEqual(len(self.snapshots), 4)
        old, new = [c.args[2]["ranking"] for c in self.snapshots[1:3]]
        self.assertEqual((old[0]["cost"], old[0]["score"]), (2600, 10400))
        self.assertEqual([r["id"] for r in new], [14001, 8205, 8001])
        self.assertEqual(new[1]["cost"], 5200)

    def test_price_update_matches_full_math_and_refuses_changed_evidence(self):
        state = dict(round=2, room=50000, agent="叶瞬光", options=[8205, 14001, 8001],
                     costs={"8205": 2600, "14001": 2200, "8001": 1400})
        result = predict(state)
        original = deepcopy(result)
        raised = dict(state, costs={"8205": 7800, "14001": 4400, "8001": 1400})
        self.assertEqual(reprice(state, result, raised), predict(raised))
        self.assertEqual(result, original)
        for change in (dict(spent=3000), dict(round=3), dict(options=[8205, 14001]),
                       dict(known={"8205": 1}), dict(costs={"8205": None})):
            self.assertIsNone(reprice(state, result, dict(raised, **change)))
