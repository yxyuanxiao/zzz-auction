"""Offline receipt and board-association checks, without touching game inputs."""
import unittest

from auction.collection import Collector, _gain, snapshot
from auction.metadata import CLUES
from .extremes import AREA, PRICE, extreme_receipt
from .session import Match
from .test_session import purchase, stable


BOX = dict(x=7, y=2, w=3, h=2)


def estimate(state):
    return dict(median=2_000_000, bid_cap=1_000_000, warnings=[], ranking=[])


def shop(card=15001, turn=1):
    before = dict(purchase(turn), unobscured=True)
    before['offers'][1]['id'] = card
    after = dict(before, spent=3000, extreme_card=card, marks=[*before['marks'], BOX.copy()],
                 offers=[dict(o, obtained=o['slot'] == 2, remaining_purchases=0, buy_enabled=False)
                         for o in before['offers']])
    return before, after


class ExtremeTests(unittest.TestCase):
    def setUp(self):
        self.match = Match(estimate, Collector(persist=False))

    def test_exact_text_and_verified_receipt_are_both_required(self):
        for key, data in CLUES.items():
            title = data['text']
            frame = dict(stage='公共线索', confirmed_text=[title])
            self.assertEqual(extreme_receipt(frame), key if key in AREA + PRICE else None)
        title = CLUES[15003]['text']
        card = dict(id=15003, text=title, obtained=True)
        frame = dict(stage='线索购买', offers=[card], confirmed_text=[title])
        self.assertEqual(extreme_receipt(frame), 15003)
        self.assertIsNone(extreme_receipt(dict(frame, confirmed_text=[])))
        for bad in [dict(obtained=False), dict(buy_enabled=True), dict(remaining_purchases=1),
                    dict(text=title[:-4]), dict(id=16001)]:
            self.assertIsNone(extreme_receipt(dict(frame, offers=[dict(card, **bad)])))
        for won, who in ((True, 1), (True, 2), (False, 1)):
            bid = dict(frame, stage='线索拍卖', offers=[dict(card, who=who, won=won)])
            self.assertEqual(extreme_receipt(bid), 15003 if won and who == 1 else None)

    def test_receipt_before_animation_ties_and_snapshot(self):
        m = self.match
        before, after = shop()
        stable(m, before)
        first = m.state
        stable(m, dict(after, marks=before['marks']))
        m.observe(after)
        self.assertNotIn('extremes', m.state)
        stable(m, after)
        self.assertNotIn('extremes', first)
        witness = dict(BOX, kind='area', clue=15001)
        self.assertEqual(m.state['extremes'], [witness])
        self.assertEqual(_gain(first, dict(state=m.state))['extremes'], [witness])
        other = dict(BOX, x=9, y=6)
        before, after = shop(turn=2)
        before.update(spent=3000, marks=[*before['marks'], BOX])
        after.update(spent=6000, marks=[*before['marks'], other])
        stable(m, before)
        stable(m, after)
        stable(m, after)
        stored = m.writer(m.match_id, m.state, m.result)
        self.assertEqual(snapshot(stored)['state']['extremes'], [witness, dict(witness, **other)])
        self.assertNotIn('extreme_card', stored)
        another = Match(estimate, Collector(persist=False))
        stable(another, after)
        self.assertNotIn('extremes', another.state)

    def test_no_inference_from_ambiguous_or_obscured_boards(self):
        before, after = shop()
        other = dict(BOX, x=9, y=6)
        for first, last in (
            (dict(before, unobscured=False), after), (before, dict(after, unobscured=False)),
            (before, dict(after, own_category_banner=True)), (before, dict(after, turn=2)),
            (before, dict(after, marks=[*after['marks'], other])),
            (before, dict(after, marks=[BOX, other])),
            (before, dict(after, marks=[dict(before['marks'][0], q='A'), BOX])),
            (before, dict(after, revealed_ids=[1001])),
            (before, dict(after, extreme_card=None)),
            (before, dict(after, marks=[*after['marks'], dict(other, w=0, h=0, q='S',
                                                             confirmed_dashed=True)]))
        ):
            m = Match(estimate, Collector(persist=False))
            stable(m, first)
            stable(m, last)
            self.assertNotIn('extremes', m.state)

    def test_auction_winner_moves_to_first_slot_and_reveals_existing_item(self):
        m = self.match
        stable(m, purchase())
        before = dict(stage='线索拍卖', turn=1, unobscured=True, marks=[BOX],
                      offers=[dict(slot=2, id=16006, who=1, won=False)])
        stable(m, before)
        self.assertNotIn('extremes', m.state)
        after = dict(before, extreme_card=16006, marks=[dict(BOX, cat='战术装备')],
                     offers=[dict(slot=1, id=16006, who=1, won=True)])
        stable(m, after)
        self.assertEqual(m.state['extremes'], [dict(BOX, kind='price', clue=16006)])

    def test_public_clue_requires_completed_personal_baseline(self):
        before, after = shop()
        public = dict(stage='公共线索', turn=1, unobscured=True, extreme_card=15007,
                      marks=after['marks'], spent=3000)
        for elapsed in (0, 1, 2):
            m = Match(estimate, Collector(persist=False))
            closed = dict(after, marks=before['marks'], can_continue=True, extreme_card=None)
            stable(m, closed)
            stable(m, dict(closed, shop_seconds=closed['shop_seconds']-elapsed))
            stable(m, public)
            self.assertEqual('extremes' in m.state, elapsed >= 2)

    def test_conflict_removes_inference_only_and_keeps_payment_paused(self):
        def conflict(state):
            if state.get('extremes'):
                raise ValueError('maximum incompatible')
            return estimate(state)

        m = self.match
        m.predict = conflict
        before, after = shop()
        stable(m, before)
        stable(m, after)
        self.assertTrue(m.extremes.rejected)
        self.assertNotIn('extremes', m.state)
        self.assertEqual(m.state['items'], after['marks'])
        stable(m, dict(after, stage='最终拍卖'))
        self.assertIn('极值卡', m.result['warnings'][0])
        self.assertEqual(m.result['bid_cap'], 0)

    def test_other_model_errors_are_not_silenced(self):
        before, after = shop()
        stable(self.match, before)

        def invalid(state):
            raise ValueError('其他数值冲突')
        self.match.predict = invalid
        stable(self.match, after)
        self.assertFalse(self.match.extremes.rejected)
        self.assertIn('其他数值冲突', self.match.status)
        self.assertIsNone(self.match.result)
