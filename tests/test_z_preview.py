"""Preview-only grade evidence must never be a receipt or a hard filter."""
import unittest

import numpy as np

from auction import predict
from auction.catalog import MASK, PAD
from auction.collection import Collector
from auction.evidence import Evidence
from auction.metadata import CLUES
from auction.sampling import _score
from auction.z_preview import weight_preview
from automation.session import Match
from automation.test_session import final, purchase, stable
from automation.z_preview import mark_z_preview, z_preview


def preview(card, **kwargs):
    offer = dict(id=card, text=CLUES[card]['preview'], red_clue_visible=True,
                 slot=1, cost=3000, buy_enabled=True)
    offer.update(kwargs)
    mark_z_preview(offer)
    offer.pop('text')
    return offer


class PreviewReadTests(unittest.TestCase):
    def test_only_exact_unresolved_titles(self):
        for key in CLUES:
            self.assertEqual(bool(preview(key).get('z_preview')), key in (3005, 8105, 8206, 8305, 8504))
        self.assertTrue(preview(8206, text='所有 Z 级藏品的总数量为？件。')['z_preview'])
        for text in ('所有乙级藏品的总数量为？件。', '所有Z级藏品的总数量为2件。', CLUES[8105]['preview'], None):
            self.assertNotIn('z_preview', preview(8206, text=text))
        self.assertNotIn('z_preview', preview(8206, red_clue_visible=False))

    def test_shop_and_public_previews(self):
        offer = preview(8206)
        frame = dict(stage='线索购买', offers=[offer])
        self.assertTrue(z_preview(frame))
        self.assertFalse(z_preview(dict(frame, stage='公共线索')))
        self.assertFalse(z_preview(dict(frame, stage='线索拍卖')))
        self.assertTrue(z_preview(dict(stage='线索拍卖', offers=[dict(offer, bid_enabled=True)])))
        for field in ('obtained', 'won', 'locked', 'closing', 'who'):
            self.assertFalse(z_preview(dict(frame, offers=[dict(offer, **{field: True})])))
        exhausted = dict(buy_enabled=False, locked=True, remaining_purchases=0)
        self.assertTrue(z_preview(dict(frame, offers=[preview(8105, **exhausted)])))
        self.assertFalse(z_preview(dict(frame, offers=[preview(3005, **exhausted)])))

    def test_match_persists_only_stable_preview_without_receipt(self):
        def estimate(_):
            return dict(median=2000000, bid_cap=1500000, warnings=[], ranking=[])

        writer = Collector(persist=False)
        m = Match(estimate, writer)
        f = purchase()
        f['offers'][2] = preview(8206, slot=3)
        m.observe(f)
        stable(m, purchase())
        self.assertNotIn('z_preview', m.state)
        stable(m, f)
        self.assertTrue(m.state['z_preview'])
        self.assertIn(8206, m.state['options'])
        self.assertNotIn('8206', m.state['known'])
        self.assertNotIn(8206, m.state.get('revealed_ids', []))
        stable(m, final())
        self.assertTrue(m.state['z_preview'])
        self.assertTrue(writer(m.match_id, m.state, m.result)['state']['z_preview'])
        fresh = Match(estimate, Collector(persist=False))
        stable(fresh, purchase())
        self.assertNotIn('z_preview', fresh.state)


class PreviewWeightTests(unittest.TestCase):
    def setUp(self):
        s, z = (int(np.flatnonzero(MASK[q])[0]) for q in ('S', 'Z'))
        self.board = np.asarray([[s, PAD], [z, PAD], [z, z]])

    def test_log_bonus_once_per_hypothesis_across_score_batches(self):
        e = Evidence(dict(room=50000, z_preview=True))
        before = np.zeros(3)
        after = np.zeros(3)
        _score(Evidence(dict(room=50000)), self.board, before)
        _score(e, self.board[:2], after[:2])
        _score(e, self.board[2:], after[2:])
        np.testing.assert_allclose(np.exp(after-before), [1, 2, 2])
        self.assertEqual(sum('专属卡' in text for text in e.deductions), 1)
        self.assertNotIn('Z', e.groups)
        self.assertNotIn('Z', e.counts)

    def test_unverified_options_other_rooms_and_hard_evidence_take_precedence(self):
        for state in (dict(z_preview=False, options=[8206]), dict(z_preview='true'),
                      dict(room=100000), dict(known={8001: 'S'}), dict(known={8001: 'Z'}),
                      dict(known={8206: 0}), dict(known={8206: 1}), dict(items=[dict(q='Z')]),
                      dict(known={8201: 1}, items=[dict(q='S')])):
            e = Evidence(dict({'z_preview': True, 'room': 50000}, **state))
            w = np.zeros(3)
            weight_preview(e, self.board, w)
            np.testing.assert_array_equal(w, np.zeros(3))
            self.assertFalse(any('专属卡' in text for text in e.deductions))

    def test_z_statistics_remain_purchasable(self):
        result = predict(dict(z_preview=True, options=[8105, 8206, 8305, 8504]), samples=512)
        self.assertTrue(any('专属卡' in s for s in result['deductions']))
        self.assertEqual(len(result['ranking']), 4)
        self.assertFalse(any(row['redundant'] for row in result['ranking']))
