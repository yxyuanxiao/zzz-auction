"""Upper-tail observation does not change the estimate or the policy."""
from copy import deepcopy
from unittest import TestCase

from auction import predict
from auction.collection import Collector, snapshot
from auction.tail_signal import note, scenario
from automation.session import Match
from automation.test_session import final, purchase, stable
from tools.tail_replay import observed

STATE = dict(room=50000, agent="叶瞬光", round=5)
RESULT = dict(median=4200000, low=2600000, high=5900000,
              upper_tail=dict(p75=5100000, share=.21))
ROW = dict(stage="最终拍卖", state=STATE, result=RESULT, last_clue_round=2)


class TailTests(TestCase):
    def test_inclusive_support_and_strict_context(self):
        self.assertEqual(scenario(2, .20, 5100000, 2600000, 4200000, 5900000), 5100000)
        self.assertIn("5,100,000", note(ROW))
        for patch in [dict(last_clue_round=3), dict(last_clue_round=None),
                      dict(stage="结算"), dict(state=dict(STATE, agent="雅")),
                      dict(state=dict(STATE, room=100000)), dict(state=dict(STATE, round=2))]:
            self.assertFalse(note(dict(ROW, **patch)))
        for patch in [dict(warnings=["低样本"]), dict(mode="算术锁价"),
                      dict(upper_tail=dict(p75=5100000, share=.199)),
                      dict(upper_tail=dict(p75=6100000, share=.5)), dict(upper_tail=None)]:
            self.assertFalse(note(dict(ROW, result=dict(RESULT, **patch))))

    def test_quote_never_adjusts_price_and_needs_confirmed_opponent(self):
        f = dict(highest=6250000, step=250000, leading=False)
        snap = dict(ROW, final=f, confirmed_bid=1500000)
        frozen = deepcopy(snap)
        self.assertIn('对手报价', note(snap))
        self.assertIn('5,100,000', note(snap))
        self.assertEqual(snap, frozen)
        for patch in [dict(highest=4500000), dict(leading=None), dict(step=500000),
                      dict(leading=True), dict(highest=1500000), dict(highest=6070000)]:
            self.assertNotIn('对手报价', note(dict(snap, final=dict(f, **patch))))

    def test_live_and_archive_context_without_beta_or_payment_effect(self):
        saved = []
        collector = Collector(persist=False)
        def collect(*args, **kw):
            row = collector(*args, **kw)
            saved.append(row)
            return row
        def original(state, **kw):
            result = predict(state, **kw)
            result.pop('upper_tail', None)
            return result
        control = Match(original, Collector(persist=False), max_bid=1500000)
        candidate = Match(predict, collect, max_bid=1500000)
        for frame in (purchase(2), final()):
            self.assertEqual(stable(control, frame), stable(candidate, frame))
        result = dict(candidate.result)
        self.assertIn('upper_tail', result)
        self.assertLessEqual(result['median'], result.pop('upper_tail')['p75'])
        self.assertEqual(result, control.result)
        row = snapshot(next(r for r in saved if r['stage'] == '最终拍卖'))
        self.assertEqual(row['last_clue_round'], 2)
        self.assertIn('upper_tail', row['result'])

    def test_first_quote_does_not_see_future_frames(self):
        def row(turn, stage, price):
            return dict(state=dict(STATE, round=turn), ts='12:34', stage=stage,
                        final=dict(leading=False, highest=price, step=250000), event='snapshot')
        first = row(5, '最终拍卖', 0)
        out = list(observed([row(2, '线索购买', 0), first, row(5, '最终拍卖', 6250000)]))
        self.assertEqual([f['turn'] for _, f in out], [2, 2])
        self.assertEqual([f['quote'] for _, f in out], [None, 6250000])
        self.assertIsNone(list(observed([first]))[0][1]['turn'])

    def test_report_does_not_use_future_prices_or_labels(self):
        from tools.tail_report import values, summary
        run = dict(m=4200000, lo=2600000, hi=5900000, mean=4400000, warn=False,
                   grid=[5100000]*101, mode='约束采样', joint=4100000, p=.21)
        frame = dict(turn=2, index=0, quote=None, sec=29)
        game = dict(frames=[frame], pred=[[run]], label={}, actual=5000000,
                    settled="2026-12-23T01:00")
        row, _ = values(game)
        changed = dict(game, actual=2000000, frames=[frame, dict(frame, sec=5, quote=6250000)])
        second, _ = values(changed)
        self.assertEqual(row['shown'], second['shown'])
        self.assertIsNone(row['late'])
        self.assertEqual(second['late'], [6250000, 5])
        result = summary(dict(games=[game, changed], seeds=[341]), split=1)
        self.assertEqual(result['groups']['全部']['triggers'], 2)
        self.assertEqual(result['groups']['全部']['caught'], 1)
        self.assertEqual(result['groups']['后段']['gain'], -900000)
