"""Live clue rows keep their geometry and discard unverified prices."""
import os
from unittest import TestCase
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QLabel

from panel_live_clues import LiveClues
from panel_settings import Settings
from panel_views import Views
from panel_widgets import DARK, LIGHT, Page, style


class LiveClueTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.app = QApplication.instance() or QApplication([])

    def test_prices_and_scores_clear_without_replacing_or_moving_rows(self):
        ui = Views()
        ui.settings = Settings(play=True, public_bid_cap=8000)
        offer = dict(id=8205, slot=2, cost=2600, quote_verified=True)
        ranking = [dict(id=8205, cost=2600, gain=4400, score=1800),
                   dict(id=8301, redundant=True, reason="已知总价")]
        frame = dict(stage="线索拍卖", result=dict(ranking=ranking), offers=[offer])
        for width, ui.c in ((414, LIGHT), (620, DARK)):
            page = Page()
            self.addCleanup(page.close)
            page.setStyleSheet(style(ui.c))
            page.resize(width-2, 300)
            card = LiveClues(ui)
            page.stack.addWidget(card)
            page.show()

            def refresh(snap, current=True):
                card.refresh(snap, current)
                self.app.processEvents()
                return " ".join(w.text() for w in card.findChildren(QLabel))

            text = refresh(frame)
            for value in ("线索优先级", "2 号", "+1,800", "2,600", "已知总价", "8,000"):
                self.assertIn(value, text)
            labels = card.findChildren(QLabel)
            positions = [w.y() for w in labels]
            height = card.height()
            for changed in (None, dict(cost=None), dict(cost=5200), dict(quote_verified=False),
                            dict(slot=None), dict(leading=True), dict(confirmed=True)):
                text = refresh(dict(frame, offers=[dict(offer, **changed)]) if changed else frame,
                               current=bool(changed))
                self.assertNotIn("+1,800", text)
                self.assertNotIn("2,600", text)
                if not changed:
                    self.assertNotIn("线索优先级", text)
                    self.assertNotIn("已知总价", text)
                    self.assertNotIn("8,000", text)
                self.assertEqual(labels, card.findChildren(QLabel))
                self.assertEqual([w.y() for w in labels], positions)
                self.assertEqual(card.height(), height)
                self.assertTrue(all(card.rect().contains(w.geometry()) for w in labels))
            self.assertIn("+1,800", refresh(frame))
