from dataclasses import FrozenInstanceError, asdict
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from panel_settings import Settings, load_settings, save_settings


class PanelSettingsTests(unittest.TestCase):
    def test_first_launch(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            settings = load_settings(path)
            self.assertEqual(settings, Settings())
            self.assertFalse(settings.play)
            self.assertTrue(settings.record)
            self.assertFalse(settings.dark)
            self.assertEqual(settings.low_sample_bid, "p50")
            self.assertFalse(path.exists())
            with self.assertRaises(FrozenInstanceError):
                settings.play = True

    def test_form_parse_limits(self):
        form = dict(asdict(Settings()), games="999", flow="3", clue_budget="100,000",
                    max_bid=" 20，000，000 ", public_bid_cap="20000000", opacity="65")
        self.assertEqual(Settings.from_form(form), Settings(
            games=999, flow=3, clue_budget=100_000, max_bid=20_000_000,
            public_bid_cap=20_000_000, opacity=65))
        self.assertEqual(form["clue_budget"], "100,000")

    def test_invalid_form(self):
        invalid = {
            "room": ["", "其他场"], "play": [1, "0"], "record": ["true"], "topmost": [0], "dark": [1],
            "games": [True, "1.0", -1, "1000", ""], "opacity": [64, "101"], "flow": [0, 4],
            "clue_budget": [-1, "100,001", "12,00", "1e3", "9" * 5000],
            "max_bid": [4.0, -1, 20_000_001], "public_bid_cap": [-1, "20,000,001"],
            "low_sample_bid": [True, 25, None, [], {}, "", "p75", "P50"],
        }
        form = asdict(Settings())
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    Settings.from_form({**form, key: value})
        with self.assertRaises(ValueError):
            Settings.from_form({"play": True})
        with self.assertRaises(ValueError):
            Settings.from_form(dict(form, unknown=1))

    def test_collector_args(self):
        for play, record, flow in product((True, False), (True, False), (1, 2, 3)):
            with self.subTest(play=play, record=record, flow=flow):
                settings = Settings(play=play, record=record, room="富豪场", games=0,
                                    max_bid=4_000_000, public_bid_cap=5_000, flow=flow, clue_budget=15_000)
                self.assertEqual(vars(settings.to_args()), dict(
                    play=play, record=record, room="富豪场", games=0,
                    clue_budget=15_000, max_bid=4_000_000 if play else 0,
                    public_bid_cap=5_000 if play else 0, low_sample_bid="p50",
                    auto_match=play and flow != 1, convert_rewards=play and flow == 2))
        args = Settings(play=True, clue_budget=0).to_args()
        self.assertEqual((args.clue_budget, args.max_bid, args.public_bid_cap), (0, 0, 0))

    def test_round_trip(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "settings.json"
            settings = Settings(room="富豪场", games=0, max_bid=4_000_000, public_bid_cap=5_000,
                                flow=2, topmost=False, opacity=80, dark=True, low_sample_bid="p10")
            save_settings(path, settings)
            raw = path.read_text(encoding="utf-8")
            self.assertIn("富豪场", raw)
            self.assertEqual(json.loads(raw), asdict(settings))
            self.assertEqual(load_settings(path), settings)
            save_settings(path, Settings())
            self.assertEqual(load_settings(path), Settings())
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_legacy_file_only_migrates_missing_bid_strategy(self):
        settings = Settings(play=True, max_bid=4_000_000, flow=2, public_bid_cap=6000, opacity=75)
        legacy = asdict(settings)
        del legacy["low_sample_bid"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(load_settings(path), settings)
            self.assertEqual(json.loads(path.read_text(encoding="utf8")), legacy)
            with self.assertRaises(ValueError):
                Settings.from_form(legacy)
            for invalid in (dict(legacy, low_sample_bid=None), dict(legacy, extra=1),
                            {k:v for k,v in legacy.items() if k != "max_bid"}):
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_settings(path)

    def test_manual_and_auto_pass_selected_low_sample_bid(self):
        for strategy, play in product(("pause", "p10", "p25", "p50"), (False, True)):
            with self.subTest(strategy=strategy, play=play):
                form = asdict(Settings(play=play, max_bid=3_000_000))
                args = Settings.from_form(dict(form, low_sample_bid=strategy)).to_args()
                self.assertEqual(args.low_sample_bid, strategy)
                self.assertEqual(args.max_bid, 3_000_000 if play else 0)

    def test_invalid_file_never_partially_restores_automation(self):
        data = asdict(Settings(play=True, flow=2, max_bid=1_000_000))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for raw in ("{", "null", "[]", '{"play": true}', json.dumps(dict(data, games="1")),
                        json.dumps(dict(data, record=1)), json.dumps(dict(data, opacity=60)),
                        json.dumps(dict(data, match_id=3)), '{"play": false,' + json.dumps(data)[1:]):
                with self.subTest(raw=raw):
                    path.write_text(raw, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "默认设置"):
                        load_settings(path)

    def test_failed_replace_keeps_previous_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            save_settings(path, Settings())
            with patch.object(Path, "replace", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    save_settings(path, Settings(play=True))
            self.assertEqual(load_settings(path), Settings())
            self.assertEqual(list(path.parent.iterdir()), [path])
