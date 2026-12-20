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
            self.assertEqual(settings.normal_bid, "p25")
            self.assertEqual(settings.low_sample_bid, "p50")
            self.assertEqual((settings.final_bid_mode, settings.minimum_bid_seconds), ("step", 8))
            self.assertEqual(settings.final_stop_seconds, 3)
            self.assertEqual(settings.public_stop_seconds, 3)
            self.assertFalse(path.exists())
            with self.assertRaises(FrozenInstanceError):
                settings.play = True

    def test_legacy_agent_and_invalid_agent(self):
        original = Settings(room="富豪场", games=0, flow=3, max_bid=1500000, record=False)
        data = asdict(original)
        self.assertEqual(data.pop("agent"), "叶瞬光")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text(json.dumps(data), encoding="utf8")
            self.assertEqual(load_settings(path), original)
            self.assertEqual(json.loads(path.read_bytes()), data)
            path.write_text(json.dumps(dict(data, agent="卡芙卡")), encoding="utf8")
            with self.assertRaises(ValueError):
                load_settings(path)

    def test_form_parse_limits(self):
        form = dict(asdict(Settings()), games="999", flow="3", clue_budget="100,000",
                    max_bid=" 20，000，000 ", public_bid_cap="20000000", opacity="65")
        self.assertEqual(Settings.from_form(form), Settings(
            games=999, flow=3, clue_budget=100_000, max_bid=20_000_000,
            public_bid_cap=20_000_000, opacity=65))
        self.assertEqual(form["clue_budget"], "100,000")

    def test_invalid_form(self):
        invalid = {
            "agent": ["卡芙卡", "雅", "", None, 5, ["叶瞬光"]],
            "room": ["", "其他场"], "play": [1, "0"], "record": ["true"], "topmost": [0], "dark": [1],
            "games": [True, "1.0", -1, "1000", ""], "opacity": [64, "101"], "flow": [0, 4],
            "clue_budget": [-1, "100,001", "12,00", "1e3", "9" * 5000],
            "max_bid": [4.0, -1, 20_000_001], "public_bid_cap": [-1, "20,000,001"],
            "normal_bid": [True, 37.5, None, [], {}, "", "pause", "p10", "P50", "p37_5"],
            "low_sample_bid": [True, 25, None, [], {}, "", "p37.5", "p75", "P50"],
            "final_bid_mode": [True, 0, None, [], {}, "", "manual", "MINIMUM"],
            "minimum_bid_seconds": [True, None, 2, "0", "61", "3.0", 8.0, ""],
            "final_stop_seconds": [True, None, -1, "0", "61", "2.0", 2.0, ""],
            "public_stop_seconds": [True, None, -1, "0", "61", "2.0", 2.0, ""],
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
                    play=play, record=record, room="富豪场", games=0, agent="叶瞬光",
                    clue_budget=15_000, max_bid=4_000_000 if play else 0,
                    public_bid_cap=5_000 if play else 0, public_stop_seconds=3, normal_bid="p25", low_sample_bid="p50",
                    final_bid_mode="step", minimum_bid_seconds=8, final_stop_seconds=3,
                    auto_match=play and flow != 1, convert_rewards=play and flow == 2))
        args = Settings(play=True, clue_budget=0).to_args()
        self.assertEqual((args.clue_budget, args.max_bid, args.public_bid_cap), (0, 0, 0))

    def test_round_trip(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "settings.json"
            settings = Settings(room="富豪场", games=0, max_bid=4_000_000, public_bid_cap=5_000,
                                flow=2, topmost=False, opacity=80, dark=True, low_sample_bid="p10",
                                final_bid_mode="minimum", minimum_bid_seconds=12, final_stop_seconds=2,
                                public_stop_seconds=5, normal_bid="p37.5")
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

    def test_normal_and_low_sample_strategies_are_independent(self):
        for normal, low, play in product(("p25", "p37.5", "p50"), ("pause", "p10", "p25", "p50"), (False, True)):
            with self.subTest(normal=normal, low=low, play=play):
                form = asdict(Settings(play=play, max_bid=3_000_000))
                args = Settings.from_form(dict(form, normal_bid=normal, low_sample_bid=low)).to_args()
                self.assertEqual((args.normal_bid, args.low_sample_bid), (normal, low))
                self.assertEqual(args.max_bid, 3_000_000 if play else 0)

    def test_legacy_normal_strategy_defaults_to_p25_without_rewriting_preferences(self):
        old = Settings(play=True, max_bid=5_000_000, public_bid_cap=8000, public_stop_seconds=1,
                       final_bid_mode="minimum", minimum_bid_seconds=5, final_stop_seconds=2,
                       low_sample_bid="p10")
        data = asdict(old)
        del data["normal_bid"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(data), encoding="utf8")
            self.assertEqual(load_settings(path), old)
            self.assertEqual(json.loads(path.read_text(encoding="utf8")), data)
            path.write_text(json.dumps(dict(data, normal_bid="p75")), encoding="utf8")
            with self.assertRaises(ValueError):
                load_settings(path)

    def test_legacy_configs_keep_existing_payment_rules_and_default_to_fixed_bids(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for strategy in ("p10", None):
                settings = Settings(play=True, max_bid=4_000_000, low_sample_bid=strategy or "p50")
                data = asdict(settings)
                if not strategy:
                    del data["low_sample_bid"]
                for key in ("normal_bid", "final_bid_mode", "minimum_bid_seconds", "final_stop_seconds", "public_stop_seconds"):
                    del data[key]
                path.write_text(json.dumps(data), encoding="utf8")
                self.assertEqual(load_settings(path), settings)
                self.assertEqual(json.loads(path.read_text(encoding="utf8")), data)
                for bad in (dict(data, final_bid_mode="minimum"), dict(data, minimum_bid_seconds=9)):
                    path.write_text(json.dumps(bad), encoding="utf8")
                    with self.assertRaises(ValueError):
                        load_settings(path)

    def test_saved_start_threshold_without_stop_uses_three_seconds(self):
        settings = Settings(play=True, max_bid=4_000_000, final_bid_mode="minimum", minimum_bid_seconds=7)
        data = asdict(settings)
        del data["final_stop_seconds"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(data), encoding="utf8")
            self.assertEqual(load_settings(path), settings)
            self.assertEqual(json.loads(path.read_text(encoding="utf8")), data)
            path.write_text(json.dumps(dict(data, final_stop_seconds=8)), encoding="utf8")
            with self.assertRaises(ValueError):
                load_settings(path)

    def test_public_stop_does_not_inherit_final_stop_or_change_payment_permission(self):
        settings = Settings(play=True, max_bid=4_000_000, public_bid_cap=8000,
                            final_bid_mode="minimum", minimum_bid_seconds=5, final_stop_seconds=2)
        data = asdict(settings)
        del data["public_stop_seconds"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps(data), encoding="utf8")
            self.assertEqual(load_settings(path), settings)
            self.assertEqual(json.loads(path.read_text(encoding="utf8")), data)
            path.write_text(json.dumps(dict(data, public_stop_seconds=0)), encoding="utf8")
            with self.assertRaises(ValueError):
                load_settings(path)
        for play, seconds in product((True, False), (1, 60)):
            args = Settings.from_form(dict(data, play=play, public_stop_seconds=str(seconds))).to_args()
            self.assertEqual((args.public_stop_seconds, args.final_stop_seconds), (seconds, 2))
            self.assertEqual(args.public_bid_cap, 8000 if play else 0)

    def test_minimum_bid_timer_interval_can_be_one_second_and_step_ignores_start(self):
        for mode, start, stop in (("minimum", 3, 3), ("minimum", 60, 60), ("minimum", 8, 1),
                                  ("step", 3, 60), ("step", 8, 2)):
            form = asdict(Settings(play=True, max_bid=3_000_000, final_bid_mode=mode))
            args = Settings.from_form(dict(form, minimum_bid_seconds=str(start),
                                           final_stop_seconds=str(stop))).to_args()
            self.assertEqual((args.minimum_bid_seconds, args.final_stop_seconds), (start, stop))
        with self.assertRaisesRegex(ValueError, "停止出价"):
            Settings(final_bid_mode="minimum", minimum_bid_seconds=8, final_stop_seconds=9)

    def test_method_and_timer_are_independent_of_payment_permission(self):
        for mode, seconds, play in product(("step", "minimum"), (3, 60), (False, True)):
            form = asdict(Settings(play=play, max_bid=3_000_000, final_bid_mode=mode))
            args = Settings.from_form(dict(form, minimum_bid_seconds=str(seconds))).to_args()
            self.assertEqual((args.final_bid_mode, args.minimum_bid_seconds), (mode, seconds))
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
