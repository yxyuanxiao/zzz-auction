"""Validated, local-only preferences shared by the panel and its collector."""
import argparse
from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from auction.bidding import DEFAULT_LOW_SAMPLE_BID, LOW_SAMPLE_BIDS


# IDs are shared with the interactive console and persisted in panel_settings.json.
# Keep the irreversible choice last on screen without renumbering stored choices.
FLOWS = {
    1: ("手动匹配", "自己匹配、准备、选物和返回，助手处理局内操作。"),
    3: ("自动匹配 · 自选物品", "自动准备、结算返回和下一局，获拍后等你选物。"),
    2: ("自动匹配 · 全部转币", "获拍后跳过选物，全部转为竞拍硬币，不可撤销。"),
}


_LIMITS = {
    "games": ("运行局数", 0, 999),
    "clue_budget": ("个人线索总预算", 0, 100_000),
    "max_bid": ("终拍出价上限", 0, 20_000_000),
    "public_bid_cap": ("公共线索每张上限", 0, 20_000_000),
    "flow": ("对局流程", 1, 3),
    "opacity": ("窗口不透明度", 65, 100),
}


@dataclass(frozen=True)
class Settings:
    play: bool = False
    record: bool = True
    room: str = "新贵场"
    games: int = 1
    clue_budget: int = 12_000
    max_bid: int = 0
    public_bid_cap: int = 0
    flow: int = 1
    topmost: bool = True
    opacity: int = 100
    dark: bool = False
    compact: bool = False
    low_sample_bid: str = DEFAULT_LOW_SAMPLE_BID

    def __post_init__(self):
        for flag in (self.play, self.record, self.topmost, self.dark, self.compact):
            if type(flag) is not bool:
                raise ValueError("自动操作、数据采集、窗口置顶和深色模式必须是开关值。")
        if self.room not in ("新贵场", "富豪场"):
            raise ValueError("场次请选择新贵场或富豪场。")
        if type(self.low_sample_bid) is not str or self.low_sample_bid not in LOW_SAMPLE_BIDS:
            raise ValueError("低样本终拍请选择暂停、P10、P25 或 P50。")
        for key, (label, low, high) in _LIMITS.items():
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{label}请填 {low:,} 到 {high:,} 之间的整数。")

    @classmethod
    def from_form(cls, form):
        """Parse complete form values. Reject a misplaced thousands separator."""
        _check_keys(form)
        data = dict(form)
        for key in _LIMITS:
            if isinstance(data[key], str):
                value = data[key].strip().replace("，", ",")
                if len(value) <= 16 and re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", value):
                    data[key] = int(value.replace(",", ""))
        return cls(**data)

    def to_args(self):
        """Preserve inactive preferences without authorizing any manual-mode payment."""
        return argparse.Namespace(
            play=self.play, record=self.record, room=self.room, games=self.games,
            # Match also checks this budget for manual personal-clue recommendations.
            clue_budget=self.clue_budget,
            low_sample_bid=self.low_sample_bid,
            max_bid=self.max_bid if self.play else 0,
            public_bid_cap=self.public_bid_cap if self.play else 0,
            auto_match=self.play and self.flow in (2, 3),
            convert_rewards=self.play and self.flow == 2,
        )


def _check_keys(data):
    if not isinstance(data, dict) or data.keys() != {f.name for f in fields(Settings)}:
        raise ValueError("设置项缺失或包含无法识别的选项。")


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("设置项重复。")
    return result


def load_settings(path):
    """Missing means first launch. Reject the entire file on any invalid field."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
        data = json.loads(text, object_pairs_hook=_unique_keys)
        if isinstance(data, dict):
            # Older panels persisted the same fields except for this strategy.
            data.setdefault("low_sample_bid", Settings.low_sample_bid)
        _check_keys(data)
        return Settings(**data)
    except FileNotFoundError:
        return Settings()
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError("无法读取或验证已保存的设置，请使用默认设置并重新核对。") from exc


def save_settings(path, settings):
    """Write only preferences and close the temporary file before replacing on Windows."""
    if type(settings) is not Settings:
        raise ValueError("只能保存已核实的面板设置。")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=path.name + ".",
                                suffix=".tmp", delete=False) as out:
            tmp = Path(out.name)
            json.dump(asdict(settings), out, ensure_ascii=False, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
