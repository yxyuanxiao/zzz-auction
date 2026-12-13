"""Read-only Beta forecasts. None of these values enter math, ranks or clicks."""
import json
from pathlib import Path

from .metadata import AGENTS, DATA, ROOMS, ROOT

VERSION = 2
MAX_MODEL_BYTES = 2_000_000
ERRORS = (ArithmeticError, ValueError, KeyError, TypeError, IndexError, AttributeError,
          ImportError, RecursionError, MemoryError, OSError)


def model_path(room, agent):
    if room not in ROOMS or agent not in AGENTS:
        raise ValueError("未知场次或代理人")
    return ROOT / "local" / f"beta-{room}-{agent}.json"


def unavailable(reason):
    return dict(status="unavailable", reason=reason, support=0)


class Beta:
    def __init__(self, room, agent, hidden=None, history=None):
        self.profile = room, agent
        self.hidden = hidden or {}
        self.history = history
        self._pending = None

    @classmethod
    def live(cls, room, agent, archive=None):
        # Defer model I/O until the estimator has a usable board. Matching,
        # OCR failures and alternative predictors do not need a model.
        model = cls(room, agent)
        model._pending = dict(archive=archive)
        return model

    @classmethod
    def load(cls, room, agent, *, path=None, archive=None):
        """Load coefficients only in no-record mode. Never rebuild any dataset."""
        hidden, history = {}, None
        try:
            source = model_path(room, agent) if path is None else Path(path)
            if source.stat().st_size <= MAX_MODEL_BYTES:
                data = json.loads(source.read_bytes())
                if (data["version"] == VERSION and data["catalog"] == DATA["version"]
                        and (data["room"], data["agent"]) == (room, agent)):
                    hidden = data["hidden"]
                    history = {}
                    for turn, points in data["confidence"].items():
                        # Serialized RBF centres carry no match IDs or boards.
                        for x, error in points:
                            if (len(x) != 4 or not all(type(v) in (int, float) and
                                    0 <= v < 1e6 for v in (*x, error))):
                                raise ValueError("invalid confidence model")
                        history[room, agent, int(turn)] = dict(enumerate(points))
        except ERRORS:
            hidden, history = {}, None
        if archive is not None:
            try:
                from .confidence_beta import load
                history = load(archive)
            except ERRORS:
                pass
        return cls(room, agent, hidden, history)

    def estimate(self, state, result, evidence, board, parts):
        if self._pending is not None:
            model = self.load(*self.profile, **self._pending)
            self.hidden, self.history = model.hidden, model.history
            self._pending = None
        same = self.profile == (state["room"], state["agent"])
        try:
            from .hidden_beta import predict
            out = predict(state, result, evidence, board, parts, self.hidden if same else {})
        except ERRORS:
            error = unavailable("隐藏预测暂不可用")
            out = dict(hidden_count=error, hidden_value=error)
        return self.refresh(state, result, out)

    def refresh(self, state, result, previous, extra=None):
        """Keep pre-auction forecasts, update live rivals and the final policy cap."""
        extra = extra or {}
        try:
            from .opponent_beta import predict
            opponent = predict(state, result, extra.get("stage"), extra.get("final"),
                               extra.get("confirmed_bid"), last_round=extra.get("last_round"),
                               closed=extra.get("rush_closed"))
        except ERRORS:
            opponent = unavailable("对手报价暂不可用")
        try:
            from .confidence_beta import predict
            confidence = predict(state, result, self.history)
        except ERRORS:
            confidence = unavailable("可信度模型暂不可用")
        return dict(previous, version=VERSION, opponent=opponent, confidence=confidence)


def summary(data):
    def number(v, unit=""):
        return f"{v:,}{unit}" if type(v) is int else "—"
    pct = data["confidence"].get("rate")
    confidence = f"{pct:.0%}" if pct is not None else "—"
    return ("AI 预测 Beta · 隐藏 " + number(data["hidden_count"].get("estimate"), " 件")
            + " · 隐藏价值 " + number(data["hidden_value"].get("estimate"))
            + " · 对手最高价预估 " + number(data["opponent"].get("rival_bid"))
            + " · P50 误差不超 20% 的概率 " + confidence)
