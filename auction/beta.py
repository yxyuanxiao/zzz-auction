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
        self.cnn = None
        self._pending = None
        self.history_future = None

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
                    from .confidence_beta import History
                    history = History()
                    history.anonymous = True
                    history.add_pool(room, agent, data.get("confidence_pool"))
                    from . import terminal_beta
                    terminal = data.get("terminal")
                    if isinstance(terminal, dict):
                        for turn in (2, 3, 4):
                            params = terminal.get(str(turn))
                            if terminal_beta.valid(params):
                                history.terminal[room, agent, turn] = tuple(params)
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
        model = cls(room, agent, hidden, history)
        # An explicitly supplied model is isolated from the user's live files.
        if path is None and hidden and (room, agent) == (50000, "叶瞬光"):
            try:
                from . import board_cnn
                model.cnn = board_cnn.load()
            except ERRORS:
                pass
        return model

    def estimate(self, state, result, evidence, board, parts):
        if self._pending is not None:
            model = self.load(*self.profile, **self._pending)
            self.hidden, self.history, self.cnn = model.hidden, model.history, model.cnn
            self._pending = None
        same = self.profile == (state["room"], state["agent"])
        try:
            from .hidden_beta import predict
            out = predict(state, result, evidence, board, parts, self.hidden if same else {})
        except ERRORS:
            error = unavailable("隐藏预测暂不可用")
            out = dict(hidden_count=error, hidden_value=error)
        if same and self.cnn:
            try:
                from .board_cnn import enrich
                out = enrich(self.cnn, state, result, evidence, board, parts, out,
                             self.hidden.get('hidden_count', {}))
            except ERRORS:
                # Keep the original RBF and linear estimates if the optional model fails.
                pass
        try:
            from .hidden_beta import value_breakdown
            out['breakdown'] = value_breakdown(state, result, evidence, parts, out)
        except ERRORS:
            pass
        return self.refresh(state, result, out)

    def refresh(self, state, result, previous, extra=None):
        """Keep pre-auction forecasts, update live rivals and the final policy cap."""
        # An opening estimate never waits for full-archive calibration. Until
        # it arrives, keep the same small frozen model used in read-only mode.
        if self.history_future is not None and self.history_future.done():
            future, self.history_future = self.history_future, None
            try:
                loaded = future.result()
                if loaded is not None:
                    self.history = loaded
            except ERRORS:
                pass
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
        data = dict(previous, version=VERSION, opponent=opponent, confidence=confidence)
        # Session checks can add a conflict after the board has been estimated.
        if result.get('warnings'):
            data.pop('board_cnn', None)
            if data.get('breakdown'):
                split = data['breakdown']
                data['breakdown'] = dict(split, total=None,
                                         unpriced_value=None if split['unpriced_count'] else 0)
        # A cached board can be reused after leaving the bidding screen.
        data.pop("terminal", None)
        try:
            from . import terminal_beta
            ref = terminal_beta.predict(state, result, extra, self.history)
            if ref:
                data["terminal"] = ref
        except ERRORS:
            pass
        return data


def board_note(data):
    row = data.get('board_cnn')
    if not isinstance(row, dict) or not all(type(row.get(k)) is int for k in ('cells','empty','A','S','Z')):
        return ''
    return (f"隐藏 {row['cells']} 格  ·  空余 {row['empty']} 格  ·  "
            f"A {row['A']}  S {row['S']}  Z {row['Z']}")


def summary(data):
    def number(v, unit=""):
        return f"{v:,}{unit}" if type(v) is int else "—"
    pct = data["confidence"].get("rate")
    confidence = f"{pct:.0%}" if pct is not None else "—"
    rival = data["opponent"]
    quote = "对手最高价预估 " + number(rival.get("rival_bid"))
    if rival.get("rival_bid") is None and rival.get("rival_floor"):
        quote = "对手已报 " + number(rival["rival_floor"])
        if rival.get("at_quote"):
            quote += " · 按现价落拍净收益试算 P50 " + number(rival["at_quote"].get("net"))
    ref = data.get("terminal")
    board = board_note(data)
    split = data.get('breakdown')
    seen = total = ''
    if split:
        seen = (" · 已见已定价 " + number(split['priced_count'], " 件")
                + " 共 " + number(split['priced_value'])
                + " · 已见未定价 " + number(split['unpriced_count'], " 件")
                + " 估计 " + number(split['unpriced_value']))
        if split['total'] is not None:
            total = " · 分项合计 " + number(split['total'])
    return ("AI 预测 Beta" + seen + " · 隐藏 " + number(data["hidden_count"].get("estimate"), " 件")
            + " · 隐藏价值 " + number(data["hidden_value"].get("estimate"))
            + total + " · 整箱 P50 已含隐藏价值"
            + (" · CNN " + board if board else "") + " · " + quote
            + " · P50 误差不超 20% 的概率 " + confidence
            + (" · 终拍整箱参考 " + number(ref.get("estimate")) if ref else ""))
