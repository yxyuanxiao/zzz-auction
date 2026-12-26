"""Small, read-only views of the screen archive. No GUI or model imports."""
import json
import math
from pathlib import Path

from auction.receipts import receipt_bids, receipt_issue, verified_bid


_SNAPSHOTS = 60
_MAX_LINE = 1024 * 1024


def auto_events(path):
    """Yield recent events first, tolerating old formats and partial appends."""
    try:
        with Path(path).open("rb") as stream:
            end = stream.seek(0, 2)
            suffix = b""
            while end:
                start = max(0, end - 65536)
                stream.seek(start)
                lines = (stream.read(end - start) + suffix).split(b"\n")
                end = start
                # Retain one extra byte so oversized or torn lines stay
                # recognisably invalid without buffering the whole archive.
                suffix = lines.pop(0)[:_MAX_LINE + 1] if start else b""
                for line in reversed(lines):
                    if not line or len(line) > _MAX_LINE:
                        continue
                    try:
                        row = json.loads(line)
                    except (ValueError, RecursionError):
                        continue
                    if (isinstance(row, dict) and row.get("source") in (None, "screen")
                            and isinstance(row.get("state"), dict)
                            and isinstance(row.get("result"), dict)
                            and row.get("event") in (None, "snapshot", "action", "settlement")):
                        if row.get("event") == "settlement":
                            reason = receipt_issue(row)
                            if reason:
                                # Retain the original crop for inspection, but hide the
                                # unreliable labels from every reader of the archive.
                                row = dict(row, receipt_issue=reason, actual=None,
                                           won=None, net=None, expense=None)
                        yield row
    except FileNotFoundError:
        return


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def calibrated_interval(result):
    """Use only the interval saved with this forecast, including during replay."""
    band = result.get("calibrated_interval")
    if result.get("mode") == "算术锁价" or not isinstance(band, dict):
        return None
    if not all(type(band.get(k)) is int for k in ("low", "high", "margin", "matches")):
        return None
    low, high = result.get("low"), result.get("high")
    if (_number(low) and _number(high) and 0 <= band["low"] <= low <= high <= band["high"]
            and band["matches"] > 0 and band["margin"] >= 0):
        return band
    return None


def calibration_note(band):
    return (f"参考 {band['matches']:,} 局的估价误差，模拟区间每端最多向外扩展 {band['margin']:,} 币。"
            "校准仅供参考，不改变出价上限。")


def _settled(row):
    actual = row.get("actual")
    return (not row.get("receipt_issue") and _number(actual)
            and 0 < actual < 100_000_000 and actual % 50 == 0)


def _phase(row):
    return row["state"]["round"], row.get("stage")


def _keep(rows, row):
    """Keep recent snapshots, reserving the last view of each round and stage."""
    if len(rows) == _SNAPSHOTS:
        if _phase(row) in map(_phase, rows):
            return
        # Rows are still newest first. Evict the oldest duplicate phase.
        seen, duplicate = set(), None
        for i, saved in enumerate(rows):
            key = _phase(saved)
            if key in seen:
                duplicate = i
            seen.add(key)
        if duplicate is None:
            return
        del rows[duplicate]
    rows.append(row)


def recent_matches(path, limit=50):
    """Return newest games first with snapshots in play order, never labels."""
    if limit <= 0:
        return []
    games, pending, order = {}, {}, {}
    for index, row in enumerate(auto_events(path)):
        mid = row.get("match_id")
        if row.get("source") != "screen" or not isinstance(mid, str) or not mid:
            continue
        if row.get("event") == "settlement":
            # Only attach a label to observations written BEFORE it. Orphan
            # receipts neither count as games nor consume unbounded memory.
            if (_settled(row) or row.get("receipt_issue")) and mid not in games and mid not in pending:
                if len(pending) >= limit:
                    del pending[next(iter(pending))]
                pending[mid] = index, row
            continue
        turn = row["state"].get("round")
        if (row.get("event") != "snapshot" or row.get("actual") is not None
                or type(turn) is not int or not 1 <= turn <= 5
                or not isinstance(row.get("stage", ""), str)):
            continue
        if mid not in games:
            if len(games) >= limit:
                break
            order[mid], receipt = pending.pop(mid, (index, None))
            ts = (receipt or row).get("ts") or row.get("ts")
            games[mid] = dict(match_id=mid, snapshots=[], settlement=receipt, last=row,
                              confirmed_bids=set(),
                              ts=ts if isinstance(ts, str) else "")
        game = games[mid]
        # Later frames may lose 1P, and _keep can discard the only good
        # observation. Aggregate before trimming, never from a click event.
        price = verified_bid(row)
        if price:
            game["confirmed_bids"].add(price)
        _keep(game["snapshots"], row)
    for game in games.values():
        game["snapshots"].reverse()
        end = game["settlement"]
        if end:
            game["confirmed_bids"].update(receipt_bids(end))
        prices = game["confirmed_bids"] = sorted(game["confirmed_bids"])
        game["confirmed_bid"] = prices[-1] if prices else None
        if end and (game["confirmed_bid"] or "confirmed_bid" in end):
            end["confirmed_bid"] = game["confirmed_bid"]
    return [games[mid] for mid in sorted(games, key=order.get)]


def summarize(matches):
    """Use recorded settlement net and last pre-auction P50 with separate counts."""
    known = won = finished = 0
    profits, errors, trend = [], [], []
    for game in matches:
        end = game.get("settlement")
        if not end or not _settled(end):
            continue
        finished += 1
        if type(end.get("won")) is bool:
            known += 1
            won += int(end["won"])
        net = end.get("net")
        if _number(net):
            profits.append(net)
        else:
            net = None
        median = game["last"]["result"].get("median")
        if _number(median) and median > 0:
            errors.append(abs(median - end["actual"]))
        if len(trend) < 7:
            trend.append((game["ts"][11:16] or "—", net))
    return dict(finished=finished, won=won, known=known,
                profit=sum(profits) if profits else None, profit_count=len(profits),
                mae=sum(errors) / len(errors) if errors else None, mae_count=len(errors),
                trend=trend[::-1])
