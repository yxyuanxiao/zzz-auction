"""Prepare static data during matching. Never block a quote on archive replay."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from auction.beta import Beta, ERRORS
from auction.confidence_beta import HistoryBuilder


def _prepare(room, path, limit, stop):
    try:
        # The first real estimate will import the same modules and reuse the
        # cached room distributions. Do not simulate a made-up opening board.
        from auction import evidence, information, sampling
        from auction.catalog import prior
        from auction.rush import market
        if not stop.is_set():
            prior(room)
        if not stop.is_set():
            market(room)
    except ERRORS:
        # Ordinary prediction still reports any required missing assets.
        pass
    if path is not None and not stop.is_set():
        from auction.confidence_beta import load
        return load(path, limit=limit, stop=stop)


def _stamp(path):
    if path is not None:
        try:
            stat = path.stat()
            return path, stat.st_size, stat.st_mtime_ns
        except OSError:
            pass


class LiveModels:
    """One worker per run. Only a completed export can supply the next game's history."""
    def __init__(self, room, agent):
        self.room, self.agent = room, agent
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="auction-load")
        self.stop = Event()
        self.pending = self.stamp = None

    def begin(self, writer, archive):
        stamp = _stamp(archive)
        if self.pending is None or self.stamp != stamp:
            self.pending = self.worker.submit(_prepare, self.room, archive, stamp[1] if stamp else 0, self.stop)
            self.stamp = stamp
        model = Beta.live(self.room, self.agent)
        model.history_future = self.pending
        if isinstance(archive, Path) and hasattr(writer, "history_builder"):
            writer.history_builder = HistoryBuilder()
        return model

    def exported(self, writer):
        builder = getattr(writer, "history_builder", None)
        if (isinstance(builder, HistoryBuilder) and writer.match_id and not writer.export_failed):
            # The collector has already validated every receipt and snapshot.
            # Retain features only, with no raw frames, boards or estimates.
            self.pending = self.worker.submit(builder.finish)
            self.stamp = _stamp(writer.path)

    def close(self):
        self.stop.set()
        self.worker.shutdown(wait=True, cancel_futures=True)
