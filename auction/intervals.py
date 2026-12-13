"""Display-only expansion of terminal P10–P90 using settled local matches."""
from collections import defaultdict
import json
from math import ceil

from .metadata import AGENTS, DATA, LOG, ROOMS


FILENAME = 'intervals.json'
MODEL = LOG.parent / 'dataset' / FILENAME
MIN_MATCHES = 20


class Scores:
    """One nonconformity score per match, computed on the raw interval only."""

    def __init__(self):
        self.groups = defaultdict(dict)

    def add(self, sample):
        if sample.get('round') != 5 or sample.get('version') != DATA['version']:
            return
        room, agent, mid = sample['room'], sample['agent'], sample['match_id']
        result = sample['observation']['result']
        low, high = result.get('low'), result.get('high')
        actual = sample['label']['box_value']
        if (room not in ROOMS or agent not in AGENTS or not mid
                or result.get('mode') == '算术锁价'
                or not all(type(v) in (int, float) and 0 < v < 100_000_000
                           for v in (low, high, actual)) or low >= high):
            return
        self.groups[room, agent][mid] = ceil(max(0, low - actual, actual - high))

    def model(self):
        profiles = []
        for (room, agent), matches in sorted(self.groups.items()):
            n = len(matches)
            if n >= MIN_MATCHES:
                # Finite-sample rank ceil(0.8 * (n + 1)), without interpolation.
                margin = sorted(matches.values())[ceil(.8 * (n + 1)) - 1]
                profiles.append(dict(room=room, agent=agent, matches=n, margin=margin))
        return dict(version=DATA['version'], profiles=profiles)

    def save(self, folder):
        (folder / FILENAME).write_text(json.dumps(self.model(), ensure_ascii=False,
                                                   indent=2) + '\n', encoding='utf8')


def reference(state, low, high, floor, ceiling):
    """Read only the small summary. Never open match records in predict()."""
    if state['round'] != 5 or low >= high:
        return None
    try:
        model = json.loads(MODEL.read_bytes())
        if model.get('version') != DATA['version']:
            return None
        for profile in model['profiles']:
            if (profile['room'], profile['agent']) != (state['room'], state['agent']):
                continue
            n, margin = profile['matches'], profile['margin']
            if type(n) is int and n >= MIN_MATCHES and type(margin) is int and 0 <= margin < 100_000_000:
                return dict(low=max(int(floor), low - margin), high=min(int(ceiling), high + margin),
                            matches=n, margin=margin)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        # Collection may be disabled or this profile may have no local data.
        return None
