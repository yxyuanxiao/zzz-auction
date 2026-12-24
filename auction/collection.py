"""Append real screen events immediately; materialize clean, per-match data locally."""
from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _record
from .metadata import DATA, LOG, AGENTS, ROOMS
from .boards import save_crop, training_board
from .receipts import receipt_issue, verified_bid
from .dividends import received
from .item_memory import screen_state
from . import intervals

SCHEMA = 1
STATE = ('room','agent','round','items','known','complete_cats','complete_grades','revealed_ids',
         'category_reveals','category_counts','group_facts','partial','spent','options','costs',
         'extremes','z_preview','item_memory','likely_complete_cats','skill_categories')
RESULT = ('mean','median','low','p25','p37_5','high','bid_cap','effective_samples','mode','warnings','ranking',
          'deductions','engine','packing','layout','candidates','normal_bid','low_sample_caps','low_sample_bid','beta',
          'calibrated_interval','refined','upper_tail','distribution')
DETAILS = ('stage','offers','confirmed_clues','stats','final','action','selected_clue',
           'selected_cost','slot','purchase_retry','submitted_bid','bid_left_before','confirmed_bid','won','net','expense',
           'expected_bid','rejected_bid',
           'shop_seconds','next_preview','spend_read','balance_read','can_continue','confirm_bid',
           'rush','rush_closed','last_clue_round')


def subset(obj, keys):
    return {k: obj[k] for k in keys if k in obj}


class Collector:
    """Exactly one match per instance. No inference or network traffic here."""
    def __init__(self, play=False, path=None, *, persist=True):
        # The panel uses the same event whitelist and sequence numbers while
        # recording is disabled. Never touch an archive or crop in that mode.
        self.path = (Path(path) if path is not None else LOG) if persist else None
        self.play = bool(play)
        self.match_id = None
        self.events = 0
        self.closed = False
        self.settled = False
        self.export_failed = False
        self.history_builder = None

    def __call__(self, match_id, state, result, actual=None, bid=None, **extra):
        if self.closed or self.settled or (self.match_id and self.match_id != match_id):
            raise ValueError('采集器已结束或局号发生变化，拒绝串局')
        event = extra.get('event', 'settlement' if actual is not None else 'snapshot')
        if event not in ('snapshot','action','settlement') or (event=='settlement')!=(actual is not None):
            raise ValueError('事件类型和结算标记不一致')
        self.match_id = match_id
        details = subset(extra,DETAILS)
        if event=='settlement' and type(extra.get('winner_cost')) is int and extra['winner_cost'] > 0:
            details['winner_cost'] = extra['winner_cost']
        if event=='settlement' and 'confirmed_bids' in extra:
            details['confirmed_bids'] = extra['confirmed_bids']
        if event=='settlement' and isinstance(extra.get('settlement_board'),dict):
            details['settlement_board'] = board = dict(extra['settlement_board'])
            if self.path is not None:
                try:
                    name = save_crop(self.path.parent,extra.get('_board_png'))
                except (OSError,MemoryError):
                    name = None
                if name:
                    board['image'] = name
                else:
                    board['image_error'] = '棋盘小图未保存'
        row = _record(self.path,match_id,subset(state,STATE),subset(result,RESULT),actual,bid,
                      source='screen',event=event,schema=SCHEMA,version=DATA['version'],
                      policy='math',play=self.play,seq=self.events,**details)
        self.events += 1
        self.settled = event=='settlement'
        return row

    def close(self, reason=''):
        if self.path is None:
            self.closed = True
            return '本局未保存'
        if self.closed:
            return '本局已保存'
        self.closed = True
        if not self.match_id:
            return '没有确认到有效的拍前信息，未创建样本'
        if not self.settled:
            _record(self.path,self.match_id,{}, {},source='screen',event='stop',
                    schema=SCHEMA,seq=self.events,reason=str(reason)[:180],policy='math')
        try:
            info = rebuild(self.path, history_builder=self.history_builder)
        except OSError as exc:
            self.export_failed = True
            return f'已保存原始记录，数据整理失败，可重新运行 python -m auction dataset。{exc}'
        return (f"数学采集 · 本局 {self.events} 条记录 · "
                f"累计有效 {info['complete']} 局 / {info['samples']} 个回合样本 · "
                f"完整结算棋盘 {info['boards']} 局 · "
                f"未结算 {info['incomplete']} 局 · 异常 {info['rejected']} 局")


def _rows(stream, *, limit=None, stop=None):
    offset = 0
    for n,line in enumerate(stream,1):
        # An opening calibration sees only the complete rows that existed
        # before this game, even if new observations arrive while it runs.
        if (limit is not None and offset + len(line) > limit) or (stop and stop.is_set()):
            return
        try:
            row = json.loads(line)
            if not isinstance(row,dict) or not isinstance(row.get('match_id'),str):
                row = None
        except ValueError:
            row = None
        yield n,offset,row
        offset += len(line)


def read_rows(path):
    if path.exists():
        with path.open('rb') as stream:
            for n,_,row in _rows(stream):
                yield n,row


def _matches(path, failed, *, limit=None, stop=None):
    """Index contiguous runs by byte offset and count, then load one match at a time."""
    if not path.exists():
        return
    groups = defaultdict(list)
    with path.open('rb') as stream:
        previous = None
        for n,offset,row in _rows(stream, limit=limit, stop=stop):
            if row is None:
                failed.append(n)
            mid = (row['match_id'] if row and row.get('source')=='screen'
                   and row.get('schema')==SCHEMA else None)
            if mid:
                if mid == previous:
                    groups[mid][-1][1] += 1
                else:
                    groups[mid].append([offset,1])
            previous = mid
        # Match IDs may reappear after other games, bad lines or manual records.
        for mid,runs in groups.items():
            if stop and stop.is_set():
                return
            rows = []
            for offset,count in runs:
                stream.seek(offset)
                rows.extend(json.loads(stream.readline()) for _ in range(count))
            yield mid,rows


def valid_observation(r):
    state, result = r['state'],r['result']
    return (state['room'] in ROOMS and state['agent'] in AGENTS and state['round'] in range(1,6)
            and all(type(result[k]) in (int,float) and math.isfinite(result[k]) and result[k]>0
                    for k in ('low','mean','median','high'))
            and result['low']<=result['median']<=result['high'])


def snapshot(row):
    # Keep the observation and the future label in separate fields. In
    # particular, never copy a state or result out of the settlement event.
    return dict(ts=row['ts'],seq=row.get('seq'),stage=row.get('stage'),
                state=subset(row['state'],STATE),result=subset(row['result'],RESULT),
                offers=row.get('offers',[]),confirmed_clues=row.get('confirmed_clues',[]),
                final=row.get('final',{}),**subset(row,('stats','confirmed_bid','shop_seconds',
                                                        'rush','rush_closed','last_clue_round')))


def _gain(before, hit):
    """Differences observed at confirmation, without attributing them to a specific card."""
    after = hit['state']
    try:
        prior = screen_state(before).get('items', [])
        items = [m for m in screen_state(after).get('items', []) if m not in prior]
    except (KeyError, TypeError, ValueError, AttributeError):
        items = []
    groups = {}
    for key,values in after.get('group_facts',{}).items():
        new = {k:v for k,v in values.items() if k not in before.get('group_facts',{}).get(key,{})}
        if new:
            groups[key] = new
    reveals = {}
    for key,fields in after.get('category_reveals',{}).items():
        delta = set(fields)-set(before.get('category_reveals',{}).get(key,[]))
        if delta:
            reveals[key] = sorted(delta)
    return dict(seq=hit.get('seq'),group_facts=groups,category_reveals=reveals,
                category_counts={k:v for k,v in after.get('category_counts',{}).items()
                                 if k not in before.get('category_counts',{})},
                revealed_ids=sorted(set(after.get('revealed_ids',[]))-set(before.get('revealed_ids',[]))),
                extremes=[m for m in after.get('extremes',[]) if m not in before.get('extremes',[])],
                items=items,
                partial=[m for m in after.get('partial',[]) if m not in before.get('partial',[])])


def classify(mid, rows):
    report = dict(match_id=mid,events=len(rows),status='rejected',reason='',samples=0)
    # Keep the final personal bid in the audit only, never in earlier features.
    price = max((p for row in rows if (p := verified_bid(row))), default=None)
    if price:
        report['confirmed_bid'] = price
    def reject(why):
        report['reason'] = why
        return report,[],[]
    endpoints = [(i,r) for i,r in enumerate(rows) if r.get('event')=='settlement']
    if not endpoints:
        report.update(status='incomplete',reason=rows[-1].get('reason') or '缺少已核实的结算')
        return report,[],[]
    end, label = endpoints[0]
    for _, receipt in endpoints:
        issue = receipt_issue(receipt)
        if issue:
            return reject(issue)
    amount = label.get('actual')
    if type(amount) not in (int,float) or not 0<amount<100_000_000 or amount%50:
        return reject('箱值无效')
    if any(r.get('actual')!=amount for _,r in endpoints):
        return reject('同一局出现不同结算箱值')
    if any(r.get('event')!='settlement' for r in rows[end:]):
        return reject('结算后出现新事件')
    if any(r.get('actual') is not None or r.get('event') not in ('snapshot','action') for r in rows[:end]):
        return reject('拍前事件混入标签或未知记录')
    obs = [(i,r) for i,r in enumerate(rows[:end]) if r.get('event')=='snapshot']
    if not obs or not all(valid_observation(r) for _,r in obs):
        return reject('拍前记录缺失或估价无效')
    if any(r.get('schema')!=SCHEMA or r.get('version')!=DATA['version'] or r.get('policy')!='math'
           for r in rows[:end+1]):
        return reject('采集版本或策略不符')
    profile = {(r['state']['room'],r['state']['agent']) for r in rows[:end+1]}
    if len(profile)!=1:
        return reject('同一局出现多个场次或角色')
    room, agent = profile.pop()
    stages = [r['state']['round'] for _,r in obs]
    if stages!=sorted(stages):
        return reject('回合倒退')
    if [r.get('seq') for r in rows[:end+1]]!=list(range(end+1)):
        return reject('事件有缺口或重复')
    # Append order is authoritative. A backwards clock must never silently
    # move a post-auction observation into a training example.
    ts = [datetime.fromisoformat(r['ts']) for r in rows[:end+1]]
    if ts!=sorted(ts):
        return reject('本机时间倒退')
    common = dict(match_id=mid,room=room,agent=agent,version=DATA['version'],
                  play=bool(label.get('play')),settled_at=label['ts'])
    report.update(common,duplicate_settlements=len(endpoints)-1,
                  warnings=sum(bool(r['result'].get('warnings')) for _,r in obs))
    if type(label.get('winner_cost')) is int:
        report['winner_cost'] = label['winner_cost']
    if (dividend := received(label)) is not None:
        report['received_dividend'] = dividend
    latest = {r['state']['round']:r for _,r in obs}
    samples = [dict(common,round=turn,observation=snapshot(r),label={'box_value':amount})
               for turn,r in latest.items()]
    decisions = []
    # Keep the earliest complete candidate view, the click and the eventual
    # confirmation separate. A missing confirmation is not a negative label.
    seen = set()
    for i,r in obs:
        turn = r['state']['round']
        opts = r['state'].get('options',[])
        key = turn,r.get('stage'),tuple(opts)
        if not opts or key in seen or r.get('confirmed_clues'):
            continue
        seen.add(key)
        later = [x for x in rows[i+1:end] if x['state']['round']==turn]
        attempts = [subset(x,('slot','selected_clue','selected_cost','ts','action','purchase_retry'))
                    for x in later if x.get('event')=='action' and x.get('selected_clue') in opts
                    and x.get('stage')==r.get('stage') and r.get('stage') in ('线索购买','线索拍卖')]
        hit = next((x for x in later if x.get('stage')==r.get('stage')
                    and set(x.get('confirmed_clues',[])).intersection(opts)),None)
        confirmed = [k for k in hit.get('confirmed_clues',[]) if k in opts] if hit else []
        known = r['state'].get('known',{})
        new_facts = {k:v for k,v in hit['state'].get('known',{}).items() if k not in known} if hit else {}
        decisions.append(dict(common,round=turn,observation=snapshot(r),
                              label=dict(box_value=amount,attempt=attempts[0] if attempts else None,
                                         attempts=attempts,
                                         confirmed_clues=confirmed or None,new_facts=new_facts,
                                         observed_gain=_gain(r['state'],hit) if hit else None)))
    report.update(status='complete',samples=len(samples),decisions=len(decisions))
    return report,samples,decisions


def _board_label(rows, samples, report):
    """Only certified geometry is eligible. A bad board never rejects the value."""
    end = next(r for r in rows if r.get('event')=='settlement')
    board = end.get('settlement_board')
    report['board_status'] = 'missing' if board is None else 'unavailable'
    if isinstance(board,dict):
        if board.get('status')=='partial':
            report['board_status'] = 'partial'
        if board.get('issues'):
            report['board_issues'] = board['issues']
        report['board_image'] = bool(board.get('image'))
    value = end['actual']
    try:
        observed = screen_state(samples[-1]['observation']['state'])
    except (KeyError, TypeError, ValueError, AttributeError):
        report['board_status'] = 'unavailable'
        return None
    clean = training_board(board,observed,value)
    if clean:
        report.update(board_status='complete',board_items=len(clean['items']),
                      board_identified=clean['identified'],board_graded=clean['graded'])
        return dict(box_value=value,settlement_board=clean)


def _write_rows(stream, rows):
    for row in rows:
        stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


def _export(path, folder, *, history_builder=None):
    failed = []
    intervals_seen = intervals.Scores()
    status = Counter()
    profiles = defaultdict(Counter)
    samples = decisions = boards = 0
    with (folder/'samples.jsonl').open('w',encoding='utf8') as observations, \
         (folder/'decisions.jsonl').open('w',encoding='utf8') as choices, \
         (folder/'boards.jsonl').open('w',encoding='utf8') as layouts, \
         (folder/'quality.jsonl').open('w',encoding='utf8') as audit:
        for mid,rows in _matches(path,failed):
            try:
                report, snapped, cards = classify(mid,rows)
            except (KeyError,ValueError,TypeError,AttributeError,OverflowError):
                report, snapped, cards = dict(match_id=mid,status='rejected',reason='事件字段异常'),[],[]
            _write_rows(observations,snapped)
            _write_rows(choices,cards)
            if snapped:
                if history_builder is not None:
                    history_builder.add(mid, rows, snapped)
                intervals_seen.add(snapped[-1])
                label = _board_label(rows,snapped,report)
                if label:
                    _write_rows(layouts,[dict(subset(report,('match_id','room','agent','version',
                                                             'play','settled_at')),label=label)])
                    boards += 1
            _write_rows(audit,[report])
            status[report['status']] += 1
            if snapped:
                tally = profiles[report['room'],report['agent']]
                tally.update(matches=1,samples=len(snapped))
            samples += len(snapped)
            decisions += len(cards)
            del rows, snapped, cards
    intervals_seen.save(folder)
    return dict(matches=sum(status.values()),complete=status['complete'],incomplete=status['incomplete'],
                rejected=status['rejected'],samples=samples,decisions=decisions,boards=boards,
                damaged_lines=failed,profiles=[dict(room=r,agent=a,**c) for (r,a),c in profiles.items()])


def rebuild(path=LOG, *, history_builder=None):
    """Stage all output before replacing any files. Leave the source log untouched."""
    path = Path(path)
    target = path.parent/'dataset'
    target.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target) as temp:
        folder = Path(temp)
        summary = _export(path,folder,history_builder=history_builder)
        (folder/'summary.json').write_text(
            json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
        for name in ('samples.jsonl','decisions.jsonl','boards.jsonl','quality.jsonl',intervals.FILENAME,'summary.json'):
            (folder/name).replace(target/name)
    return summary


def training_events(path,room,agent):
    """Adapt only verified screen rows to the grouped, chronological trainer."""
    rebuild(path)
    labels = {}
    for _,row in read_rows(Path(path).parent/'dataset/samples.jsonl'):
        if not row or row['room']!=room or row['agent']!=agent:
            continue
        yield dict(row['observation'],match_id=row['match_id'],actual=None)
        labels[row['match_id']] = dict(ts=row['settled_at'],match_id=row['match_id'],
                                       actual=row['label']['box_value'])
    yield from labels.values()


def board_training_examples(path, room, agent):
    """Join one validated receipt to earlier rounds, without rewriting the live archive."""
    for mid,rows in _matches(Path(path),[]):
        try:
            report,samples,_ = classify(mid,rows)
        except (KeyError,ValueError,TypeError,AttributeError,OverflowError):
            continue
        if samples and (report['room'],report['agent'])==(room,agent):
            label = _board_label(rows,samples,report)
            if label:
                first = next(row["ts"] for row in rows if row.get("event") == "snapshot")
                for sample in samples:
                    yield dict(sample,label=label,observed_at=first)
