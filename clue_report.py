"""Generate a self-contained local report from matched, offline v3.7 replays."""
import argparse
from collections import defaultdict
from statistics import mean
from pathlib import Path
import json

import numpy as np

from auction.metadata import CLUES, GROUPS, LOG


def name(k):
    return (CLUES[int(k)]['preview'].rstrip('。').split('为?')[0].replace('所有','')
            .replace('平均单件价值','件均价').replace('随机显示','随机'))


def aggregate(audits,terminal):
    first=audits[0]
    if any(d['inventory']!=first['inventory'] or len(d['menus'])!=len(first['menus'])
           or d['samples']!=first['samples'] or d['draws']!=first['draws'] for d in audits):
        raise ValueError('请用同一批档案、相同采样数生成各份报告')
    seeds=[d['seed'] for d in audits]
    if len(seeds)!=len(set(seeds)):
        raise ValueError('重复种子')
    names={k:name(k) for k in CLUES}
    details=[]
    opportunity=defaultdict(list)
    groups=defaultdict(lambda:defaultdict(list))
    for i,m in enumerate(first['menus']):
        rows=[]
        for k,r in m['cards'].items():
            versions=[]
            for d in audits:
                t=d['menus'][i]
                if any(t[f]!=m[f] for f in ('round','stage','game','actual')) or t['cards'][k]['answer']!=r['answer']:
                    raise ValueError('卡片未对齐')
                versions.append(t['cards'][k])
            def avg(field):
                if any(v.get(field) is None for v in versions):
                    return None
                return round(mean(v[field] for v in versions))
            a=r['answer']
            if isinstance(a,list):
                a='、'.join(f"({v['x']},{v['y']}) "+' '.join(str(v[x]) for x in ('q','cat') if x in v)
                           +(f" {v['w']}×{v['h']}" if 'w' in v else '')+(f" {v['price']:,}" if 'price' in v else '')
                           for v in a) or '无对应物品'
            entry=dict(game=m['game'],stage=m['stage'],turn=m['round'],k=int(k),
                       actual=m['actual'],kind=r['kind'],confirmed=r['confirmed'],answer=a,
                       augmented=r.get('augmented',False),alternate=avg('alt_delta'),
                       prior=avg('before'),gain=avg('gain'),delta=avg('delta'),net=avg('ev'),cost=avg('cost'),
                       repeat=r.get('redundant'),warn=any(v.get('warn') or v.get('after_warn') for v in versions))
            details.append(entry)
            if entry['kind']=='exact' and entry['delta'] is not None and not entry['repeat']:
                groups[k][m['game']].append(entry)
                rows.append(versions)
        if len(rows)>1:
            gaps=[]
            for j in range(len(seeds)):
                choices=sorted((v[j] for v in rows),key=lambda x:-x['score'])
                if choices[0]['score']==choices[1]['score']:
                    continue
                net=lambda a:a['delta']-a['cost']
                gaps.append(net(choices[0])-mean(map(net,choices[1:])))
            if len(gaps)==len(seeds):
                opportunity[m['game']].append(mean(gaps))

    def metric(values):
        v=list(values)
        interval=np.random.default_rng(105).choice(v,(10000,len(v))).mean(1)
        return [round(mean(v)),*map(round,np.quantile(interval,[.025,.975]))]
    stats=[]
    for k,matches in groups.items():
        values=[mean(r['delta'] for r in entries) for entries in matches.values()]
        gain=round(mean(mean(r['gain'] for r in entries) for entries in matches.values()))
        alt=round(mean(mean(r['alternate'] for r in entries) for entries in matches.values()))
        stats.append(dict(k=int(k),n=len(matches),gain=gain,actual=metric(values),alternate=alt,
                          better=sum(x>0 for x in values),
                          unconfirmed=sum(not r['confirmed'] for entries in matches.values() for r in entries)))
    stats.sort(key=lambda x:(-x['n'],x['k']))
    pair=dict(n=len(opportunity),menus=sum(map(len,opportunity.values())),
              result=metric(mean(v) for v in opportunity.values()) if opportunity else None)
    finals=[]
    for r in terminal['rows']:
        def err(field):
            return round(mean(abs(run[field]-r['actual']) for run in r['runs']))
        a=r['runs'][0]
        finals.append(dict(game=r['game'],actual=r['actual'],old=a['base'],new=a['combined'],
                           change=err('base')-err('combined'),active=a['active'],warn=a['warning']))
    return dict(names=names,seeds=seeds,stats=stats,inventory=first['inventory'],cards=details,
                checks=first['checks'],pair=pair,menus=len(first['menus']),draws=first['draws'],
                forecast=terminal['summary'],finals=finals,mainseed=terminal['seeds'][0],
                numeric=sorted(set(GROUPS)|{8001,8002,8106,8201,8401,8402}))


def main():
    p=argparse.ArgumentParser(description='本机生成离线逐卡复盘网页')
    p.add_argument('audits',type=Path,nargs='+')
    p.add_argument('--terminal',type=Path,default=LOG.parent/'forecast-check.json')
    p.add_argument('--output',type=Path,default=LOG.parent/'clue-report.html')
    a=p.parse_args()
    data=aggregate([json.loads(path.read_bytes()) for path in a.audits],json.loads(a.terminal.read_bytes()))
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    page=Path(__file__).with_name('clue_report.html').read_text(encoding='utf8')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(page.replace('/*DATA*/null',raw),encoding='utf8')
    print(data['pair'])


if __name__=='__main__':
    main()
