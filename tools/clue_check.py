"""Counterfactual diagnostic on independent real new-money grade counts."""
import json
from functools import lru_cache
import numpy as np

from auction import predict
from auction.catalog import GRADES, REF, ROOT


@lru_cache(None)
def estimate(key, count):
    return predict({'room':50000,'agent':'叶瞬光','round':1,
                    'known':{str(key):count}},use_ai=False)['median']


def run():
    records = json.loads((REF/'ZZZ-Auction-Sim/data/matches_dataset.json').read_bytes())['records']
    origin = json.loads((REF/'auction-tycoon-mumu/data/elite.json').read_bytes())['matches']
    seen = {m['sample']['value'] for m in origin}
    rows = [m for m in records if m['entry_fee']==50000 and m['box_value']>0
            and m['box_value'] not in seen and 90<=m['occupied_cells']<=118
            and sum(m['quality_counts'].values())==m['item_count']]
    y = np.array([m['box_value'] for m in rows])
    r = predict({'room':50000,'round':1,'options':list(range(8202,8207))},use_ai=False)
    base = np.abs(y-r['median'])
    result = dict(matches=len(y),baseline_mae=round(base.mean()),choices=[])
    for option in r['ranking']:
        q = GRADES[option['id']-8202]
        point = [estimate(option['id'],m['quality_counts'][q]) for m in rows]
        err = np.abs(y-point)
        # Paired bootstrap of the *change* in absolute error.
        change = base-err
        rng = np.random.default_rng(341)
        ci = np.quantile(rng.choice(change,(3000,len(y))).mean(1),[.025,.975])
        result['choices'].append(dict(grade=q,predicted_gain=option['gain'],
                                      actual_gain=round(change.mean()),mae=round(err.mean()),
                                      ci95=[round(i) for i in ci]))
    text = json.dumps(result,ensure_ascii=False,indent=2)
    print(text)
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports/clues.json').write_text(text,encoding='utf8')


if __name__=='__main__':
    run()
