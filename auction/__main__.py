"""Command-line entry point for local mathematical estimates and residual training."""
import argparse
import json
from pathlib import Path

from . import predict, DATA, LOG, AGENTS, ROOMS
from .neural import train
from .collection import rebuild, training_events, read_rows


def main():
    parser = argparse.ArgumentParser(description='拍卖估价与线索选择，单位为竞拍硬币')
    action = parser.add_subparsers(dest='action',required=True)
    action.add_parser('dataset',help='从原始读屏记录重新整理样本、线索决策和质量统计')
    p = action.add_parser('predict',help='读取一局输入，估价并给候选排序')
    p.add_argument('file', type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--math-only',action='store_true',help='仅数学，默认')
    mode.add_argument('--ai',action='store_true',help='查看四项 AI 预测 Beta 及已有实验模型的参考值')
    p = action.add_parser('train',help='根据本机已结算记录训练指定场次、角色的模型')
    p.add_argument('--room',type=int,choices=ROOMS,default=50000)
    p.add_argument('--agent',choices=AGENTS,default='叶瞬光')
    p = action.add_parser('clues',help='查线索编号')
    p.add_argument('term',nargs='?',default='')
    args = parser.parse_args()
    try:
        if args.action=='dataset':
            result = rebuild()
        elif args.action=='predict':
            state = json.loads(args.file.read_bytes())
            result = predict(state,use_ai=args.ai)
        elif args.action=='train':
            if not LOG.exists():
                raise ValueError('还没有本机对局，请先用面板或读屏采集一局并保存结算。')
            rows = list(training_events(LOG,args.room,args.agent))
            rows += [r for _,r in read_rows(LOG) if r and r.get('source')=='panel'
                     and r['state']['room']==args.room and r['state']['agent']==args.agent]
            result = train(rows)
        else:
            result = {str(row['id']):row['preview'] for row in DATA['clues']
                      if args.term in row['preview'] or args.term in str(row['id'])}
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (OSError,ValueError,TypeError,KeyError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
