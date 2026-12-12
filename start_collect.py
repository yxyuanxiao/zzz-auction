"""Interactive launcher for the mathematical player and local data recorder."""
import argparse
from auction import predict
from automation.__main__ import collect


def integer(prompt, low, high, default):
    while True:
        s = input(f'{prompt} [回车默认 {default}]  ').strip()
        if not s:
            return default
        try:
            if low<=int(s)<=high:
                return int(s)
        except ValueError:
            pass
        print(f'请填 {low} 到 {high} 的整数。')


def main():
    print('拍卖大亨  /  叶瞬光  /  数学估价')
    print('自动操作和数据采集分别设置。四种组合都提供实时估价和线索建议。')
    print('\n自动操作\n1  关闭，自己操作，程序不点击。\n2  开启实验性点击，可花费游戏内竞拍硬币。')
    play = integer('自动操作',1,2,1)==2
    print('\n数据采集\n1  关闭，仅看控制台建议，不读写实战库及统计。'
          '\n2  开启，保存本机对局，结束时自动整理样本。')
    record = integer('数据采集',1,2,2)==2
    print(f"\n当前设置    自动操作 {'开' if play else '关'}    数据采集 {'开' if record else '关'}")
    room = '新贵场' if integer('场次   1 新贵场   2 富豪场',1,2,1)==1 else '富豪场'
    games = integer('最多运行局数（0 不限局数，F8 停止，每局手动匹配）',0,999,1)
    budget, cap = 12000,None
    if play:
        print('操作可能受游戏规则限制，识别错误可能导致误购。只在游戏前台操作，F8 停止。')
        print('金额填原始币数。每局重新计算上限，入场费另计，线索拍卖需手动。')
        budget = integer('每局个人线索总预算，0 禁用购买',0,100000,12000)
        cap = integer('每局终拍出价上限，0 禁用终拍提交',0,20000000,0)
    args = argparse.Namespace(room=room,games=games,play=play,record=record,
                              clue_budget=budget,max_bid=cap)
    collect(args,predict)


if __name__=='__main__':
    try:
        main()
    except (KeyboardInterrupt,EOFError):
        print('已停止')
    except ValueError as exc:
        print(exc)
