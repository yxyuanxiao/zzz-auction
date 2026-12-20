"""Shared catalogue information for the viewer, without loading numeric libraries."""
import json
from app_paths import APP_ROOT as ROOT
from app_paths import BUNDLE_ROOT

REF = BUNDLE_ROOT / 'references'
LOG = ROOT / 'local' / 'matches.jsonl'
CATALOG = REF / 'auction-price-solver/auction-data-3.4.json'
if not CATALOG.is_file():
    raise FileNotFoundError('缺少 3.4 图鉴，请先在项目根目录运行 python -X utf8 setup_references.py')
DATA = json.loads(CATALOG.read_bytes())
CLUES = {c['id']: c for c in DATA['clues']}
AGENTS = {a['name']: a['skill'] for a in DATA['agents']}
# The manual calculator has a larger catalogue than the live recognizer.
LIVE_AGENTS = ('叶瞬光',)


def check_live_agent(agent):
    if type(agent) is not str or agent not in LIVE_AGENTS:
        raise ValueError('实时读屏当前仅支持' + '、'.join(LIVE_AGENTS) + '，请核对代理人。')


ROOMS = {0: (80000, 20000), 50000: (250000, 250000), 100000: (600000, 500000)}
GRADES = 'CBASZ'
CATS = ['战术装备', '珠宝饰品', '音像文件', '收藏纪念', '日用服饰', '工业物资']
SIZES = [1, 2, 4, 6]
GROUPS = {
    **{8202+i: (q, 'count') for i, q in enumerate(GRADES)},
    **{8101+i: (q, 'area') for i, q in enumerate(GRADES) if i},
    **{8301+i: (q, 'total') for i, q in enumerate([*GRADES, *CATS])},
    **{8502+i: (q, 'avg') for i, q in enumerate('ASZ')},
    **{8509+i: (CATS[j], 'avg') for i,j in enumerate([0,5,1,2,3,4])},
    **{k: (n, 'avg') for k,n in zip([8515,8516,8518,8519], SIZES)},
}
