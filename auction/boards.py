"""Independent receipt labels. Never infer a missing item from a solver layout."""
from hashlib import sha256
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .metadata import DATA

CATALOG = {m['id']:m for m in DATA['items']}
SHAPES = {(m['w'],m['h']) for m in CATALOG.values()}
SUPPORT = {}
for m in CATALOG.values():
    for q in (None, m['q']):
        SUPPORT.setdefault((m['w'],m['h'],q), []).append(m['price'])


def geometry(m):
    return m['x'],m['y'],m['w'],m['h']


def _reading(board):
    """Validate indices as well as rectangles. Zero is empty, -1 unknown."""
    if (board['rows'],board['cols'])!=(10,12) or not 0<len(board['items'])<=120:
        raise ValueError
    grid = board['grid']
    if (len(grid)!=10 or any(len(row)!=12 for row in grid)
            or any(type(v)!=int or v < -1 for row in grid for v in row)):
        raise ValueError
    result = {}
    covered = 0
    for i,item in enumerate(board['items'],1):
        box = geometry(item)
        x,y,w,h = box
        if (not all(type(v)==int for v in box) or (w,h) not in SHAPES
                or not 1<=x<=13-w or not 1<=y<=11-h
                or any(grid[r][c]!=i for r in range(y-1,y+h-1) for c in range(x-1,x+w-1))):
            raise ValueError
        covered += w*h
        result[box] = item
    if covered!=sum(v>0 for row in grid for v in row):
        raise ValueError
    if board['status']=='complete' and (covered!=board['occupied_cells'] or
                                        any(-1 in row for row in grid)):
        raise ValueError
    return result


def _conflicts(board, state, actual):
    items = board['items']
    known = state.get('known',{})
    if known.get('cells',board['occupied_cells'])!=board['occupied_cells']:
        yield '与已知总格数冲突'
    minimum = known.get('min_cells', 0)
    if type(minimum) is not int or not 0 <= minimum <= board['occupied_cells']:
        yield '与拍前占格下界冲突'
    if known.get('8201',len(items))!=len(items):
        yield '与已知总件数冲突'
    boxes = {geometry(m):m for m in items}
    for seen in state.get('items',[]):
        after = boxes.get(geometry(seen))
        if not after:
            yield '与拍前可见轮廓冲突'
            break
        if any(k in after and k in seen and after[k]!=seen[k] for k in ('q','id','cat','price')):
            yield '与拍前可见物品信息冲突'
            break
    for i,quality in enumerate('CBASZ',8202):
        count = known.get(str(i))
        if count is not None:
            found = sum(m.get('q')==quality for m in items)
            if not found<=count<=found+len(items)-board['graded']:
                yield f'与已知 {quality} 级件数冲突'
    low = high = 0
    for item in items:
        values = ([item['price']] if 'price' in item else
                  SUPPORT[item['w'],item['h'],item.get('q')])
        low += min(values)
        high += max(values)
    if not low<=actual<=high:
        yield '图鉴价格范围与结算箱值冲突'


def _unavailable(issue):
    return dict(schema=1,source='settlement_screen',status='unavailable',
                verified_frames=0,issues=[issue])


def consensus(first, second, state, actual):
    """Require two compatible receipt readings. Attribute masks use absent keys."""
    try:
        if not first or not second:
            return _unavailable('未取得两帧可解析的结算棋盘')
        problems = [s for frame in (first,second) for s in frame.get('issues',[])
                    if s in ('结算动画过亮，无法确认棋盘底色','悬停价签遮挡部分棋盘',
                             '未读到揭晓后的棋盘','结算棋盘读取失败')]
        if 'unavailable' in (first['status'],second['status']):
            return _unavailable(problems[0] if problems else '未取得两帧可解析的结算棋盘')
        a,b = _reading(first),_reading(second)
        grid = [[0 if x==y==0 else -1 for x,y in zip(r,s)]
                for r,s in zip(first['grid'],second['grid'])]
        issues = list(dict.fromkeys(problems))
        if a.keys()!=b.keys():
            issues.append('两帧物品边界不一致')
        if first['status']!='complete' or second['status']!='complete':
            issues.append('部分格子或边界未核实')
        items = []
        occupied = 0
        for box in sorted(a.keys() & b.keys(),key=lambda p:(p[1],p[0])):
            x,y,w,h = box
            item = dict(x=x,y=y,w=w,h=h)
            left,right = a[box],b[box]
            q = left.get('q')
            if q and q==right.get('q') and (w,h,q) in SUPPORT:
                item['q'] = q
                ref = CATALOG.get(left.get('id'))
                if (ref and ref['id']==right.get('id') and (ref['w'],ref['h'],ref['q'])==(w,h,q)
                        and all(m.get(k,ref[k])==ref[k] for m in (left,right) for k in ('cat','price'))):
                    item.update({k:ref[k] for k in ('id','name','cat','price')})
            items.append(item)
            occupied += w*h
            for r in range(y-1,y+h-1):
                for c in range(x-1,x+w-1):
                    grid[r][c] = len(items)
        if not items:
            return _unavailable('两帧没有一致的物品轮廓')
        result = dict(schema=1,source='settlement_screen',verified_frames=2,
                      rows=10,cols=12,grid=grid,items=items,occupied_cells=occupied,
                      identified=sum('id' in m for m in items),
                      graded=sum('q' in m for m in items),issues=issues)
        if first.get('identity_issue') or second.get('identity_issue'):
            result['identity_issue'] = '图鉴价格与结算金额矛盾，已舍弃物品身份'
        if not issues:
            issues.extend(_conflicts(result,state,actual))
        result['status'] = 'partial' if issues else 'complete'
        return result
    except (KeyError,ValueError,TypeError,IndexError,AttributeError,MemoryError):
        return _unavailable('结算棋盘数据不完整或网格校验失败')


def training_board(board, state, actual):
    """Revalidate the stored label independently when rebuilding the dataset."""
    if (isinstance(board,dict) and board.get('source')=='settlement_screen'
            and board.get('schema')==1 and board.get('verified_frames')==2
            and board.get('status')=='complete' and not board.get('issues')):
        clean = consensus(board,board,state,actual)
        if clean['status']=='complete':
            return clean
    return None


def _valid_png(data):
    # A 416×348 BGR crop is < 0.5 MiB even uncompressed.
    return (isinstance(data,bytes) and 32<len(data)<=512*1024
            and data[:16]==b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
            and data[16:24]==b'\x00\x00\x01\xa0\x00\x00\x01\x5c')


def save_crop(parent, data):
    if not _valid_png(data):
        return None
    folder = Path(parent)/'settlement_boards'
    folder.mkdir(exist_ok=True,parents=True)
    target = folder/(sha256(data).hexdigest()+'.png')
    tmp = NamedTemporaryFile(dir=folder,delete=False)
    path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(data)
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)
    return target.name


def load_crop(parent, name):
    if not isinstance(name,str) or not re.fullmatch(r'[a-f0-9]{64}\.png',name):
        raise ValueError('无效的结算棋盘文件名')
    with (Path(parent)/'settlement_boards'/name).open('rb') as f:
        data = f.read(512*1024+1)
    if not _valid_png(data) or sha256(data).hexdigest()+'.png'!=name:
        raise ValueError('结算棋盘文件不完整')
    return data
