"""Read the revealed warehouse on a 1280×800 normalized settlement frame.

This module never receives an auction estimate, pre-bid layout or simulation.
Positions are one based. A positive grid cell indexes items from 1, zero is
observed empty, and -1 means unknown. 'complete' is a geometry status only.
"""
from collections import defaultdict

import cv2
import numpy as np

from auction.metadata import DATA

BOARD_BOX = (589, 231, 1005, 579)
ROWS, COLS = 10, 12
# The game uses a 51.5 px pitch at 1920×1080. Round each boundary separately.
X = tuple(round((886 + 51.5 * i) * 2/3) - BOARD_BOX[0] for i in range(COLS+1))
Y = tuple(round((290 + 51.5 * i) * 2/3) + 40 - BOARD_BOX[1] for i in range(ROWS+1))
CATALOG = defaultdict(list)
for _item in DATA['items']:
    CATALOG[_item['w'], _item['h'], _item['q']].append(_item)
SHAPES = {(w,h) for w,h,_ in CATALOG}


def _edges(gray, boundaries, lanes):
    """Detect a long narrow trough, relative to both sides of a separator.

    JPEG compression and downscaling mix the black divider with the adjacent
    item colours. Static brightness alone can split dark art or merge golds.
    Return 1 for a separator, 0 for continuous art and -1 for a weak boundary.
    """
    rows = np.array(lanes[:-1])[:,None] + np.arange(4,31)
    cols = np.array(boundaries[1:-1])[:,None] + np.arange(-5,5)
    strip = gray[rows[:,None,:,None],cols[None,:,None,:]].astype(np.float32)
    best = np.zeros(strip.shape[:2],dtype=np.float32)
    for start in range(3,7):
        for width in (1,2):
            base = (strip[...,start-2] + strip[...,start+width+1]) * .5
            center = strip[...,start:start+width].mean(-1)
            contrast = (base-center)/(base+30)
            # The drop must extend down almost the entire edge. A dark detail
            # across the centre of an illustration does not meet that test.
            score = np.partition(contrast,2,axis=-1)[...,2]
            np.maximum(best,score,out=best)
    return np.where(best>=.18,1,np.where(best<.095,0,-1))


def _quality(tile):
    """Read only the border hue; the illustration may span several cells."""
    rim = np.concatenate([part.reshape(-1,3) for part in
                          (tile[:3],tile[-3:],tile[3:-3,:3],tile[3:-3,-3:])])
    hue = rim[(rim[:,1]>60) & (rim[:,2]>48),0]
    if len(hue)<len(rim)*.32:
        return None
    bins = {'C':(55,85),'B':(89,118),'A':(125,151),'S':(15,37),'Z':(0,10)}
    votes = {q:np.count_nonzero((hue>=lo)&(hue<=hi)) for q,(lo,hi) in bins.items()}
    votes['Z'] += np.count_nonzero(hue>=171)
    q = max(votes,key=votes.get)
    return q if votes[q]>=max(.62*len(hue),.3*len(rim)) else None


def _components(occupied, vertical, horizontal):
    """Yield edge-connected components and reject unresolved or internal seams."""
    remaining = set(occupied)
    while remaining:
        first = min(remaining)
        remaining.remove(first)
        queue,group = [first],{first}
        cuts,weak = set(),set()
        while queue:
            y,x = queue.pop()
            for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if (yy,xx) not in occupied:
                    continue
                edge = vertical[y,min(x,xx)] if y==yy else horizontal[min(y,yy),x]
                if edge:
                    (weak if edge < 0 else cuts).add((yy,xx))
                elif (yy,xx) in remaining:
                    remaining.remove((yy,xx))
                    group.add((yy,xx))
                    queue.append((yy,xx))
        # In a multi-cell rectangle an interior edge may cross dark artwork.
        # Other paths then independently establish that it is continuous.
        yield group, weak <= group and not cuts.intersection(group)


def _art_score(card, sprite):
    """Compare only the opaque interior of the registered catalogue icon.

    Resample a small grid of pixels at a few scales and sub-cell offsets,
    without keeping a template pyramid or any per-match pixels in memory.
    """
    height,width = card.shape[:2]
    h,w = sprite.shape[:2]
    fit = min(width/w,height/h)
    icon = cv2.resize(sprite,(16,16),interpolation=cv2.INTER_AREA)
    y,x = np.nonzero(icon[:,:,3]>195)
    if len(x)<48:
        return None
    ref = icon[y,x,:3].astype(np.float32)
    axis = np.arange(-1,2,dtype=np.float32)*max(1,min(width,height)*.022)
    scales = np.arange(.6,1.01,.05,dtype=np.float32)*fit
    scale,dx,dy = (a.reshape(-1,1) for a in np.meshgrid(scales,axis,axis))
    xx = (width-1)*.5 + dx + scale*((x.astype(np.float32)-7.5)*w/16)
    yy = (height-1)*.5 + dy + scale*((y.astype(np.float32)-7.5)*h/16)
    samples = cv2.remap(card,xx,yy,cv2.INTER_LINEAR).astype(np.float32)
    diff = samples-ref
    errors = np.einsum('ijk,ijk->i',diff,diff)/ref.size
    best = int(errors.argmin())
    actual = samples[best]
    actual -= actual.mean(axis=0)
    ref -= ref.mean(axis=0)
    norm = np.sqrt(np.sum(actual*actual)*np.sum(ref*ref))
    corr = np.sum(actual*ref)/max(1.,norm)
    return float(errors[best]),float(corr)


def _identity(card, pool, sprites):
    """Require strong matching artwork and a clear margin over all competitors."""
    ranked = []
    for candidate in pool:
        sprite = sprites.get(candidate['id'])
        if sprite is None:
            return None
        score = _art_score(card,sprite)
        if score is None:
            return None
        ranked.append((*score,candidate))
    ranked.sort(key=lambda row:row[0])
    error,corr,winner = ranked[0]
    runner = ranked[1][0] if len(ranked)>1 else float('inf')
    if error<1200 and corr>.87 and error<.7*runner and runner-error>200:
        return winner
    return None


def _has_price_popup(hsv):
    """A hovered price has a bright yellow pill over part of the warehouse."""
    yellow = cv2.inRange(hsv,(20,195,237),(32,255,255))
    mask = cv2.morphologyEx(yellow,cv2.MORPH_CLOSE,np.ones((3,7),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        _,_,w,h = cv2.boundingRect(contour)
        if 35<=w<=110 and 19<=h<=32 and cv2.contourArea(contour)>.35*w*h:
            return True
    return False


def read_settlement_board(im, total=None, sprites=None):
    """Accept a BGR reader frame or the losslessly archived BOARD_BOX crop."""
    if im.shape==(800,1280,3):
        left,top,right,bottom = BOARD_BOX
        im = im[top:bottom,left:right]
    if im.shape!=(BOARD_BOX[3]-BOARD_BOX[1],BOARD_BOX[2]-BOARD_BOX[0],3) or im.dtype!=np.uint8:
        raise ValueError('结算棋盘尺寸或像素格式不匹配')
    hsv = cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    grid = [[-1]*COLS for _ in range(ROWS)]
    result = dict(rows=ROWS,cols=COLS,grid=grid,items=[],issues=[],
                  occupied_cells=0,status='unavailable')
    issues = result['issues']
    sample = hsv[::4,::4]
    # During the prize flash dark slots turn bright and blue items turn cyan.
    if np.mean((sample[:,:,2]>=250) & (sample[:,:,1]<150))>.2:
        issues.append('结算动画过亮，无法确认棋盘底色')
        return result
    if _has_price_popup(hsv):
        issues.append('悬停价签遮挡部分棋盘')
    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    occupied = set()
    uncertain = 0
    for y in range(ROWS):
        for x in range(COLS):
            cell = hsv[Y[y]+5:Y[y+1]-5,X[x]+5:X[x+1]-5,2]
            if cell.mean()>=43 or np.mean(cell>=48)>=.33:
                occupied.add((y,x))
            elif cell.max()<42:
                grid[y][x] = 0
            else:
                uncertain += 1
    if not occupied:
        issues.append('未读到揭晓后的棋盘')
        result['grid'] = [[-1]*COLS for _ in range(ROWS)]
        return result
    if uncertain:
        issues.append(f'{uncertain} 格占用状态不明')
    result['occupied_cells'] = len(occupied)
    # This is only a quality check. Never fill gaps or infer missing rectangles.
    if len(occupied)<88:
        issues.append('可见格数过少，可能尚未完全揭晓')
    if max(y*COLS+x for y,x in occupied)+1!=len(occupied):
        issues.append('底部空格以外仍有缺口')
    vertical = _edges(gray,X,Y)
    horizontal = _edges(gray.T,Y,X).T
    unresolved = 0
    for group, clear in _components(occupied,vertical,horizontal):
        y,x = min(group)
        w = max(c for _,c in group)-x+1
        h = max(r for r,_ in group)-y+1
        if (not clear or (w,h) not in SHAPES or w*h!=len(group)
                or any(c<x for _,c in group)):
            unresolved += len(group)
            continue
        item = dict(x=x+1,y=y+1,w=w,h=h)
        q = _quality(hsv[Y[y]+3:Y[y+h]-3,X[x]+3:X[x+w]-3])
        if q and (w,h,q) in CATALOG:
            item['q'] = q
            if sprites is not None:
                card = im[Y[y]:Y[y+h],X[x]:X[x+w]]
                identity = _identity(card,CATALOG[w,h,q],sprites)
                if identity:
                    item.update({k:identity[k] for k in ('id','name','cat','price')})
        elif q:
            unresolved += len(group)
            continue
        result['items'].append(item)
        for r,c in group:
            grid[r][c] = len(result['items'])
    if unresolved:
        issues.append(f'{unresolved} 格的边界或品质与图鉴不一致')
    if not any('q' in item for item in result['items']):
        issues.append('未识别出物品底色')
        return result
    result['status'] = 'partial' if issues else 'complete'
    if total and sprites is not None:
        identified = [item for item in result['items'] if 'price' in item]
        subtotal = sum(item['price'] for item in identified)
        all_known = not issues and len(identified)==len(result['items'])
        if subtotal>total or (all_known and subtotal!=total):
            result['identity_issue'] = '图鉴价格与结算金额矛盾，已舍弃物品身份'
            for item in identified:
                for key in ('id','name','cat','price'):
                    item.pop(key)
    return result
