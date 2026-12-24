"""Read-only second estimate, computed before resampling from the live evidence."""
import numpy as np

from . import joint, ordered, packing
from .catalog import SHAPE

# 879 elite games vs 100 independent catalogues per grade-count profile.
# Log frequency ratios with five pseudocounts per 500k bin. Rebuild with
# box_prior_study.public_curve()[0]. No personal match or receipt is fitted.
CENTRES=np.arange(250000,8500001,500000)
LOG_RATIO=np.array([-.15871169,.24362208,.36840056,.15224011,-.20131984,.02985296,
                    -.41063690,-.08584999,-.40391352,-.12175176,-.37663236,.05907976,
                    .26298946,.82896690,.88587564,1.25001674,-.07139000])


def support(weights,groups):
    by_shape=np.bincount(groups,weights=weights)
    return 1./float(weights@weights),1./float(by_shape@by_shape)


def modify(w,groups,log,baseline):
    for scale in (1.,.5,.25,.125):
        trial=w*np.exp(scale*log)
        trial/=trial.sum()
        ne,ng=support(trial,groups)
        if ne>=max(40,.8*baseline[0]) and ng>=max(12,.8*baseline[1]):
            return trial,scale,ne,ng
    return w,0.,*baseline


def forecast(e,room,board,y,w):
    if room!=50000 or not np.ptp(y) or (e.packing or {}).get('feasible')==0:
        return None
    info={}
    layout=ordered.model(e,room)
    if layout:
        info['ordered']=layout[1]
    free=[j for j in range(board.shape[1]) if j not in e.grid.placed]
    keys=packing.SIGNATURE[board[:,free]].sum(axis=1)
    groups=np.unique(keys,return_inverse=True)[1].ravel()
    base=support(w,groups)
    info.update(ess=round(base[0],1),shapes=round(base[1],1))
    if base[0]<40 or base[1]<12:
        return info
    log=np.interp(y,CENTRES,LOG_RATIO)
    order=np.argsort(y)
    def median(weights):
        return int(round(y[order[np.searchsorted(np.cumsum(weights[order]),.5)]]))
    adjusted,s,_,_=modify(w,groups,log,base)
    if s:
        info['price_only']=median(adjusted)
    if layout:
        counts=np.count_nonzero(SHAPE[board[:,free]],axis=1)
        # Weak likelihood only. The unknown tail, anchoring, and background
        # size probabilities are approximate. Do not make a zero a veto.
        log+=.25*np.log(np.maximum(.2,layout[0][counts.clip(max=120)]))
    ok=joint.compatible(e,board)
    if ok is not None:
        info['joint_support']=round(float(w@ok),5)
        if ok.any() and not ok.all():
            log+=ok*np.log(1.5)
    new,scale,a,b=modify(w,groups,log,base)
    if scale:
        info.update(median=median(new),scale=scale,adjusted_ess=round(a,1),adjusted_shapes=round(b,1))
    return info
