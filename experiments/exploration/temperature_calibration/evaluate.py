import numpy as np


def metrics(lp,y,bins=15):
    p = np.exp(lp)
    pred = lp.argmax(1)
    hit = (pred==y)
    conf = p.max(1)
    size = p.shape[1]
    count = np.bincount(y,minlength=size)+np.bincount(pred,minlength=size)
    tp = np.bincount(y[hit],minlength=size)
    f1 = (2*tp/np.maximum(count,1)).mean()
    idx = np.searchsorted(np.arange(1,bins)/bins,conf,side='right')
    reliability = []
    ece = 0.
    for i in range(bins):
        mask = idx==i
        if mask.any():
            c, a = conf[mask].mean(), hit[mask].mean()
            ece += mask.mean()*abs(c-a)
            reliability.append(dict(bin=i,count=int(mask.sum()),confidence=float(c),accuracy=float(a)))
    sel = np.arange(len(y)), y
    return dict(sample_count=len(y),accuracy=float(hit.mean()),macro_f1=float(f1),
                ece=float(ece),nll=float(-lp[sel].mean()),
                brier=float(((p*p).sum(1)-2*p[sel]+1).mean()),
                confidence=float(conf.mean()),gap=float(conf.mean()-hit.mean()),bins=reliability,
                high_count=int((conf>=.95).sum()),high_wrong=int(((conf>=.95)&~hit).sum()))
