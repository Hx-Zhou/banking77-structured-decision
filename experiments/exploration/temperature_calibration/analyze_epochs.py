"""Five-fold cross-fitting. The global fits are saved only for the held-out test."""
import numpy as np
from .calibration import fit, scaled, temperature, folds
from .evaluate import metrics

METHODS = ('uncalibrated','calibrated','adaptive')


def crossfit(z,y,seed=42):
    group = folds(y,seed)
    outs = {m:np.empty_like(z) for m in METHODS}
    fits = []
    for k in range(5):
        test = group==k
        train = ~test
        entry = {'fold':k,'held_out':int(test.sum())}
        for method in METHODS:
            theta = (0.,0.) if method==METHODS[0] else fit(z[train],y[train],method==METHODS[2])
            entry[method]=theta
            outs[method][test]=scaled(z[test],theta)
        fits.append(entry)
    params = {m:fit(z,y,m=='adaptive') for m in METHODS[1:]}
    params[METHODS[0]] = (0.,0.)
    info = dict(params=params,temperature=float(np.exp(params['calibrated'][1])),
                folds=fits,validation_oof={m:metrics(lp,y) for m,lp in outs.items()})
    return info, outs, group
