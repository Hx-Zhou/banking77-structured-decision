"""Offline audit: recover held-out probabilities, check inputs, folds, metrics and rankings."""
import argparse
import json
import numpy as np
from pathlib import Path
from .calibration import scaled, temperature, fit, folds
from .run import BASE, ROOT, STRATEGY, METHODS, load, digest


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(cond, path):
    if not cond:
        raise ValueError(f'Inconsistent data or provenance: {path}')


def verify(run_id):
    names=read(BASE/'metrics.json')['label_names']
    golds={}
    for model in ['base','sft','listwise']:
        dest=ROOT/model/run_id
        meta=read(dest/'run.json')
        best=meta['epochs'][str(meta['best_epoch'])]
        params=read(dest/'analysis/frozen_parameters.json')
        require(params==best['params'] and meta['model']==model,dest)
        for epoch,d in meta['epochs'].items():
            folder=Path.cwd()/d['source']['path']
            require(digest(folder)==d['source']['sha256'],folder)
            valid,truth,_=load(folder.parent,1001,names)
            require(np.array_equal(golds.setdefault('validation',truth),truth),folder)
            if int(epoch)==meta['best_epoch']:
                x=valid
                for method in METHODS[1:]:
                    np.testing.assert_allclose(params[method],fit(x,truth,method=='adaptive'),atol=1e-6)
        for split,n,source,record in [('validation_oof',1001,best['source'],best['validation_oof']),
                                      ('test',3080,meta['test_source'],meta['test'])]:
            folder=(Path.cwd()/source['path']).parent
            z,y,src=load(folder,n,names)
            require(src['sha256']==source['sha256'],folder)
            require(np.array_equal(golds.setdefault(split,y),y),dest)
            group=folds(y,meta['seed'])
            for method in METHODS:
                base=dest/'eval'/split/method/STRATEGY
                rows=[json.loads(s) for s in (base/'predictions.jsonl').read_text().splitlines()]
                require(len(rows)==n and all(i==r['row'] and r['gold_id']==y[i] and
                        r['prediction_id']==z[i].argmax() and r['gold_label']==names[y[i]] and
                        r['prediction_label']==names[z[i].argmax()] for i,r in enumerate(rows)),base)
                if split=='test':
                    ref=scaled(z,params[method])
                    np.testing.assert_allclose([r['temperature'] for r in rows],temperature(z,params[method]),atol=1e-10)
                else:
                    require(all(r['held_out_fold']==group[i] for i,r in enumerate(rows)),base)
                    ref=np.empty_like(z)
                    for fold in best['folds']:
                        held=group==fold['fold']
                        theta=(0.,0.) if method==METHODS[0] else fit(z[~held],y[~held],method=='adaptive')
                        np.testing.assert_allclose(theta,fold[method],atol=1e-6)
                        ref[held]=scaled(z[held],fold[method])
                p=np.array([r['probabilities'] for r in rows])
                np.testing.assert_allclose(p,np.exp(ref),rtol=1e-10,atol=1e-14)
                np.testing.assert_allclose(p.sum(1),1,atol=1e-12,rtol=0)
                require(np.array_equal(p.argmax(1),z.argmax(1)),base)
                hit=(p.argmax(1)==y)
                conf=p.max(1)
                ece=0.
                for b in range(15):
                    mask=(conf>=b/15)&((conf<(b+1)/15)|(b==14))
                    ece+=abs((conf[mask]-hit[mask]).sum())/n
                truth=np.eye(77)[y]
                pred=np.eye(77)[p.argmax(1)]
                f1=np.mean(2*(truth*pred).sum(0)/(truth+pred).sum(0))
                for k,value in dict(accuracy=hit.mean(),macro_f1=f1,ece=ece,
                                    nll=-np.log(p[np.arange(n),y]).mean(),
                                    brier=((p-truth)**2).sum()/n,confidence=conf.mean(),
                                    high_count=(conf>=.95).sum(),high_wrong=((conf>=.95)&~hit).sum()).items():
                    np.testing.assert_allclose(value,[read(base/'metrics.json')[k],record[method][k]],atol=1e-10,rtol=0)
            print(model,split,n,'rows x 3 methods OK')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    verify(parser.parse_args().run_id)
