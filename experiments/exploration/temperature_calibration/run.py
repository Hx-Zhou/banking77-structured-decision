"""Run from the project root. Validation is separate from the final test."""
import argparse
from datetime import datetime
from pathlib import Path
import hashlib
import json
import sys
import csv
import numpy as np
from .calibration import scaled, temperature
from .analyze_epochs import crossfit, METHODS
from .evaluate import metrics

ROOT = Path('outputs/exploration/temperature_calibration')
TRAIN = {'sft':'20261227-164924_s42','listwise':'20261227-174654_s42'}
STRATEGY = 'structured_probability'
BASE = Path('outputs/baselines')/STRATEGY
SOURCE = '03bf300e24675c1a9f5ad28faf6527fb29260dda'


def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(folder,n,names):
    path=folder/'predictions.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if len(rows)!=n or any(i!=r['row'] for i,r in enumerate(rows)):
        raise ValueError(f'Incomplete or unordered rows: {path}')
    y=np.array([r['gold_id'] for r in rows])
    p=np.array([r['probabilities'] for r in rows],dtype=np.float64)
    if p.shape!=(n,77) or not np.all(p>0) or not np.isfinite(p).all() or np.max(abs(p.sum(1)-1))>1e-9:
        raise ValueError(f'Invalid probabilities: {path}')
    pred=p.argmax(1)
    for i,r in enumerate(rows):
        if not 0<=y[i]<77 or names[y[i]]!=r['gold_label'] or pred[i]!=r['prediction_id'] or names[pred[i]]!=r['prediction_label']:
            raise ValueError(f'Label mismatch: {path} row {i}')
    z=np.log(p)
    m=metrics(z,y)
    if (folder/'metrics.json').exists():
        ref=json.loads((folder/'metrics.json').read_text())
        if ref['label_names']!=names or any(abs(ref[k]-m[k])>1e-10 for k in ('accuracy','macro_f1','ece')):
            raise ValueError('Baseline metrics mismatch')
        latency=ref['mean_latency_seconds']
    else:
        meta=json.loads((folder/'source.json').read_text())
        if meta['labels']!=names or meta['split']!=folder.parent.name or meta['model']!=folder.parents[1].name:
            raise ValueError('Wrong inference source')
        latency=float(np.mean([r['latency_seconds'] for r in rows]))
    return z,y,dict(path=str(path),sha256=digest(path),original_latency_seconds=latency)


def save_predictions(root,lp,y,names,initial,fold=None,temp=None):
    pred=lp.argmax(1)
    if not np.array_equal(pred,initial):
        raise AssertionError('Temperature scaling changed a class')
    stats=metrics(lp,y)
    stats['changed_predictions']=0
    dump(root/'metrics.json',dict(**stats,label_names=names))
    with (root/'predictions.jsonl').open('w') as out:
        for i,(p,truth,guess) in enumerate(zip(np.exp(lp),y,pred)):
            r=dict(row=i,gold_id=int(truth),gold_label=names[truth],prediction_id=int(guess),
                   prediction_label=names[guess],prediction_option_number=int(guess)+1,probabilities=p.tolist())
            if fold is not None:
                r['held_out_fold']=int(fold[i])
            if temp is not None:
                r['temperature']=float(temp[i])
            out.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    return stats


def bootstrap(outs,y,seed,reps=2000):
    # Paired resampling of rows, fixed fitted temperatures (including OOF predictions).
    rng=np.random.default_rng(seed)
    idx=np.arange(len(y))
    draws=[]
    for m in METHODS:
        lp=outs[m]
        conf=np.exp(lp.max(1))
        bins=np.searchsorted(np.arange(1,15)/15,conf,side='right')
        draws.append((bins,(lp.argmax(1)==y)-conf,-lp[idx,y]))
    records=[]
    for _ in range(reps):
        j=rng.integers(0,len(y),len(y))
        records.append([[np.abs(np.bincount(b[j],weights=d[j])).sum()/len(y),nll[j].mean()] for b,d,nll in draws])
    arr=np.array(records)
    return {f'{METHODS[i]}_minus_{METHODS[j]}':dict(zip(['ece','nll'],np.quantile(arr[:,i]-arr[:,j],[.025,.975],axis=0).T.tolist()))
            for i,j in [(1,0),(2,0),(2,1)]}


def analyze(model,run_id,seed,names,final,ys):
    dest=ROOT/model/run_id
    dest.mkdir(exist_ok=False,parents=True)
    if model=='base':
        folders={0:Path('experiments/exploration/temperature_calibration/inputs/base')/'validation'/STRATEGY}
        best=0
        checkpoint='Qwen3-0.6B'
    else:
        train=Path('outputs/training')/model/TRAIN[model]
        run=json.loads((train/'run.json').read_text())
        best=int(run['best_checkpoint'].split('-')[-1])
        checkpoint=str(train/run['best_checkpoint'])
        folders={k:train/'eval'/'validation'/f'epoch-{k:03d}'/STRATEGY for k in range(1,5)}
    summary={'model':model,'best_epoch':best,'checkpoint':checkpoint,'seed':seed,'upstream':SOURCE,
             'command':['python','-m',__spec__.name,*sys.argv[1:]],
             'base_model':'Qwen3-0.6B','bootstrap_reps':2000,'bootstrap_seed':seed,
             'ece_bins':15,'threshold':0.95,'python':sys.version.split()[0],'run_id':run_id,'numpy':np.__version__,'epochs':{},
             'code_sha256':{p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}}
    for epoch,folder in folders.items():
        z,y,source=load(folder,1001,names)
        if not np.array_equal(ys.setdefault('validation',y),y):
            raise ValueError('Validation alignment mismatch')
        details,outs,group=crossfit(z,y,seed)
        details['source']=source
        details['validation_fit_nll']={
            m:metrics(scaled(z,theta),y)['nll'] for m,theta in details['params'].items()
        }
        summary['epochs'][epoch]=details
        if epoch==best:
            params=details['params']
            details['oof_paired_bootstrap_95']=bootstrap(outs,y,seed)
            for m,lp in outs.items():
                details['validation_oof'][m]['ece_sensitivity']={k:metrics(lp,y,k)['ece'] for k in [10,15,20,30]}
            for method,lp in outs.items():
                save_predictions(dest/'eval'/'validation_oof'/method/STRATEGY,lp,y,names,z.argmax(1),group)
        print(model,epoch,round(details['temperature'],4),*[round(details['validation_oof'][m]['ece'],6) for m in METHODS])
    dump(dest/'analysis'/'frozen_parameters.json',params)
    if final:
        testfolder=BASE if model=='base' else train/'eval'/f'test-epoch-{best:03d}'/STRATEGY
        z,y,source=load(testfolder,3080,names)
        if not np.array_equal(ys.setdefault('test',y),y):
            raise ValueError('Test alignment mismatch')
        summary['test_source']=source
        summary['test']={}
        preds={}
        for m in METHODS:
            t=temperature(z,params[m])
            lp=scaled(z,params[m])
            stats=save_predictions(dest/'eval'/'test'/m/STRATEGY,lp,y,names,z.argmax(1),temp=t)
            stats['temperature_quantiles']=np.quantile(t,[0,.05,.5,.95,1]).tolist()
            stats['ece_sensitivity']={b:metrics(lp,y,b)['ece'] for b in [10,15,20,30]}
            summary['test'][m]=stats
            preds[m]=lp
        summary['paired_bootstrap_95']=bootstrap(preds,y,seed)
    dump(dest/'run.json',summary)
    with (dest/'analysis'/'comparison.csv').open('w') as f:
        writer=csv.writer(f)
        keys='accuracy macro_f1 ece nll brier confidence gap high_count high_wrong'.split()
        writer.writerow(['split','epoch','method','a_full_valid','b_full_valid',*keys])
        for k,d in summary['epochs'].items():
            for m,v in d['validation_oof'].items():
                writer.writerow(['validation_oof',k,m,*d['params'][m],*[v[key] for key in keys]])
        for m,v in summary.get('test',{}).items():
            writer.writerow(['test',best,m,*params[m],*[v[key] for key in keys]])


def write_results(run_id):
    path=ROOT/'sft'/run_id/'analysis'/'results.csv'
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        keys='accuracy macro_f1 ece nll brier confidence high_count high_wrong changed_predictions'.split()
        writer.writerow(['model','epoch','method','a','b','test_median_T','validation_fit_nll',
                         *['test_'+k for k in keys],'delta_ece_ci_low','delta_ece_ci_high'])
        for model in ('base',*TRAIN):
            run=json.loads((ROOT/model/run_id/'run.json').read_text())
            epoch=run['best_epoch']
            fit=run['epochs'][str(epoch)]
            for m,v in run['test'].items():
                delta=run['paired_bootstrap_95'].get(m+'_minus_uncalibrated')
                ci=delta['ece'] if delta else ('','')
                writer.writerow([model,epoch,m,*fit['params'][m],v['temperature_quantiles'][2],
                                 fit['validation_fit_nll'][m],*[v[k] for k in keys],*ci])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--final',action='store_true',help='Include all three validation/test pairs')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--run-id')
    args=p.parse_args()
    run_id=args.run_id or datetime.now().strftime('%Y%m%d-%H%M%S')+f'_s{args.seed}'
    if Path(run_id).name!=run_id or run_id in ('','.','..'):
        p.error('Invalid run directory')
    names=json.loads((BASE/'metrics.json').read_text())['label_names']
    ys={}
    print(run_id)
    models=['base',*TRAIN] if args.final else list(TRAIN)
    if any((ROOT/model/run_id).exists() for model in models):
        p.error('Run directory already exists. Choose a new ID.')
    for model in models:
        analyze(model,run_id,args.seed,names,args.final,ys)
    if args.final:
        write_results(run_id)

if __name__=='__main__':
    main()
