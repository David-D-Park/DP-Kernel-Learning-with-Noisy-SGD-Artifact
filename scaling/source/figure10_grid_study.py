"""Expanded Figure 10 study. Run from an isolated source snapshot on a GPU."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

import theory_scaling_experiment as sq
import theory_scaling_huber_mse_experiment as hub
import tune_theory_baseline as wang

SIZES = [2**k for k in range(5, 16)]
OLD = SIZES[4:9]
GRID = dict(cM=[.25,.5,.75,1,1.5,2,3], cb=[.25,.5,.75,1,1.5,2,3],
            cT=[.5,1,2,3,4,6,8,12,16], eta=[.001,.003,.006,.01,.02,.03,.05,.1,.2],
            G=[.5,1,1.5,2,3,4])
LAM = sorted(set(np.geomspace(.01,100,25).tolist() + [.03,.1,.3,1,3,10,30]))
METHODS = ['Alg1','Alg2','Ridge','ObjPert']


def batch_steps(n, cfg):
    return min(n,max(1,round(cfg['cb']*n**.75))), max(1,round(cfg['cT']*math.sqrt(n)))


def fit(method, cfg, z, y, zv, yv, seed):
    n = len(y)
    delta = n**-2
    if method in ('Alg1','Alg2'):
        mod = sq if method == 'Alg1' else hub
        mod.GRADIENT_CLIP = cfg['G']
        b,t = batch_steps(n,cfg)
        sigma = cfg['G']*math.sqrt(8*t*math.log(1/delta))/n
        w,frac = mod.noisy_sgd_fit(z,y,eta=cfg['eta'],b=b,steps=t,sigma=sigma,seed=seed+100000+n,
                                   without_replacement=cfg.get("sampling") == "without_replacement")
        detail = dict(b=b,T=t,sigma=sigma,clipped_fraction=frac)
    elif method == 'ObjPert':
        w,lam,_,_ = hub.objective_perturbation_fit(z,y,zv,yv,n=n,delta=delta,seed=seed+300000+n,lambda_constants=LAM)
        detail = dict(ridge_lambda=lam)
    elif method == 'Ridge':
        lam,_,_ = sq.choose_ridge_lambda(z,y,zv,yv,n=n,delta=delta,seed=seed+300000+n,lambda_constants=LAM)
        w = sq.private_ridge_fit(z,y,ridge_lambda=lam,delta=delta,seed=seed+300000+n)
        detail = dict(ridge_lambda=lam)
    else:
        (_,w,chosen),trials,_ = wang.select(z,y,zv,yv,delta,seed+200000+n)
        detail = dict(chosen=chosen,trials=trials)
    score = hub.validation_loss(zv,yv,w)
    if not math.isfinite(score):
        raise ValueError((method,cfg,seed,score))
    return w,score,detail


def inputs(data, n, cm, seed, device):
    m = sq.feature_dimension(n,cm)
    freq = sq.sample_frequencies(m,seed+50000)
    return [sq.to_tensor(sq.rff(data[k][:n],freq,m),device) for k in ('x_train','x_val')]


def calibrate(out,device,without_replacement=False):
    n = 2048
    seeds = [sq.BASE_SEED+1000+i for i in range(3)]
    data = {s:sq.make_base_data(n,1,s) for s in seeds}
    results = {}
    for method in (METHODS[:2] if without_replacement else METHODS):
        cfg = dict(cM=.5,cb=1,cT=4,eta=.03,G=2) if method in ('Alg1','Alg2') else dict(cM=.5)
        trials = []
        axes = list(cfg)
        if without_replacement:
            cfg["sampling"] = "without_replacement"
        for axis in axes:
            values = []
            for value in GRID[axis]:
                candidate = dict(cfg,**{axis:value})
                if 'cb' in cfg and any(batch_steps(k,candidate)[0] < k/(2*math.sqrt(batch_steps(k,candidate)[1])) for k in SIZES):
                    continue
                scores = []
                for seed,d in data.items():
                    z,zv = inputs(d,n,candidate['cM'],seed,device)
                    _,score,_ = fit(method,candidate,z,sq.to_tensor(d['y_train'],device),zv,sq.to_tensor(d['y_val'],device),seed)
                    scores.append(score)
                values.append((np.mean(scores),value))
                trials.append(dict(axis=axis,config=candidate,validation_mse=scores))
            cfg[axis] = min(values)[1]
        results[method] = dict(config=cfg,trials=trials)
        print(method,cfg,flush=True)
    sq.atomic_json(out/'calibration.json',dict(n=n,seeds=seeds,grid=GRID,lambda_constants=LAM,methods=results))


def produce(args,device):
    calibration = {} if args.group=='wang' else json.loads((args.out/'calibration.json').read_text())['methods']
    methods = METHODS
    if args.group == 'sgd-wor':
        methods = METHODS[:2]
        if any(calibration[m]['config'].get('sampling') != 'without_replacement' for m in methods):
            raise ValueError('Without-replacement calibration required')
    elif args.group == 'wang':
        methods = ['OutPert']
    for rep in range(args.first_rep+args.slot,args.reps,args.shards):
        seed = sq.BASE_SEED+10000+rep
        for anchor, sizes in itertools.groupby(SIZES,key=lambda n:8192 if n<=8192 else 32768):
            jobs = [(n,method) for n in sizes for method in methods
                    if not (method=='OutPert' and rep<20 and n in OLD)]
            jobs = [(n,m) for n,m in jobs if not (args.out/f'{m}_{rep}_{n}.json').exists()]
            if not jobs:
                continue
            d = sq.make_base_data(anchor,32768,seed)
            for n,method in jobs:
                cfg = dict(cM=.5) if method=='OutPert' else calibration[method]['config']
                z,zv = inputs(d,n,cfg['cM'],seed,device)
                w,score,detail = fit(method,cfg,z,sq.to_tensor(d['y_train'][:n],device),zv,sq.to_tensor(d['y_val'][:n],device),seed)
                m = len(w)
                freq = sq.sample_frequencies(m,seed+50000)
                errors = []
                for start in range(0,32768,1024):
                    sl = slice(start,start+1024)
                    zt = sq.to_tensor(sq.rff(d['x_test'][sl],freq,m),device)
                    errors.append(hub.test_losses(zt,sq.to_tensor(d['f_test'][sl],device),w)[0])
                mse = float(np.mean(errors))
                if not math.isfinite(mse):
                    raise ValueError((method,n,rep,mse))
                sq.atomic_json(args.out/f'{method}_{rep}_{n}.json',dict(method=method,rep=rep,n=n,seed=seed,M=m,anchor=anchor,
                    config=cfg,validation_mse=score,test_mse=mse,details=detail))
                print(method,rep,n,mse,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['calibrate','wang','expanded','calibrate-wor','sgd-wor'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--slot',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--first-rep',type=int,default=0)
    parser.add_argument('--reps',type=int,default=20,help='Exclusive upper repetition ID')
    args = parser.parse_args()
    if not (0 <= args.first_rep < args.reps and 0 <= args.slot < args.shards):
        parser.error('Invalid repetition range or shard')
    args.out.mkdir(parents=True,exist_ok=True)
    device = sq.require_cuda('cuda:0')
    if args.group in ('calibrate','calibrate-wor'):
        calibrate(args.out,device,args.group=='calibrate-wor')
    else:
        produce(args,device)
