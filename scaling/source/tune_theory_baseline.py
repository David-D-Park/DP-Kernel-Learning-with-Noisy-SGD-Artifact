"""Validation-tune Wang--Guo output perturbation at every sample size.

Uses a common SGD index stream across learning rates; noise is drawn separately
at each checkpoint. This preserves each candidate's marginal training law.
Validation selection is non-private and must be reported as such.
"""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import theory_scaling_experiment as core

EPOCHS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
ETAS = [1e-7, 1e-6, 1e-5, 1e-4, 3e-4, .001, .003, .01, .03, .1]


def select(z, y, zv, yv, delta, seed):
    n, m = z.shape
    checkpoints = {max(1, round(e*n)): e for e in EPOCHS}
    eta = torch.tensor(ETAS, device=z.device, dtype=z.dtype)
    w = torch.zeros((len(ETAS),m), device=z.device, dtype=z.dtype)
    rng = torch.Generator(device=z.device).manual_seed(seed)
    noise_rng = torch.Generator(device=z.device).manual_seed(seed+1)
    best = (float('inf'),None,None)
    trials = []
    start = time.perf_counter()
    for step in range(1,max(checkpoints)+1):
        index = torch.randint(n,(1,),device=z.device,generator=rng)
        x = z[index].squeeze(0)
        target = y[index].squeeze(0)
        w -= eta[:,None] * ((w @ x-target)[:,None]*x)
        if step not in checkpoints:
            continue
        for j, rate in enumerate(ETAS):
            # Conservative step-size condition in Theorem 1 for norm-one maps.
            if rate >= 1/(math.log(step)+1):
                continue
            sigma = core.output_perturbation_sigma(n,step,rate,delta)
            candidate = w[j] + sigma*torch.randn(m,device=z.device,dtype=z.dtype,generator=noise_rng)
            score = core.validation_loss(zv,yv,candidate)
            row = dict(epoch=checkpoints[step],T=step,eta=rate,sigma=sigma,validation_loss=score)
            trials.append(row)
            if math.isfinite(score) and score < best[0]:
                best = (score,candidate.clone(),row)
    if best[1] is None:
        raise RuntimeError('No finite validation candidate')
    return best, trials, time.perf_counter()-start


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--sample-sizes',default='512,1024,2048,4096,8192')
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--test-size',type=int,default=32768)
    args=p.parse_args()
    device=core.require_cuda('cuda:0')
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    calibration=json.loads(args.calibration.read_text())
    sizes=list(map(int,args.sample_sizes.split(',')))
    core.atomic_json(out/'design.json',dict(epochs=EPOCHS,eta=ETAS,selection='non-private validation',
        calibration=str(args.calibration),calibration_values=calibration,seed=core.BASE_SEED,
        sizes=sizes,reps=args.reps,test_size=args.test_size,noise_reference='10.1007/s11766-024-5037-0, p.21'))
    for rep in range(args.reps):
        seed=core.BASE_SEED+10000+rep
        data=core.make_base_data(max(sizes),args.test_size,seed)
        freq=core.sample_frequencies(core.feature_dimension(max(sizes),calibration['cM']),seed+50000)
        for n in sizes:
            dest=out/f'rep{rep}_n{n}.json'
            if dest.exists():
                continue
            m=core.feature_dimension(n,calibration['cM'])
            z,zv,zt=core.prepare_features(data,freq,n,m,device)
            y=core.to_tensor(data['y_train'][:n],device)
            yv=core.to_tensor(data['y_val'][:n],device)
            (score,w,chosen),trials,seconds=select(z,y,zv,yv,n**-2,seed+200000+n)
            loss,raw=core.test_losses(zt,core.to_tensor(data['f_test'],device),w)
            core.atomic_json(dest,dict(method='Output perturbation',rep=rep,n=n,M=m,
                chosen=chosen,excess_loss=loss,unclipped_excess_loss=raw,
                search_time_seconds=seconds,trials=trials))
            print(f'COMPLETE rep={rep} n={n} validation={score} excess={loss}',flush=True)
    print('BASELINE_TUNING_END RC 0',flush=True)


if __name__=='__main__':
    main()
