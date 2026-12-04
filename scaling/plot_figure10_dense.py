"""Render the 11-size Figure 10 after every repetition has completed."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def slope_triangle(ax, left, right, top, slope):
    bottom = top * (right / left)**slope
    ax.plot([left, right, left, left], [top, bottom, bottom, top],
            color="#283948", linewidth=1.2, zorder=6)
    ax.annotate(f"{slope:.3f}".replace("-", "−"), ((left*right)**.5, bottom),
                xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                color="#283948", fontsize=10)


def render(run, archive, output, reps=20, sgd_only=False, outpert_run=None,
           outpert_reps=None, triangles=False):
    outpert_run = run if outpert_run is None else outpert_run
    outpert_reps = reps if outpert_reps is None else outpert_reps
    workers = ['expanded'] if sgd_only else ['expanded','wang']
    for worker in workers:
        worker_run = outpert_run if worker == 'wang' else run
        if (worker_run/f'{worker}.rc').read_text().strip() != '0':
            raise ValueError(f'{worker} did not finish successfully')
    methods = ['Alg1','Alg2','Ridge','ObjPert','OutPert']
    if sgd_only:
        methods = methods[:2]
    sizes = 2 ** np.arange(5,16)
    output.mkdir(parents=True,exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2,4.7),layout='constrained')
    algorithm_means = None
    rows = []
    slopes = []
    for method in methods:
        count = outpert_reps if method == 'OutPert' else reps
        source = outpert_run if method == 'OutPert' else run
        bootstrap = np.random.default_rng(20261118).integers(count,size=(10000,count))
        values = np.empty((count,len(sizes)))
        for rep in range(count):
            for i,n in enumerate(sizes):
                if method=='OutPert' and rep<20 and 512<=n<=8192:
                    folder = (archive/'revision_runs_20261109/theory_baseline' if rep<3 else
                              archive/'figure10_plus17'/f'w{(rep-3)%2}'/'baseline')
                    row = json.loads((folder/f'rep{rep}_n{n}.json').read_text())
                    assert row['method']=='Output perturbation'
                    value = 2*row['excess_loss']
                else:
                    row = json.loads((source/'results'/f'{method}_{rep}_{n}.json').read_text())
                    assert row['method']==method and row['seed']==20271101+rep
                    value = row['test_mse']
                if (row['n'],row['rep'])!=(n,rep) or not np.isfinite(value) or value<=0:
                    raise ValueError((method,n,rep,value))
                values[rep,i] = value
        means = values.mean(axis=0)
        half = 1.96*values.std(axis=0,ddof=1)/np.sqrt(count)
        rows.extend(zip([method]*len(sizes),sizes,means,half,[count]*len(sizes)))
        label = f'{method} ({count})' if triangles else method
        style = {'Alg1':'o-', 'Alg2':'x--', 'Ridge':'s-', 'ObjPert':'^-', 'OutPert':'D-'}
        line, = ax.loglog(sizes,means,style[method],label=label,markersize=4)

        ax.fill_between(sizes,means-half,means+half,color=line.get_color(),alpha=.14)
        if method=='Alg1' and not triangles:
            for power,style in [(.75,'--'),(.8,':')]:
                ax.loglog(sizes,means[0]*(sizes/sizes[0])**(-power),style,
                          color='0.4',label=f'Reference slope −{power}')
        sampled = values[bootstrap].mean(axis=1)
        fits = []
        for name,sl in [('32-1024',slice(0,6)),('2048-32768',slice(-5,None))]:
            x = np.log(sizes[sl])
            slope = np.polyfit(x,np.log(means[sl]),1)[0]
            slopes_rep = np.polyfit(x,np.log(sampled[:,sl]).T,1)[0]
            slopes.append((method,name,slope,*np.quantile(slopes_rep,[.025,.975])))
            fits.append((slope,slopes_rep))
        if triangles and method == 'Alg1':
            algorithm_means = means.copy()
            for left,right,idx,fit in [(192,368,1,fits[0]),(8192,16384,7,fits[1])]:
                slope_triangle(ax,left,right,means[idx]*.40,fit[0])
        if triangles and method == 'Alg2' and not np.array_equal(algorithm_means,means):
            raise ValueError('Shared slope triangles require coincident algorithm curves')
        difference = fits[1][1]-fits[0][1]
        slopes.append((method,'large_minus_small',fits[1][0]-fits[0][0],*np.quantile(difference,[.025,.975])))
    ax.set(xlabel='Training sample size',ylabel='Excess prediction MSE',xticks=sizes,
           xticklabels=[f'$2^{{{k}}}$' for k in range(5,16)])
    if triangles:
        ax.set_ylim(bottom=min(ax.get_ylim()[0], 0.000051))
        ax.set_title('Triangles show the fitted slopes of Alg1 and Alg2', fontsize=10,loc='left')
    ax.legend(ncol=2,title='Method (repetitions)' if triangles else None)
    fig.savefig(output/'figure10_dense.pdf')
    fig.savefig(output/'figure10_dense.png',dpi=180)
    plt.close(fig)
    for name,header,data in [('intervals',['method','n','mean','half_width_95','repetitions'],rows),
                             ('slopes',['method','range','slope','bootstrap_low','bootstrap_high'],slopes)]:
        with (output/f'{name}.csv').open('w',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--reps',type=int,default=20)
    p.add_argument('--sgd-only',action='store_true')
    p.add_argument('--outpert-run',type=Path)
    p.add_argument('--outpert-reps',type=int)
    p.add_argument('--triangles',action='store_true')
    args = p.parse_args()
    render(args.run,args.archive,args.output,args.reps,args.sgd_only,args.outpert_run,
           args.outpert_reps,args.triangles)
