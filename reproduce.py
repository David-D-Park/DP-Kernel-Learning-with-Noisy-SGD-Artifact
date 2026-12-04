"""Offline release replay. All inputs are package-relative; no GPU or SSH is used."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'training/support'))
from summarize_validation_selection import parameter_axes

DATASETS = {27:'PUMADYN-32NM',25:'PUMADYN-32FM',24:'PUMADYN-32FH',28:'Gas Sensor Drift',30:'SUSY',34:'Bank'}
def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while chunk := f.read(1 << 20): h.update(chunk)
    return h.hexdigest()

def read(p): return json.loads(p.read_text())
def close(x, y): np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12)
def check(ok, msg):
    if not ok: raise ValueError(msg)

def integrity():
    entries = (ROOT/'SHA256SUMS').read_text().splitlines()
    for entry in entries:
        h, name = entry.split('  ', 1)
        check(digest(ROOT/name) == h, 'digest mismatch: ' + name)
    return len(entries)

def load_pair(r, eps_count=5):
    a, f, _ = r.get('method', r.get('key'))
    with np.load(ROOT/r['grid'], allow_pickle=False) as g:
        axes = parameter_axes(a, g, f)
    shape = (10, *(len(x) for _,x in axes), eps_count)
    v,t = [np.load(ROOT/p, mmap_mode='r', allow_pickle=False) for p in r['paths']]
    check(v.shape == t.shape == shape and np.isfinite(v).all() and np.isfinite(t).all(), f'pair/grid mismatch: {r["paths"]}')
    return axes,v,t

def score(v,t,ids,factor):
    """v,t: (run,candidate). ids: (run,draw). Test never influences the index."""
    nr, k = v.shape; count = ids.shape[1]
    check(v.shape==t.shape and ids.shape[0]==nr and count>1 and ids.dtype.kind in 'iu'
          and ids.min()>=0 and ids.max()<k,'invalid selection surface/indices')
    x=t[np.arange(nr)[:,None],ids].astype('float64')
    fixed=v.argmin(axis=1); byrun=x.mean(axis=1)
    mu=byrun.mean(); hw=1.96*np.sqrt(x.var(axis=1,ddof=1).sum()/count)/nr
    return dict(mean=mu*factor,mc95_halfwidth=hw*factor,raw_mean_mse_or_error_fraction=mu,
                raw_mc95_halfwidth=hw,draws=nr*count,draws_per_run=count,
                nonprivate_validation_argmin_test_mean=t[np.arange(nr),fixed].astype('float64').mean()*factor,
                pooled_mc95_halfwidth=1.96*x.std(ddof=1)*factor/np.sqrt(x.size),
                across_10_run_means_normal95_halfwidth=1.96*byrun.std(ddof=1)*factor/np.sqrt(nr)),fixed,byrun*factor

def noisy_indices(v,scale,draws):
    import opendp.prelude as dp
    dp.enable_features('contrib')
    mech=dp.m.make_noisy_max(dp.vector_domain(dp.atom_domain(T=float,nan=False)),
           dp.linf_distance(T=float),dp.max_divergence(),scale=scale,negate=True)
    # Same measurement as original_drivers/runwise_rnm.py; cache native input for speed.
    from opendp import core
    from opendp._convert import py_to_c
    kind=core.measurement_input_carrier_type(mech)
    def one(row):
        native=py_to_c(np.ascontiguousarray(row,dtype=np.float64),core.AnyObjectPtr,kind)
        return np.fromiter((mech(native) for _ in range(draws)),dtype=np.int32,count=draws)
    return np.stack([one(row) for row in v])

def method_label(key):
    alg,feature,loss=key
    if alg=='Noisy_SGD':return {'MSE':'Alg. 1 (MSE)','Huber':'Alg. 2 (Huber)'}.get(loss,'Alg. 2 (Others)')
    if alg=='ObjPert':return f"ObjPert {feature} "+('Huber' if loss=='Huber' else 'Others')
    return {'Closed_Form':'Ridge','Baseline':'OutPert'}[alg]+' '+feature

def real_tables(out=None, fresh=None):
    import configparser
    rows=read(ROOT/'real/records.json')['rows']; by={}
    cert=read(ROOT/'real/provenance/replay-168-100000.json')
    source=ROOT/'real/provenance/results-168-100000.json'; win=ROOT/'real/provenance/winners-168-100000.npz'
    check(digest(source)==cert['summary_sha256'] and digest(win)==cert['winners_sha256'],'original certificate')
    original=read(source)['rows']; check(len(rows)==len(original)==168,'table size')
    seen_hash={}; cached={}
    with np.load(win,allow_pickle=False) as z:
        for r,o in zip(rows,original):
            check(all(r[k]==o[k] for k in o if k not in {'paths','grid','evidence'}),'portable record differs from source')
            exp,ep=r['exp'],r['eps']; key='-'.join(map(str,[exp,*r['method'],ep]))
            for p,h in zip([*r['paths'],r['grid']],[*r['hashes'],r['grid_hash']]):
                if p not in seen_hash:seen_hash[p]=digest(ROOT/p)
                check(seen_hash[p]==h,p)
            pair=tuple(r['paths'])
            if pair not in cached:cached[pair]=load_pair(r)[1:]
            v,t=cached[pair];ei={1:2,10:4}[ep]
            settings=(ROOT/r['grid']).parents[1]/'experiment_settings.ini'
            check(digest(settings)==r['settings_hash'],str(settings))
            cfg=configparser.ConfigParser();cfg.read(settings)
            section=cfg[cfg['General']['data_type']+'_Data']
            nval=section.getint('val_sample_size')
            budget=cfg['Budget'].getfloat('budget_for_parameter_selection'+('_nystrom' if r['method'][1]=='Nystrom' else ''))
            loss_range=1. if exp>=28 else (section.getfloat('y_upper_bound')-section.getfloat('y_lower_bound'))**2
            check(nval==r['nval'] and budget==r['budget'] and (ROOT/'real/evidence'/r['evidence']).is_file(),'settings/evidence mismatch')
            close(2*loss_range/(nval*ep*budget),r['scale'])
            v,t=[a[...,ei].reshape(10,-1) for a in (v,t)]
            check(v.shape==(10,r['candidates']),key)
            ids=z[key] if fresh is None else noisy_indices(v,r['scale'],fresh)
            values,fixed,byrun=score(v,t,ids,100 if r['variance'] is None else 1/r['variance'])
            close(fixed,r['nonprivate_indices'])
            if fresh is None:
                check(ids.shape==(10,10000) and hashlib.sha256(ids.tobytes()).hexdigest()==r['winners_hash'],key)
                close(byrun,r['private_by_run']); close(values['mean'],r['display_mean']); close(values['mc95_halfwidth'],r['display_hw'])
            label=(ep,DATASETS[exp],method_label(r['method']))
            check(label not in by,key); by[label]=values
    check(len(cached)==84 and len(by)==168,'method coverage')
    for ep in (1,10):
        with (ROOT/f'real/reported/epsilon{ep}_runwise_final.csv').open() as f:reference=list(csv.DictReader(f))
        result=[]
        for row in reference:
            vals=by.pop((ep,row['dataset'],row['method']))
            if fresh is None:
                for k,v in vals.items():close(v,float(row[k]))
            result.append(dict(dataset=row['dataset'],method=row['method'],metric=row['metric'],**vals))
        if out:
            out.mkdir(parents=True,exist_ok=True)
            with (out/f'epsilon{ep}_{"fresh" if fresh else "replayed"}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    check(not by,'CSV coverage');return 168*10*(10000 if fresh is None else fresh)

def synthetic():
    from prepare_grouped_comparisons import select
    records=read(ROOT/'synthetic/curves.json')['experiments']; count=0
    for exp,r in records.items():
        check(len(r['methods'])==len({tuple(m['key']) for m in r['methods']})==14,exp)
        for m in r['methods']:
            axes,v,t=load_pair(m)
            for p,h in zip([*m['paths'],m['grid']],[*m['sha256'],m['grid_sha256']]):check(digest(ROOT/p)==h,p)
            check({n:ax.tolist() for n,ax in axes}==m['axes'],'saved axes')
            pts=select(v.mean(axis=0),t,axes,r['epsilons'],1.,False)
            for new,old in zip(pts,m['primary'],strict=True):
                check(new['chosen']==old['chosen'],'synthetic hyperparameter choice')
                for k in ('epsilon','validation','test_repetitions','mean','ci95'):close(new[k],old[k])
            count+=len(pts)
    check(count==210,'synthetic budget coverage');return records

def real_curves():
    """A separate descriptive figure, not the private-selection table."""
    import configparser
    from prepare_grouped_comparisons import select
    records={}; eps=[10.**(k/2) for k in (-2,-1,0,1,2)]
    for r in read(ROOT/'real/records.json')['rows']:
        if r['eps']!=1:continue  # one copy per input pair; both budgets share the grid
        e=str(r['exp']); ax,v,t=load_pair(r)
        cfg=configparser.ConfigParser();cfg.read((ROOT/r['grid']).parents[1]/'experiment_settings.ini')
        ds=cfg['General']['data_type'];rec=records.setdefault(e,dict(dataset=ds,epsilons=eps,methods=[]))
        pts=select(v.mean(axis=0),t,ax,eps,r['variance'] or 1.,False)
        rec['methods'].append(dict(key=r['method'],paths=r['paths'],grid=r['grid'],sha256=r['hashes'],primary=pts,unrestricted=pts))
    return records

def runtime(out=None):
    import csv,gzip
    p=ROOT/'runtime/Noisy_SGD_runtime_T_grid_exp38_MSE_cpu.csv.gz'
    with gzip.open(p,'rt') as f:
        surface=[r for r in csv.DictReader(f) if r['projection_dimension']=='500' and r['requested_iterations']=='136']
    batches=[1,2,8,32,64,256,1024];chosen=[]
    for b in batches:
        rows=[r for r in surface if int(r['batch_size'])==b]
        check(len(rows)==len({(r['stepsize'],r['gradient_clip']) for r in rows})==54,'timing grid')
        r=min(rows,key=lambda x:float(x['validation_performance_mean']))
        chosen.append({k:float(r[k]) for k in ('batch_size','stepsize','gradient_clip','validation_performance_mean','performance_mean','runtime_mean_seconds','parallel_configuration_count')})
    if out:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        out.mkdir(parents=True,exist_ok=True)
        with (out/'exp38_M500_T136.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(chosen[0]));w.writeheader();w.writerows(chosen)
        fig,axes=plt.subplots(1,2,figsize=(7,3.1),layout='constrained')
        for ax,field,name in zip(axes,['performance_mean','runtime_mean_seconds'],['Test MSE','Measured group runtime (s)']):
            ax.plot(batches,[r[field] for r in chosen],'o-');ax.set_xscale('log',base=2);ax.set(xlabel='Mini-batch size',ylabel=name)
        fig.savefig(out/'exp38_M500_T136.png',dpi=180);plt.close(fig)
    return len(chosen)

def scaling():
    import tarfile
    p=ROOT/'scaling'
    with tarfile.open(p/'plot_inputs.tar.gz','r:gz') as tar:
        trials={m.name:json.load(tar.extractfile(m)) for m in tar if m.isfile() and m.name.startswith('results/') and not Path(m.name).name.startswith('.') and m.name.endswith('.json')}
    with (p/'paper/intervals.csv').open() as f:rows=list(csv.DictReader(f))
    check(len({(r['method'],int(r['n'])) for r in rows})==len(rows)==55,'scaling coverage')
    for r in rows:
        method,n=r['method'],int(r['n']);a=[]
        for rep in range(30):
            if method=='OutPert' and rep<20 and 512<=n<=8192:
                d='revision_runs_20261109/theory_baseline' if rep<3 else f'figure10_plus17/w{(rep-3)%2}/baseline'
                v=read(p/'archive'/d/f'rep{rep}_n{n}.json');check(v['method']=='Output perturbation','baseline identity')
                value=2*v['excess_loss']
            else:
                v=trials[f'results/{method}_{rep}_{n}.json'];check(v['method']==method and v['seed']==20271101+rep,'trial identity')
                value=v['test_mse']
            check((v['n'],v['rep'])==(n,rep),'trial index');a.append(value)
        close([np.mean(a),1.96*np.std(a,ddof=1)/np.sqrt(30)],[float(r['mean']),float(r['half_width_95'])])
    return len(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['verify','tables','fresh-rnm','synthetic','scaling','runtime','plots','smoke'])
    p.add_argument('--out',type=Path);p.add_argument('--draws',type=int,default=10000)
    a=p.parse_args()
    if a.action in ('tables','fresh-rnm','plots') and a.out is None:p.error('--out is required')
    if a.out and (a.out.resolve()==ROOT or ROOT in a.out.resolve().parents):p.error('choose an output directory outside the frozen artifact')
    if a.draws<2:p.error('need at least two draws per run')
    if a.action in ('verify','smoke'):print('Checksums:',integrity())
    if a.action in ('tables','fresh-rnm','smoke'):print('Run-matched test lookups:',real_tables(a.out,a.draws if a.action=='fresh-rnm' else None))
    if a.action in ('synthetic','plots','smoke'):
        records=synthetic();print('Synthetic validation-selected points: 210')
    if a.action in ('scaling','plots','smoke'):print('Scaling method/size means and intervals:',scaling())
    if a.action in ('runtime','plots','smoke'):print('Runtime batch sizes:',runtime(a.out/'runtime' if a.out else None))
    if a.action=='plots':
        from plot_grouped_comparisons import plot_group
        records.update(real_curves());a.out.mkdir(parents=True,exist_ok=True)
        (a.out/'curve_points.json').write_text(json.dumps({'experiments':records},indent=1)+'\n')
        for sel,name in [(1,'main_methods'),(0,'all_methods')]:
            for group in [(20,40,41),(24,25,27),(28,30,34)]:plot_group(records,group,a.out/name,sel)
        import shutil,subprocess
        d=a.out/'scaling';(d/'paper').mkdir(parents=True,exist_ok=True)
        for n in ['plot_figure10_paper.py','paper/intervals.csv']:shutil.copyfile(ROOT/'scaling'/n,d/n)
        subprocess.run([sys.executable,str(d/'plot_figure10_paper.py')],check=True)
    if a.action=='smoke':
        # Opposite validation rankings; averaging before choosing or picking the
        # correct index on the wrong test run would fail this check.
        v=np.array([[0.,2.],[2.,0.]])
        t=np.array([[1.,70.],[80.,3.]])
        vals,idx,_=score(v,t,np.array([[0,0],[1,1]]),1.)
        close(idx,[0,1]);close([vals['mean'],vals['mc95_halfwidth']],[2.,0.])
        print('PASS: offline artifact smoke (no refitting or fresh randomness)')
if __name__=='__main__':main()
