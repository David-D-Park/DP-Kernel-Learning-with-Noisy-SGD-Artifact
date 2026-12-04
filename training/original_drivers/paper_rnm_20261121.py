"""Two-budget paper rerun. Only this batch is searched. Save the actual OpenDP winners."""
import ast, configparser, hashlib, json, os, sys, time
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import opendp.prelude as dp
from opendp import core
from opendp._convert import py_to_c
AnyObjectPtr=core.AnyObjectPtr
dp.enable_features('contrib')
R=Path(__file__).resolve().parent
D=R/'tables_20261121'
EXPS=(27,25,24,28,30,34)
def get(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
    t=p.with_suffix(f'.{os.getpid()}.tmp');t.write_text(json.dumps(v,allow_nan=False));t.replace(p)
def methods(e):
    other='LogCosh' if e<28 else 'Smoothed_Hinge'
    return ([('Noisy_SGD','RFF',l) for l in ('MSE','Huber',other)] +
            [('Baseline',f,'MSE') for f in ('RFF','Nystrom')] +
            [('Closed_Form',f,'MSE') for f in ('RFF','Nystrom','RP')] +
            [('ObjPert',f,l) for f in ('RFF','Nystrom','RP') for l in ('Huber',other)])
def prepare(group):
    D.mkdir(exist_ok=True); (D/'draws').mkdir(exist_ok=True)
    result={}
    for e in EXPS:
      for a,f,l in methods(e):
        special=e in (28,30) and a=='Closed_Form' and f=='Nystrom'
        if special!=(group=='ny'):continue
        w=R/(('classification_' if e>=28 else 'nystrom_' if f=='Nystrom' else '')+f'exp{e}')
        ed=Path(f'Experiment_{e}'); st=get(w/'state.json');j=a+'-'+l
        cp=w/'parallel'/j/'complete.json';ip=w/'parallel/incumbent.json'
        if special:
            cwd=w/'ridge_nystrom_recovery_20261121'; rec=get(cwd/'complete.json'); evidence=cwd/'complete.json'
        elif j in st['completed']:
            cwd=w;rec=st['completed'][j];evidence=w/'state.json'
        elif cp.exists():
            cwd=cp.parent;rec=get(cp);evidence=cp
        elif ip.exists() and get(w/'parallel/plan.json')['active']==j:
            cwd=w;rec=get(ip);evidence=ip
        else:
            assert e in (28,30) and a=='Closed_Form' and f in ('RFF','RP')
            cwd=w/'parallel'/j;evidence=cwd/'failed.json';assert evidence.exists()
            rec=get(cwd/'started.json')
            assert rec['trainer_hash']==sha(w/'DP_kernel_learning_pytorch.py') and 'torch.OutOfMemoryError:' in (cwd/'training.log').read_text()
        prior='rc' in rec
        if prior:assert rec['rc']==0
        settings=w/ed/'experiment_settings.ini';cfg=configparser.ConfigParser();assert cfg.read(settings)
        ds=cfg['General']['data_type']; section=cfg[ds+'_Data']; nval=section.getint('val_sample_size')
        inp=st['inputs']; assert sha(settings)==inp.get('settings',inp.get(str(settings)))
        arrpath=w/ds/'data_to_use.npy'; var=float(np.var(np.load(arrpath,mmap_mode='r')[:,:,0])) if e<28 else None
        if var is not None:assert var>0 and sha(arrpath)==inp.get('data',inp.get(str(arrpath)))
        eps=tuple(float(10**float(x.split('**')[1].strip(' ()'))) for x in cfg['General']['epsilon_list'].split(','))
        assert len(eps)==5 and eps[2]==1 and eps[4]==10
        budget=cfg['Budget'].getfloat('budget_for_parameter_selection'+('_nystrom' if f=='Nystrom' else ''))
        assert budget==(.2 if f=='Nystrom' else .3)
        bound=(section.getfloat('y_upper_bound')-section.getfloat('y_lower_bound'))**2 if e<28 else 1.
        grid=w/ed/'parameter_generation/parameters.npz'
        gh=sha(grid);assert gh==st['completed']['parameters']['files'][str(grid.relative_to(w))]
        prefix={'Noisy_SGD':['epoch','batch_size','stepsize','gradient_clip'],'Baseline':['epoch','stepsize']}.get(a,['ridge_lambda'])
        with np.load(grid) as g:
            shape=(10,*(g[k].size for k in prefix),(g['k_mean_threshold'].size if f=='Nystrom' else 1),g['kernel_bandwidth'].size,g['projection_dimension'].size,len(eps))
        sv=[];paths=[];hashes=[]
        for s in ('val','test'):
            p=ed/'Results'/f'{a}_{s}_ERROR_{l}_with_{f}_under_cuda_0.npy'
            h=sha(cwd/p)
            if prior:assert rec['files'][str(p)]==h
            z=np.load(cwd/p,mmap_mode='r'); assert z.shape==shape and np.isfinite(z).all() and z.min()>=0
            if e>=28:assert z.max()<=1
            sv.append(z.mean(axis=0).reshape(-1,len(eps)))
            paths.append(str(cwd/p));hashes.append(h)
        for ep in (1,10):
            k=f'{e}-{a}-{f}-{l}-{ep}';p=D/(k+'.npz')
            np.savez(p,val=np.ascontiguousarray(sv[0][:,eps.index(ep)],dtype='float64'),test=np.ascontiguousarray(sv[1][:,eps.index(ep)],dtype='float64'))
            result[k]=dict(exp=e,method=[a,f,l],eps=ep,scale=2*bound/(nval*ep*budget),nval=nval,budget=budget,variance=var,shape=shape,candidates=len(sv[0]),paths=paths,hashes=hashes,grid=str(grid),grid_hash=gh,settings_hash=sha(settings),evidence=str(evidence),pair_status=('command_rc0' if prior else 'complete_map_before_later_map_OOM'),surface_hash=sha(p))
    assert len(result)==(4 if group=='ny' else 164)
    put(D/f'manifest-{group}.json',result)
    print('prepared',group,len(result),flush=True)
cache={}
def draws(task):
    key,chunk,scale,h=task;p=D/'draws'/f'{key}.{chunk}.npy'
    if p.exists():return
    if key not in cache:
        z=D/(key+'.npz');assert sha(z)==h
        with np.load(z) as dat:scores=dat['val']
        mech=dp.m.make_noisy_max(dp.vector_domain(dp.atom_domain(T=float,nan=False)),dp.linf_distance(T=float),dp.max_divergence(),scale=scale,negate=True)
        # Same OpenDP measurement invocation; convert unchanging scores to its
        # native carrier once, not once per draw. No replacement noise sampler.
        native=py_to_c(scores,AnyObjectPtr,core.measurement_input_carrier_type(mech))
        cache[key]=(mech,native,len(scores))
    mech,native,n=cache[key]
    idx=np.fromiter((mech(native) for _ in range(250)),np.int32,count=250)
    assert (idx>=0).all() and (idx<n).all()
    tmp=p.with_suffix(f'.{os.getpid()}.tmp.npy');np.save(tmp,idx);os.replace(tmp,p)
def run(group,rank,size,ncpu):
    m=get(D/f'manifest-{group}.json')
    tasks=[(k,c,r['scale'],r['surface_hash']) for k,r in sorted(m.items(),key=lambda kv:-kv[1]['candidates']) for c in range(40)]
    tasks=[t for i,t in enumerate(tasks) if i%size==rank and not (D/'draws'/f'{t[0]}.{t[1]}.npy').exists()]
    with get_context('fork').Pool(ncpu) as pool:
        for i,_ in enumerate(pool.imap_unordered(draws,tasks,chunksize=1),1):
            if i%100==0:print('chunks',rank,i,'of',len(tasks),flush=True)
def summarize():
    rows=[]
    for group in ('base','ny'):
      f=D/f'manifest-{group}.json'
      if not f.exists():continue
      for k,r in get(f).items():
        chunks=[D/'draws'/f'{k}.{c}.npy' for c in range(40)]
        if not all(p.exists() for p in chunks):continue
        ids=np.concatenate([np.load(p) for p in chunks]); assert len(ids)==10000
        surface=D/(k+'.npz');assert sha(surface)==r['surface_hash']
        with np.load(surface) as z: x=z['test'][ids]
        raw=float(x.mean()); hw=float(1.96*x.std(ddof=1)/100)
        factor=1/r['variance'] if r['variance'] is not None else 100
        rows.append(dict(**r,raw_mean=raw,raw_hw=hw,display_mean=raw*factor,display_hw=hw*factor,draws=10000,winners_hash=hashlib.sha256(ids.tobytes()).hexdigest()))
    assert len({(r['exp'],tuple(r['method']),r['eps']) for r in rows})==len(rows)
    put(D/f'results-{len(rows)}.json',dict(opendp=version('opendp'),runner_sha=sha(Path(__file__)),rows=rows))
    print('summarized',len(rows),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='draws':run(sys.argv[2],*map(int,sys.argv[3:]))
    elif sys.argv[1]=='summarize':summarize()
