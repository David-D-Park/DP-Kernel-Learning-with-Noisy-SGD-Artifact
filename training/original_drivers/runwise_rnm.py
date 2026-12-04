"""No averaging before selection. Match the run, hyperparameter, and epsilon on test."""
import hashlib,json,os,sys
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import opendp.prelude as dp
from opendp import core
from opendp._convert import py_to_c
dp.enable_features('contrib')
R=Path(__file__).resolve().parent
BASE=R/'tables_20261121'
D=R/'runwise_tables_20261121'
N=10
BLOCK=100
def get(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):
    t=p.with_suffix(f'.{os.getpid()}.tmp');t.write_text(json.dumps(x,allow_nan=False));t.replace(p)
def prepare(group):
    D.mkdir(exist_ok=True);(D/'draws').mkdir(exist_ok=True)
    src=BASE/f'manifest-{group}.json';m=get(src)
    for k,r in m.items():
        ep=r['eps']; idx={1:2,10:4}[ep]
        A=[]
        for name,h in zip(r['paths'],r['hashes']):
            p=Path(name);assert sha(p)==h
            raw=np.load(p,mmap_mode='r');assert tuple(r['shape'])==raw.shape
            a=np.ascontiguousarray(raw[...,idx].reshape(N,-1),dtype=np.float64)
            assert a.shape==(N,r['candidates']) and np.isfinite(a).all()
            A.append(a)
        z=D/(k+'.npz');np.savez(z,val=A[0],test=A[1])
        r['runwise_surface_hash']=sha(z)
        # A different validation argmin is allowed in each saved run. For ties
        # this is numpy's first C-order index; test values never break ties.
        ids=A[0].argmin(axis=1)
        r['nonprivate_indices']=ids.tolist()
        r['nonprivate_test_by_run']=A[1][np.arange(N),ids].tolist()
        r['nonprivate_ties_by_run']=(A[0]==A[0].min(axis=1,keepdims=True)).sum(axis=1).tolist()
    put(D/f'manifest-{group}.json',m)
    print('verified raw runwise arrays:',len(m),flush=True)
cache={}
def sample(task):
    k,c,sc,h=task;dst=D/'draws'/f'{k}.{c}.npy'
    if dst.exists():return
    if k not in cache:
        p=D/(k+'.npz'); assert sha(p)==h
        with np.load(p) as z:scores=z['val']
        mech=dp.m.make_noisy_max(dp.vector_domain(dp.atom_domain(T=float,nan=False)),dp.linf_distance(T=float),dp.max_divergence(),scale=sc,negate=True)
        carrier=core.measurement_input_carrier_type(mech)
        native=[py_to_c(s,core.AnyObjectPtr,carrier) for s in scores]
        cache[k]=mech,native,scores.shape[1]
    mech,native,count=cache[k]
    ids=np.stack([np.fromiter((mech(q) for _ in range(BLOCK)),np.int32,count=BLOCK) for q in native])
    assert ids.shape==(N,BLOCK) and ids.min()>=0 and ids.max()<count
    t=dst.with_suffix(f'.{os.getpid()}.tmp.npy');np.save(t,ids);os.replace(t,dst)
def draw(group,rank,size,cpu,per):
    m=get(D/f'manifest-{group}.json');assert per in (1000,10000)
    tasks=[(k,c,r['scale'],r['runwise_surface_hash']) for k,r in sorted(m.items(),key=lambda kv:-kv[1]['candidates']) for c in range(per//BLOCK)]
    tasks=[t for i,t in enumerate(tasks) if i%size==rank and not (D/'draws'/f'{t[0]}.{t[1]}.npy').exists()]
    with get_context('fork').Pool(cpu) as pool:
        for i,_ in enumerate(pool.imap_unordered(sample,tasks,chunksize=1),1):
            if i%100==0:print('completed',i,'/',len(tasks),'rank',rank,flush=True)
def summary(per,groups):
    rows=[]; winners={}
    for group in groups:
      m=get(D/f'manifest-{group}.json')
      for k,r in m.items():
        paths=[D/'draws'/f'{k}.{i}.npy' for i in range(per//BLOCK)]
        ids=np.concatenate([np.load(p) for p in paths],axis=1); assert ids.shape==(N,per)
        p=D/(k+'.npz');assert sha(p)==r['runwise_surface_hash']
        with np.load(p) as z: v,t=z['val'],z['test']
        fixed=np.asarray(r['nonprivate_indices']); assert (v.argmin(axis=1)==fixed).all()
        oracle=t[np.arange(N),fixed];np.testing.assert_array_equal(oracle,r['nonprivate_test_by_run'])
        assert ids.max()<t.shape[1] and ids.min()>=0
        x=t[np.arange(N)[:,None],ids];means=x.mean(axis=1)
        # Equal-weight fixed strata (ten fitted runs), MC uncertainty only.
        se=np.sqrt((x.var(axis=1,ddof=1)/per).sum())/N
        raw=float(means.mean());np.testing.assert_allclose(raw,x.mean())
        hw=float(1.96*se);pooled=float(1.96*x.std(ddof=1)/np.sqrt(x.size))
        factor=1/r['variance'] if r['variance'] is not None else 100
        rows.append(dict(**r,raw_mean=raw,raw_hw=hw,display_mean=raw*factor,display_hw=hw*factor,pooled_hw=pooled*factor,
                         nonprivate_mean=oracle.mean()*factor,nonprivate_raw_mean=oracle.mean(),
                         private_by_run=(means*factor).tolist(),draws=x.size,draws_per_run=per,
                         winners_hash=hashlib.sha256(ids.tobytes()).hexdigest(),
                         best_candidate_test_floor=float(t.min(axis=1).mean()*factor),
                         worst_candidate_test_ceiling=float(t.max(axis=1).mean()*factor)))
        winners[k]=ids
    name=f'{len(rows)}-{N*per}';np.savez_compressed(D/f'winners-{name}.npz',**winners)
    put(D/f'results-{name}.json',dict(opendp=version('opendp'),runner_sha=sha(Path(__file__)),rows=rows))
    print('summarized',len(rows),per,'draws per saved run',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='draw':draw(sys.argv[2],*map(int,sys.argv[3:]))
    elif sys.argv[1]=='summary':summary(int(sys.argv[2]),sys.argv[3:])
