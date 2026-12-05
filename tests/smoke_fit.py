"""Exercise the actual frozen evaluator, minibatch sampler and both scaling trainers on CPU."""
import ast
from pathlib import Path
import subprocess
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'real/inputs/classification_exp28/DP_kernel_learning_pytorch.py'
subprocess.run([sys.executable,str(ROOT/'training/original_drivers/check_holdout_scoring.py'),str(src)],check=True)
sample=next(n for n in ast.parse(src.read_bytes()).body if getattr(n,'name',None)=='sample_sgd_minibatches')
env={'torch':torch}
exec(compile(ast.Module(body=[sample],type_ignores=[]),str(src),'exec'),env)
torch.manual_seed(42)
for b in (1,4,16):
    ids=env['sample_sgd_minibatches'](16,b,64,torch.device('cpu'))
    assert tuple(ids.shape)==(64,b) and int(ids.min())>=0 and int(ids.max())<16
    assert all(len(row.unique())==b for row in ids)
sys.path.insert(0,str(ROOT/'scaling/source'))
from figure10_grid_study import fit
z=torch.randn(32,4,dtype=torch.float64); y=z[:,0].clamp(-1,1)
cfg=dict(cb=.25,cT=1.,eta=.03,G=.5,sampling='without_replacement')
for method in ('Alg1','Alg2'):
    w,score,detail=fit(method,cfg,z[:24],y[:24],z[24:],y[24:],73)
    assert w.isfinite().all() and torch.count_nonzero(w)>0 and score>=0 and detail['T']>1 and detail['b']>1
print('PASS: fixed-size sampler b=1,4,16 and tiny CPU fits of both scaling algorithms.')
