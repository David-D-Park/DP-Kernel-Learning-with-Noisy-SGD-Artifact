"""Recover the two missing classification ridge feature-map blocks, never overwrite other results."""
import configparser, hashlib, json, os, socket, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
e=int(sys.argv[1]); assert e in (28,30)
w=ROOT/f'classification_exp{e}'; ed=f'Experiment_{e}'; src=w/'DP_kernel_learning_pytorch.py'
old=json.loads((w/'parallel/Closed_Form-MSE/started.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src)==old['trainer_hash'] and (w/'parallel/Closed_Form-MSE/failed.json').is_file()
assert 'torch.OutOfMemoryError:' in (w/'parallel/Closed_Form-MSE/training.log').read_text()
d=w/'ridge_nystrom_recovery_20261121';d.mkdir(exist_ok=False); (d/ed).mkdir()
for n in ('experiment_settings.ini','feature_maps','parameter_generation'):
    (d/ed/n).symlink_to((w/ed/n).resolve())
cfg=configparser.ConfigParser();cfg.read(w/ed/'experiment_settings.ini')
ds=cfg['General']['data_type']; (d/ds).symlink_to((w/ds).resolve())
st=json.loads((w/'state.json').read_text())
for p,h in st['completed']['parameters']['files'].items():assert sha(w/p)==h
source=src.read_text(); token='FEATURE_MAP: Final = FEATURE_MAP'
assert source.count(token)==1
source=source.replace(token,token+"\nFEATURE_MAP = [f for f in FEATURE_MAP if f == 'Nystrom']")
start=source.index('            # Construct final regularized system arrays')
end=source.index('            # --- FIXED STRUCTURAL ASSIGNMENT ---',start)
assert 'torch.linalg.solve(A_final_expanded' in source[start:end]
block="""            # Each class shares the same matrix. Solve four lambdas per batch,
            # with all class vectors as separate RHS columns (same linear systems).
            w_batch = torch.empty((num_classes,LAM,current_BH,M),device=DEVICE,dtype=torch.float64)
            for ls in range(0,LAM,4):
                stop=min(ls+4,LAM)
                mat=A_noisy.unsqueeze(0)+lambdas[ls:stop].view(-1,1,1,1)*I.view(1,1,M,M)
                rhs=u_noisy.unsqueeze(0).expand(stop-ls,current_BH,M,num_classes)
                sol=torch.linalg.solve(mat,rhs)
                w_batch[:,ls:stop]=sol.permute(3,0,1,2)
                del sol,mat,rhs
"""
fixed=d/src.name; fixed.write_text(source[:start]+block+source[end:])
# Check the replacement against the original independent-class solve, on this GPU.
assert torch.cuda.device_count()==1
M=12; LAM=9; current_BH=2; num_classes=6; DEVICE='cuda'
torch.manual_seed(17)
I=torch.eye(M,device=DEVICE,dtype=torch.float64)
x=torch.randn(current_BH,M,M,device=DEVICE,dtype=torch.float64)
A_noisy=x@x.transpose(-1,-2)+I
u_noisy=torch.randn(current_BH,M,num_classes,device=DEVICE,dtype=torch.float64)
lambdas=torch.logspace(-2,1,LAM,device=DEVICE,dtype=torch.float64)
import textwrap
exec(textwrap.dedent(block))
mat=A_noisy.unsqueeze(0)+lambdas.view(-1,1,1,1)*I
rhs=u_noisy.unsqueeze(0).expand(LAM,current_BH,M,num_classes)
ref=torch.linalg.solve(mat.unsqueeze(0).expand(num_classes,-1,-1,-1,-1),rhs.permute(3,0,1,2).unsqueeze(-1)).squeeze(-1)
torch.testing.assert_close(w_batch,ref,atol=1e-12,rtol=1e-12)
cmd=old['argv'].copy();cmd[2]=str(fixed)
rec=dict(original_hash=sha(src),trainer_hash=sha(fixed),argv=cmd,host=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],started=time.time(),equivalence_max_abs=float((w_batch-ref).abs().max()))
(d/'started.json').write_text(json.dumps(rec,indent=2))
with (d/'training.log').open('x') as f:
    rc=subprocess.run(cmd,cwd=d,stdout=f,stderr=subprocess.STDOUT).returncode
rec.update(rc=rc,finished=time.time())
if rc:
    (d/'failed.json').write_text(json.dumps(rec,indent=2));sys.exit(rc)
files={}
for split in ('val','test'):
    p=Path(ed)/'Results'/f'Closed_Form_{split}_ERROR_MSE_with_Nystrom_under_cuda_0.npy'
    a=np.load(d/p,mmap_mode='r');assert a.shape==(10,65,4,3,10,5) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
    files[str(p)]=sha(d/p)
rec['files']=files
t=d/'complete.tmp';t.write_text(json.dumps(rec,indent=2));t.replace(d/'complete.json')
