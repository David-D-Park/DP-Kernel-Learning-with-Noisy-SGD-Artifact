"""Launch workers only on CUDA devices actually granted to this Slurm job."""
import os
import ctypes
import uuid
from pathlib import Path
import subprocess
import sys

assert os.environ.get('SLURM_JOB_ID')
# The frozen torch build has no Python .uuid attribute. CUDA ordinals here
# already respect Slurm's CUDA_VISIBLE_DEVICES; preserve that exact grant.
cuda=ctypes.CDLL('libcuda.so.1')
assert cuda.cuInit(0)==0
count=ctypes.c_int()
assert cuda.cuDeviceGetCount(ctypes.byref(count))==0
assert count.value==int(os.environ.get('PAPER_GPU_COUNT','3'))
gpus=[]
for i in range(count.value):
    dev=ctypes.c_int(); raw=(ctypes.c_ubyte*16)()
    assert cuda.cuDeviceGet(ctypes.byref(dev),i)==0
    assert cuda.cuDeviceGetUuid(ctypes.byref(raw),dev)==0
    gpus.append('GPU-'+str(uuid.UUID(bytes=bytes(raw))))
assert len(set(gpus))==count.value
root=Path(__file__).resolve().parent
children=[]
for g in gpus:
    with (root/f"parallel-worker-{os.environ['SLURM_JOB_ID']}-{g}.log").open('a') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(root/'parallel_tail.py'),'worker'],
                              env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),
                              stdout=log,stderr=subprocess.STDOUT,cwd=root)
        children.append(proc)
        print(os.environ['SLURM_JOB_ID'],g,proc.pid,flush=True)
codes=[p.wait() for p in children]
sys.exit(0 if all(rc==0 for rc in codes) else 1)
