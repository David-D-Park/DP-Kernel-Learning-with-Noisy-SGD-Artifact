"""Distribute not-yet-started commands of the frozen 20261120 queue.

supervise WORK runs on the original host; worker runs on one idle physical GPU.
No trainer is signalled. The original child retains its real kernel exit code.
All results are isolated until validated. Logs, times and hashes are retained.
"""
import configparser
import ctypes
import fcntl
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

import numpy as np
from paper_queue import BATCH, digest


WORKS = ('classification_exp30', 'exp27', 'classification_exp28',
         'nystrom_exp25', 'nystrom_exp27')
HOSTS = {'anode12', 'anode13', 'anode17', 'anode21', 'anode22'}
HOST = socket.gethostname().split('.')[0]
TRAINER = 'DP_kernel_learning_pytorch.py'


def put(path, value):
    tmp = path.with_name('.' + path.name + '.' + str(os.getpid()))
    tmp.write_text(value if isinstance(value, str) else json.dumps(value, indent=2))
    os.replace(tmp, path)


def get(path):
    return json.loads(path.read_text())


def lock(path):
    f = path.open('a')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        f.close()
        raise
    return f


def stat(pid):
    p = Path('/proc') / str(pid)
    assert p.stat().st_uid == os.getuid()
    v = (p/'stat').read_text().rsplit(') ', 1)[1].split()
    return dict(pid=pid, state=v[0], parent=int(v[1]), start=int(v[19]), wait=int(v[49]))


def args(pid):
    return Path(f'/proc/{pid}/cmdline').read_bytes().decode().rstrip('\0').split('\0')


def check_instance(info):
    now = stat(info['pid'])
    assert now['start'] == info['start'] and now['parent'] == info['parent']
    return now


def signalsafe(info, sig):
    # Use the kernel's instance-bound handle, not a possibly recycled PID.
    # The cluster conda Python was compiled against headers missing pidfd.
    assert os.uname().machine=='x86_64'
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.syscall(434,info['pid'],0)  # x86_64 __NR_pidfd_open
    if fd<0: raise OSError(ctypes.get_errno(),'pidfd_open')
    try:
        check_instance(info)
        if libc.syscall(424,fd,int(sig),None,0)<0:  # __NR_pidfd_send_signal
            raise OSError(ctypes.get_errno(),'pidfd_send_signal')
    finally:
        os.close(fd)


def layout(w):
    exp = int(w.name.split('exp')[-1])
    cls = w.name.startswith('classification')
    ny = w.name.startswith('nystrom')
    other = 'Smoothed_Hinge' if cls else 'LogCosh'
    jobs = ['Closed_Form-MSE', 'Baseline-MSE', 'ObjPert-Huber', 'ObjPert-' + other]
    if not ny:
        jobs += ['Noisy_SGD-' + l for l in ('MSE','Huber',other)]
    return exp, cls, ny, jobs


def verify_files(w, cwd, job):
    e, cls, ny, jobs = layout(w)
    assert job in jobs
    a,l = job.split('-')
    methods = (['Nystrom'] if ny else
               (['RFF'] if a=='Noisy_SGD' else
                (['RFF','Nystrom'] if cls else ['RFF']) if a=='Baseline' else
                (['RFF','RP','Nystrom'] if cls else ['RFF','RP'])))
    out = {}
    for m in methods:
        dims = []
        for s in ('val_ERROR','test_ERROR','time_tracking'):
            p = Path(f'Experiment_{e}/Results/{a}_{s}_{l}_with_{m}_under_cuda_0.npy')
            arr = np.load(cwd/p, mmap_mode='r', allow_pickle=False)
            assert np.isfinite(arr).all(), p
            if s != 'time_tracking':
                dims.append(arr.shape)
                assert arr.shape[0]==10 and arr.shape[-4:]==((4 if m=='Nystrom' else 1),3,10,5), p
                assert not cls or (arr.min()>=0 and arr.max()<=1), p
            else:
                assert arr.shape==(3,) and arr.min()>=0, p
            out[str(p)] = digest(cwd/p)
        assert dims[0]==dims[1]
    return out


def check_inputs(w, plan):
    e = layout(w)[0]
    state = get(w/'state.json')
    inp = state['inputs']
    assert digest(w/TRAINER)==inp.get('trainer',inp.get(str(w/TRAINER)))==plan['trainer_hash']
    for p,h in state['completed']['parameters']['files'].items():
        assert digest(w/p)==h
    ini = w/f'Experiment_{e}'/'experiment_settings.ini'
    assert digest(ini)==inp.get('settings',inp.get(str(ini)))


def handover(w, d):
    state = get(w/'state.json')
    e,cls,ny,jobs = layout(w)
    if state['status'] in ('complete','phase1-complete'):
        return None
    active = state['current']
    assert state['status']=='running' and state['node'].split('.')[0]==HOST
    assert active in jobs and active not in state['completed'] and 'parameters' in state['completed']
    pending = [j for j in jobs if j!=active and j not in state['completed']]
    if not pending:
        return None
    parent = stat(state['pid'])
    signature = args(parent['pid'])
    driver = 'paper_followup.py' if cls or ny else 'paper_queue.py'
    idx = next(i for i,x in enumerate(signature) if Path(x).name==driver)
    suffix = signature[signature.index(str(e), idx+1)+1:]
    assert not suffix or (w.name=='nystrom_exp25' and suffix==['27'] and
                          'parameters' in get(BATCH/'nystrom_exp27/state.json')['completed'])
    # Both transition checks run BEFORE any new worker can see a published plan.
    child_ids = Path(f"/proc/{parent['pid']}/task/{parent['pid']}/children").read_text().split()
    assert len(child_ids)==1
    child = stat(int(child_ids[0]))
    assert child['parent']==parent['pid'] and args(child['pid'])==state['argv']
    assert Path(state['argv'][2])==w/TRAINER
    assert Path(f"/proc/{child['pid']}/cwd").resolve()==w
    log = Path(f"/proc/{child['pid']}/fd/1").resolve().relative_to(w)
    assert log.name.startswith(active+'-') and log.suffix=='.log'
    plan = dict(host=HOST, gpu=state['gpu'], parent=parent, child=child, active=active,
                pending=pending, log=str(log), argv=state['argv'], trainer_hash=digest(w/TRAINER))
    check_inputs(w,plan)
    assert parent['state'] not in ('T','t','Z')
    signalsafe(parent,signal.SIGSTOP)
    try:
        for _ in range(100):
            if check_instance(parent)['state']=='T':
                break
            time.sleep(.02)
        assert check_instance(parent)['state']=='T'
        assert get(w/'state.json')==state and check_instance(child)['parent']==parent['pid']
        put(d/'plan.json',plan)
    except BaseException:
        signalsafe(parent,signal.SIGCONT)
        raise
    return plan


def merge(w,d,plan,records):
    state=get(w/'state.json')
    e,cls,ny,jobs=layout(w)
    ini=w/f'Experiment_{e}/Results/result.ini'
    cfg=configparser.ConfigParser()
    assert cfg.read(ini)
    for j in plan['pending']:
        rec=records[j]
        assert rec['rc']==0 and rec['trainer_hash']==plan['trainer_hash']
        cwd=d/j
        assert verify_files(w,cwd,j)==rec['files']
        for p,h in rec['files'].items():
            try:
                os.link(cwd/p,w/p)
            except FileExistsError:
                assert digest(w/p)==h
        sub=configparser.ConfigParser()
        assert sub.read(cwd/ini.relative_to(w))
        for section in sub.sections():
            if section in cfg:
                assert dict(cfg[section])==dict(sub[section])
            else:
                cfg[section]=dict(sub[section])
    out=io.StringIO(); cfg.write(out); put(ini,out.getvalue())
    state['completed'].update(records)
    assert set(state['completed'])==set(jobs+['parameters'])
    for rec in state['completed'].values():
        assert rec['rc']==0 and all(digest(w/p)==h for p,h in rec['files'].items())
    state.update(status='complete' if cls or ny else 'phase1-complete',current=None,
                 parallel_plan='parallel/plan.json',parallel_verified=True)
    put(w/'state.json',state)


def supervise(w):
    d=w/'parallel'; d.mkdir(exist_ok=True)
    with lock(d/'supervisor.lock'):
        if (d/'retired.json').exists():
            return
        plan=get(d/'plan.json') if (d/'plan.json').exists() else handover(w,d)
        if not plan:
            return
        assert plan['host']==HOST
        child,parent=plan['child'],plan['parent']
        while True:
            assert check_instance(parent)['state']=='T'
            rec=check_instance(child)
            if rec['state']=='Z':
                assert rec['wait']==0, rec
                break
            time.sleep(12)
        active=plan['active']
        record=dict(rc=0,argv=plan['argv'],log=plan['log'],node=HOST,gpu=plan['gpu'],
                    trainer_hash=plan['trainer_hash'],files=verify_files(w,w,active),
                    kernel_wait=rec['wait'])
        put(d/'incumbent.json',record)
        # This GPU can help drain other unclaimed tasks after its child exits.
        with (d/'released-slot.log').open('a') as log:
            subprocess.Popen([sys.executable,'-u',__file__,'worker'],
                             env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(plan['gpu'])),
                             stdout=log,stderr=log,start_new_session=True)
        while not all((d/j/'complete.json').exists() for j in plan['pending']):
            if any((d/j/'failed.json').exists() for j in plan['pending']):
                raise RuntimeError('Shard failed; inspect before explicit recovery')
            time.sleep(12)
        records={j:get(d/j/'complete.json') for j in plan['pending']}
        records[active]=record
        merge(w,d,plan,records)
        assert get(w/'state.json')['parallel_verified'] and check_instance(child)['state']=='Z'
        assert check_instance(parent)['state']=='T'
        signalsafe(parent,signal.SIGKILL)  # only the verified, stopped, superseded dispatcher
        put(d/'retired.json',dict(parent=parent,child=child,at=time.time()))


def execute(w,j,plan):
    e=layout(w)[0]; folder=f'Experiment_{e}'; d=w/'parallel'/j
    check_inputs(w,plan)
    ed=d/folder; ed.mkdir(exist_ok=True)
    for dest,src in [(ed/k,w/folder/k) for k in ('feature_maps','parameter_generation','experiment_settings.ini')]+[
            (d/p.name,p) for p in w.iterdir() if p.is_symlink() and p.is_dir()]:
        if not dest.exists(): dest.symlink_to(src.resolve())
        assert dest.resolve()==src.resolve()
    cmd=plan['argv'].copy(); a,l=j.split('-')
    cmd[cmd.index('--algo_type')+1]=a;cmd[cmd.index('--loss_type')+1]=l
    assert cmd[0]==sys.executable and cmd[2]==str(w/TRAINER)
    info=dict(argv=cmd,node=HOST,gpu=os.environ['CUDA_VISIBLE_DEVICES'],cwd=str(d),
              trainer_hash=plan['trainer_hash'],started=time.time(),
              log=str((d/'training.log').relative_to(w)))
    with (d/'training.log').open('x') as log:
        p=subprocess.Popen(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT)
        put(d/'started.json',dict(info,pid=p.pid))
        rc=p.wait()
    assert rc==0, f'{j} rc={rc}'
    put(d/'complete.json',dict(info,rc=rc,finished=time.time(),files=verify_files(w,d,j)))


def idle():
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu.isdigit() or (gpu.startswith('GPU-') and len(gpu)==40)
    def query(field):
        return subprocess.check_output(['nvidia-smi','-i',gpu,field,'--format=csv,noheader,nounits'],text=True).strip()
    names=query('--query-compute-apps=process_name').splitlines()
    mem,util=map(int,query('--query-gpu=memory.used,utilization.gpu').split(','))
    return all(Path(x).name=='nvidia-cuda-mps-server' for x in names) and mem<128 and util==0


def worker():
    # Two polls protect against stale measurements. Never wait for another user's GPU.
    if not idle(): return
    time.sleep(1)
    if not idle(): return
    while True:
        tasks=[]
        for name in WORKS:
            w=BATCH/name; d=w/'parallel'; pp=d/'plan.json'
            if not pp.exists(): continue
            plan=get(pp)
            for j in plan['pending']:
                unit=d/j;unit.mkdir(exist_ok=True)
                if not ready(unit):
                    continue
                priority=0 if j.startswith('Noisy_SGD') else (1 if j.startswith('ObjPert') else 2)
                tasks.append((priority,name,j,plan))
        claimed=False
        for _,name,j,plan in sorted(tasks,key=lambda t:t[:3]):
            w=BATCH/name; unit=w/'parallel'/j
            try: handle=lock(unit/'worker.lock')
            except BlockingIOError: continue
            with handle:
                if not ready(unit):
                    continue
                if not idle(): return
                # NFS flock can be local-only on this cluster. mkdir is a
                # server-side atomic claim; no automatic abandoned-claim steal.
                try: (unit/'claim-v2').mkdir()
                except FileExistsError: continue
                try: execute(w,j,plan)
                except BaseException:
                    put(unit/'failed.json',dict(node=HOST,error=traceback.format_exc()));raise
                claimed=True
            break
        if not claimed: return
        time.sleep(2)


def ready(unit):
    marker=unit/'started.json'
    return (marker.exists() and not (unit/'claim-v2').exists()
            and not (unit/'complete.json').exists() and not (unit/'failed.json').exists()
            and get(marker).get('status')=='queued-v2')


def reserve():
    for w in map(lambda n:BATCH/n,WORKS):
        d=w/'parallel'
        for j in get(d/'plan.json')['pending']:
            unit=d/j; unit.mkdir(exist_ok=True)
            marker=unit/'started.json'
            if marker.exists():continue
            assert not (unit/'training.log').exists()
            tmp=unit/f'.registration-{os.getpid()}'
            put(tmp,dict(status='queued-v2',job=j,at=time.time()))
            try: os.link(tmp,marker)
            except FileExistsError:pass
            tmp.unlink()

if __name__=='__main__':
    assert HOST in HOSTS and sys.flags.optimize==0
    if sys.argv[1:]==['worker']:
        with lock(BATCH/('parallel-slot-'+HOST+'-'+os.environ['CUDA_VISIBLE_DEVICES']+'.lock')):
            worker()
    elif sys.argv[1:]==['reserve']:
        reserve()
    else:
        assert len(sys.argv)==3 and sys.argv[1]=='supervise' and sys.argv[2] in WORKS
        supervise(BATCH/sys.argv[2])
