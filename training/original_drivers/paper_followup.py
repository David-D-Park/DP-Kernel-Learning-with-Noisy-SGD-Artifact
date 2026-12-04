"""Run the four outstanding Nyström cells per Pumadyn or all 14 classification cells.

Place beside the unchanged phase-1 paper_queue.py, then run with the same
test environment, an idle CUDA_VISIBLE_DEVICES and e.g. arguments 24 25 27.
No files belonging to phase 1 or the original experiments are modified.
"""
import ast, configparser, datetime, fcntl, json, os, shutil, socket, subprocess, sys
from pathlib import Path
import numpy as np
from paper_queue import BATCH, ROOT, SPECS, M, E, ETA, G, digest, write

def run(e):
    cls=e in (28,30,34)
    ds,bw=({28:('GasSensorArrayDrift',[8,10,12]),30:('SUSY',[3,4,5]),34:('Bank',[.5,.6,.7])} if cls else SPECS)[e]
    dims=[5,10,25,50,75,100,250,500,750,960] if e==34 else M
    clip={28:[.05,.15,.5],30:[.15,.5,1.5],34:[.02,.05,.5]}.get(e,G)
    sizes=[960,206,206] if e==34 else [2000]*3
    folder=f'Experiment_{e}'; scope='classification' if cls else 'nystrom'
    w=BATCH/f'{scope}_exp{e}'; w.mkdir(exist_ok=True)
    lock=(w/'worker.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ed=w/folder;fm=ed/'feature_maps';fm.mkdir(parents=True,exist_ok=True)
    src=ROOT/folder; cfg=configparser.ConfigParser(); cfg.read(src/'experiment_settings.ini')
    assert cfg['General']['data_type']==ds and cfg['General'].getfloat('delta')==.001
    assert ast.literal_eval(cfg['General']['kernel_bandwidth_list'])==bw
    assert [cfg['Budget'].getfloat(k) for k in ['budget_for_learning_nystrom','budget_for_parameter_selection_nystrom','budget_for_parameter_selection_featuremap']]==[.7,.2,.1]
    assert [cfg[ds+'_Data'].getint(k+'_sample_size') for k in ('train','val','test')]==sizes
    assert [cfg['Budget'].getfloat(k) for k in ('budget_for_learning','budget_for_parameter_selection')]==[.7,.3]
    np.testing.assert_allclose([float(eval(x,{'__builtins__':{}},{})) for x in cfg['General']['epsilon_list'].split(',')],10.**np.arange(-1,1.1,.5))
    ini=ed/'experiment_settings.ini'
    if not ini.exists():shutil.copyfile(src/ini.name,ini)
    assert digest(ini)==digest(src/ini.name)
    def link(p,target):
        assert target.exists()
        if not p.exists():p.symlink_to(target)
        assert p.resolve()==target.resolve()
    link(w/ds,ROOT/ds)
    for f in ['hyperparam_nystrom_kmeanthresholds.npy']+[m+ext for m in ('RFF','RP','Nystrom') for ext in ('.zarr','_meta.npy')]:
        link(fm/f,src/'feature_maps'/f)
    assert np.load(w/ds/'data_to_use.npy',mmap_mode='r').shape[1]>=sum(sizes)
    for m in (('RFF','RP','Nystrom') if cls else ('Nystrom',)):
        md=np.load(fm/(m+'_meta.npy'),allow_pickle=True).item()
        assert md['n_total']>=sum(sizes) and tuple(md['H_flat_dims'])==((4,5,3,1) if m=='Nystrom' else (1,1,3,1))
        np.testing.assert_array_equal(md['offsets'],np.cumsum([0]+dims))
    np.testing.assert_allclose(np.load(fm/'hyperparam_nystrom_kmeanthresholds.npy').ravel(),[.01,.05,.1,.5])
    trainer=w/'DP_kernel_learning_pytorch.py'; code=(BATCH/'source'/trainer.name).read_text()
    assert 'if not IS_CLASSIFICATION:\n                    pred = torch.clamp(pred, Y_LOWER_BOUND, Y_UPPER_BOUND)' in code
    assert 'torch.argmax(pred, dim=-1) != torch.argmax(yi, dim=-1)' in code
    for a,b in [('FEATURE_MAP: Final = FEATURE_MAP',"FEATURE_MAP: Final = FEATURE_MAP" if cls else "FEATURE_MAP: Final = [f for f in FEATURE_MAP if f == 'Nystrom']"),
                ('    return val_error, test_error','    assert TEST_SIZE == n_test // 2 and n_test == 2 * TEST_SIZE\n    return test_error, val_error')]:
        assert code.count(a)==1;code=code.replace(a,b)
    if not trainer.exists():trainer.write_text(code)
    assert trainer.read_text()==code
    st=w/'state.json'; state=json.loads(st.read_text()) if st.exists() else {'completed':{}}
    inputs={str(p):digest(p) for p in [ini,w/ds/'data_to_use.npy',trainer,Path(__file__),BATCH/'paper_queue.py',*sorted((BATCH/'source').glob('*.py')),*sorted(fm.glob('*.npy'))]}
    if 'inputs' in state:assert inputs==state['inputs']
    state.update(inputs=inputs,node=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid())
    base=[sys.executable,'-u']; pp=ed/'parameter_generation'
    jobs=[('parameters',base+[str(BATCH/'source'/'parameter_generation.py'),'--exp',str(e),'--Wang_accountant','1','--batch_size_list','1','--epoch_list',','.join(map(str,E)),'--stepsize_list',','.join(map(str,ETA)),'--gradient_clip_list',','.join(map(str,clip)),'--ridge_lambda_start','.01','--ridge_lambda_end','10','--ridge_lambda_length','65'])]
    other='Smoothed_Hinge' if cls else 'LogCosh'
    tasks=[('Noisy_SGD',l) for l in ('MSE','Huber',other)] if cls else []
    for a,l in tasks+[('Closed_Form','MSE'),('Baseline','MSE'),('ObjPert','Huber'),('ObjPert',other)]:
        jobs.append((a+'-'+l,base+[str(trainer),'--exp',str(e),'--algo_type',a,'--loss_type',l,'--learning_random_seed','42','--gpu_usage','1','--gpu_device','0']))
    for job,cmd in jobs:
        if job in state['completed']:
            assert all(digest(w/p)==h for p,h in state['completed'][job]['files'].items());continue
        log=w/(job+'-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'.log')
        state.update(status='running',current=job,argv=cmd,log=log.name);write(st,state)
        try:
            with log.open('x') as f:subprocess.run(cmd,cwd=w,stdout=f,stderr=subprocess.STDOUT,check=True)
            if job=='parameters':
                with np.load(pp/'parameters.npz') as d:
                    for k,v in {'ridge_lambda':np.logspace(-2,1,65),'projection_dimension':dims,'epoch':E,'stepsize':ETA,'gradient_clip':clip,'batch_size':[1],'kernel_bandwidth':bw,'k_mean_threshold':[.01,.05,.1,.5]}.items():
                        np.testing.assert_allclose(d[k].ravel(),v,rtol=1e-12,atol=0)
                files=list(pp.glob('*.npz'))
            else:
                a,l=job.split('-'); files=[]
                methods=({'Baseline':['RFF','Nystrom'],'Noisy_SGD':['RFF']}.get(a,['RFF','RP','Nystrom']) if cls else ['Nystrom'])
                for m in methods:
                    pair=[ed/'Results'/f'{a}_{s}_ERROR_{l}_with_{m}_under_cuda_0.npy' for s in ['val','test']]
                    v,t=[np.load(p,mmap_mode='r') for p in pair]
                    assert v.shape==t.shape and v.shape[0]==10 and tuple(v.shape[-4:])==((4 if m=='Nystrom' else 1),3,10,5)
                    assert np.isfinite(v).all() and np.isfinite(t).all()
                    if cls:assert all(x.min()>=0 and x.max()<=1 for x in (v,t))
                    files+=pair
            state['completed'][job]=dict(rc=0,argv=cmd,log=log.name,files={str(p.relative_to(w)):digest(p) for p in files});write(st,state)
        except BaseException as ex:
            state.update(status='failed',error=repr(ex));write(st,state);raise
    state.update(status='complete',current=None);write(st,state)
    lock.close()

if __name__=='__main__':
    assert socket.gethostname().split('.')[0] in {prefix+str(n) for prefix in ('node','anode') for n in (1,2,12,15,16,17,19,20,21,22,26)}
    for e in sys.argv[1:]:run(int(e))
