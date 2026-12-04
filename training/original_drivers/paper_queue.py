"""Phase 1: frozen real-data protocol. Run in a new batch root on the cluster.

Only non-Nystrom Pumadyn jobs are accepted; do not extend from observed results.
Usage: CUDA_VISIBLE_DEVICES=<physical index> python paper_queue.py 24 [27]
The cluster project is ../ and frozen code is ./source/. No shared input is written.
"""
import ast, configparser, datetime, fcntl, hashlib, json, os, shutil, socket, subprocess, sys
from pathlib import Path
import numpy as np

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parent
SPECS = {24:('pumadyn-32fh',[4,6,8]),25:('pumadyn-32fm',[4,6,8]),27:('pumadyn-32nm',[3,4,5])}
M=[5,10,25,50,75,100,500,1000,1500,2000]
E=[.1,.3,1,3,10,20]; ETA=[.0003,.001,.003,.01,.03]; G=[.01,.02,.05]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()
def write(path,value):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2));t.replace(path)
def run(exp):
    dataset,bw=SPECS[exp]; name=f'Experiment_{exp}';src=ROOT/name
    w=BATCH/f'exp{exp}'; w.mkdir(exist_ok=True)
    with (w/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ed=w/name;fm=ed/'feature_maps';fm.mkdir(parents=True,exist_ok=True)
        ini=src/'experiment_settings.ini';cfg=configparser.ConfigParser();cfg.read(ini)
        assert cfg['General']['data_type']==dataset and ast.literal_eval(cfg['General']['kernel_bandwidth_list'])==bw
        assert cfg['General'].getfloat('delta')==.001
        assert cfg['Budget'].getfloat('budget_for_learning')==.7 and cfg['Budget'].getfloat('budget_for_parameter_selection')==.3
        assert all(cfg[dataset+'_Data'].getint(s+'_sample_size')==2000 for s in ['train','val','test'])
        eps=[float(eval(x,{'__builtins__':{}},{})) for x in cfg['General']['epsilon_list'].split(',')]
        np.testing.assert_allclose(eps,10.**np.arange(-1,1.1,.5))
        dest=ed/ini.name
        if not dest.exists():shutil.copyfile(ini,dest)
        assert digest(dest)==digest(ini)
        ds=w/dataset
        if not ds.exists():ds.symlink_to(ROOT/dataset)
        assert ds.resolve()==(ROOT/dataset).resolve()
        assert np.load(ds/'data_to_use.npy',mmap_mode='r').shape[:2]==(1,6000)
        meta={}
        for f in ['hyperparam_nystrom_kmeanthresholds.npy']+[m+ext for m in ['RFF','RP','Nystrom'] for ext in ['.zarr','_meta.npy']]:
            original=src/'feature_maps'/f;assert original.exists()
            link=fm/f
            if not link.exists():link.symlink_to(original)
            assert link.resolve()==original.resolve()
            if f.endswith('.npy'):meta[f]=digest(link)
        for m in ['RFF','RP']:
            info=np.load(fm/(m+'_meta.npy'),allow_pickle=True).item()
            np.testing.assert_array_equal(info['offsets'],np.cumsum([0]+M))
            assert info['n_total']==6000
        template=BATCH/'source'/'DP_kernel_learning_pytorch.py'
        code=template.read_text()
        replacements={'FEATURE_MAP: Final = FEATURE_MAP':"FEATURE_MAP: Final = [f for f in FEATURE_MAP if f in ('RFF','RP')]",
          '    return val_error, test_error':'    # Equal holdouts, file row order train/validation/test.\n    assert TEST_SIZE == n_test // 2 and n_test == 2 * TEST_SIZE\n    return test_error, val_error'}
        for a,b in replacements.items():
            assert code.count(a)==1;code=code.replace(a,b)
        trainer=w/template.name
        if not trainer.exists():trainer.write_text(code)
        assert trainer.read_text()==code
        py=[sys.executable,'-u']; state=w/'state.json'
        record=json.loads(state.read_text()) if state.exists() else {'completed':{},'exp':exp}
        attrs=dict(settings=digest(dest),data=digest(ds/'data_to_use.npy'),feature_metadata=meta,
                   frozen={p.name:digest(p) for p in (BATCH/'source').glob('*.py')},trainer=digest(trainer),queue=digest(Path(__file__)))
        if 'inputs' in record:assert attrs==record['inputs']
        record.update(inputs=attrs,node=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid())
        params=ed/'parameter_generation'
        jobs=[('parameters',py+[str(BATCH/'source'/'parameter_generation.py'),'--exp',str(exp),'--Wang_accountant','1','--batch_size_list','1','--epoch_list',','.join(map(str,E)),'--stepsize_list',','.join(map(str,ETA)),'--gradient_clip_list',','.join(map(str,G)),'--ridge_lambda_start','0.01','--ridge_lambda_end','10','--ridge_lambda_length','65'])]
        for alg,loss in [('Closed_Form','MSE'),('Noisy_SGD','MSE'),('Noisy_SGD','Huber'),('Noisy_SGD','LogCosh'),('Baseline','MSE'),('ObjPert','Huber'),('ObjPert','LogCosh')]:
            jobs.append((alg+'-'+loss,py+[str(trainer),'--exp',str(exp),'--algo_type',alg,'--loss_type',loss,'--learning_random_seed','42','--gpu_device','0','--gpu_usage','1']))
        for job,cmd in jobs:
            if job in record['completed']:
                assert all(digest(w/path)==h for path,h in record['completed'][job]['files'].items());continue
            record.update(current=job,status='running',argv=cmd);write(state,record)
            log=w/(job+'-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'.log')
            try:
                with log.open('x') as stream:
                    subprocess.run(cmd,cwd=w,stdout=stream,stderr=subprocess.STDOUT,check=True)
                if job=='parameters':
                    with np.load(params/'parameters.npz') as d:
                        for key,v in {'ridge_lambda':np.logspace(-2,1,65),'projection_dimension':M,'epoch':E,'stepsize':ETA,'gradient_clip':G,'batch_size':[1],'kernel_bandwidth':bw,'k_mean_threshold':[.01,.05,.1,.5]}.items():
                            np.testing.assert_allclose(d[key].ravel(),v,rtol=1.e-12,atol=0)
                    files=list(params.glob('*.npz'))
                else:
                    a,l=job.split('-');files=[]
                    for m in (['RFF','RP'] if a in ('Closed_Form','ObjPert') else ['RFF']):
                        pair=[ed/'Results'/f'{a}_{s}_ERROR_{l}_with_{m}_under_cuda_0.npy' for s in ['val','test']]
                        arrays=[np.load(p,mmap_mode='r') for p in pair]
                        assert arrays[0].shape==arrays[1].shape and arrays[0].shape[0]==10 and arrays[0].shape[-1]==5
                        assert all(np.isfinite(v).all() for v in arrays);files+=pair
                record['completed'][job]=dict(argv=cmd,log=log.name,rc=0,files={str(f.relative_to(w)):digest(f) for f in files})
                write(state,record)
            except BaseException as err:
                record.update(status='failed',error=repr(err),log=log.name);write(state,record);raise
        record.update(status='phase1-complete',current=None);write(state,record)
if __name__=='__main__':
    assert socket.gethostname().split('.')[0] in ('anode21','anode22','node21','node22')
    for arg in sys.argv[1:]:run(int(arg))
