"""Prepare one recorded training invocation in a NEW scratch dir; never edit the artifact."""
import argparse,configparser,hashlib,json,shlex,shutil,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while chunk:=f.read(2**20):h.update(chunk)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',help='e.g. exp27, nystrom_exp27, classification_exp28, synthetic_exp20')
    p.add_argument('job',help='parameters, Noisy_SGD-MSE, Closed_Form-MSE, etc.')
    p.add_argument('--recovery',action='store_true',help='Nyström-only recovery of Gas or SUSY ridge')
    p.add_argument('--store',type=Path,help='read-only root containing Experiment_N/feature_maps and real data directories')
    p.add_argument('--dest',type=Path,help='new scratch directory; omit to just print the command')
    a=p.parse_args(); syn=a.work.startswith('synthetic_')
    valid={f'synthetic_exp{i}' for i in (20,40,41)} if syn else {d.name for d in (ROOT/'real/inputs').iterdir() if d.is_dir()}
    if a.work not in valid:p.error('unknown work directory')
    n=int(a.work.split('exp')[-1]); e=f'Experiment_{n}'; home=ROOT/('synthetic/exp'+str(n) if syn else 'real/inputs/'+a.work)
    if syn:
        if a.recovery:p.error('not a synthetic job')
        m=read(home/'manifest.json'); cmd=m['commands'][0] if a.job=='parameters' else next((c for c in m['commands'][1:] if c[c.index('--algo_type')+1]+'-'+c[c.index('--loss_type')+1]==a.job),None)
        src=home/'source';trainer=src/'DP_kernel_learning_pytorch.py'
    else:
        rec=read(ROOT/'real/evidence'/a.work/'state.json')
        entry=rec['completed'].get(a.job,{})
        if a.recovery:
            if n not in (28,30) or a.job!='Closed_Form-MSE':p.error('invalid recovery selection')
            entry=read(ROOT/'real/evidence'/a.work/'ridge_nystrom_recovery_20261121/complete.json')
        cmd=entry.get('argv');src=ROOT/'training/frozen';trainer=home/('ridge_nystrom_recovery_20261121' if a.recovery else '')/'DP_kernel_learning_pytorch.py'
        if entry.get('trainer_hash') and digest(trainer)!=entry['trainer_hash']:p.error('trainer hash does not match job evidence')
    if not cmd:p.error('no completed command for this job; see the evidence directory for partial-map runs')
    argv=[sys.executable,'-u',Path(cmd[2]).name,*cmd[3:]]; print(shlex.join(argv))
    if not a.dest:return
    if not a.store:p.error('--store required when staging')
    dest=a.dest.resolve()
    if dest==ROOT or ROOT in dest.parents or dest.exists():p.error('destination must be new and outside the artifact')
    store=a.store.resolve();fm=store/e/'feature_maps'
    for meta in (home/e/'feature_maps').glob('*.npy'):
        if digest(fm/meta.name)!=digest(meta):p.error('source feature metadata mismatch: '+meta.name)
    for name in ('RFF','RP','Nystrom'):
        if not (fm/(name+'.zarr')).is_dir():p.error('missing complete '+name+' Zarr directory')
    cfg=configparser.ConfigParser();cfg.read(home/e/'experiment_settings.ini');dataset=cfg['General']['data_type']
    if not syn:
        hashes=rec['inputs'];expected=hashes.get('data') or next(v for k,v in hashes.items() if k.endswith('/data_to_use.npy'))
        if digest(store/dataset/'data_to_use.npy')!=expected:p.error('prepared real dataset hash mismatch')
    dest.mkdir(parents=True);work=dest/e;work.mkdir()
    for f in src.glob('*.py'):shutil.copy2(f,dest/f.name)
    shutil.copy2(trainer,dest/trainer.name)
    for n in ('experiment_settings.ini','experiment_setting.npz'):
        if (home/e/n).is_file():shutil.copy2(home/e/n,work/n)
    shutil.copytree(home/e/'parameter_generation',work/'parameter_generation')
    # The archived code opens complete stores for read; copy, rather than expose
    # the original stores to conversion or accidental modification on a rerun.
    shutil.copytree(fm,work/'feature_maps')
    if syn:shutil.copytree(home/e/'generated_data',work/'generated_data')
    else:
        target=dest/dataset;target.mkdir()
        for f in (store/dataset).glob('*.np*'):
            if f.is_file():shutil.copy2(f,target/f.name)
    (work/'Results').mkdir()
    print('Prepared (NOT launched). Run the command above from',dest)
if __name__=='__main__':main()
