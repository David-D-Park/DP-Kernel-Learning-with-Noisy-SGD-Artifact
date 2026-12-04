"""Recompute runwise estimates from original NPY files and saved OpenDP winners."""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def replay(d,n):
    name=f'{n}-100000'
    src=d/f'results-{name}.json'; archive=d/f'winners-{name}.npz'
    result=json.loads(src.read_text()); checked=0; hashes={}
    def check_file(path,h):
        p=Path(path)
        if p not in hashes: hashes[p]=sha(p)
        assert hashes[p]==h, str(p)
    with np.load(archive,allow_pickle=False) as z:
        assert len(z.files)==len(result['rows'])==n
        seen=set()
        for r in result['rows']:
            exp,ep=r['exp'],r['eps']
            key='-'.join(map(str,[exp,*r['method'],ep]))
            assert key not in seen; seen.add(key)
            ids=z[key]
            assert r['draws_per_run']==10000 and r['draws']==100000
            assert ids.shape==(10,10000) and hashlib.sha256(ids.tobytes()).hexdigest()==r['winners_hash']
            check_file(r['grid'],r['grid_hash'])
            validation,test=r['paths']; check_file(validation,r['hashes'][0]);check_file(test,r['hashes'][1])
            v=np.load(validation,mmap_mode='r'); t=np.load(test,mmap_mode='r')
            assert v.shape==t.shape==tuple(r['shape'])
            eidx={1:2,10:4}[ep]
            means=[]; variances=[]; baseline=[]
            for i in range(10):
                vi=v[i,...,eidx].ravel(); ti=t[i,...,eidx].ravel()
                count=np.bincount(ids[i],minlength=ti.size)
                assert count.size==ti.size and count.sum()==10000
                mu=np.dot(ti,count)/10000
                means.append(mu); variances.append(np.dot((ti-mu)**2,count)/9999)
                best=int(np.argmin(vi)); assert best==r['nonprivate_indices'][i]
                baseline.append(ti[best])
            factor=100 if r['variance'] is None else 1/r['variance']
            expected=[np.mean(means),1.96*np.sqrt(sum(variances)/10000)/10,np.mean(baseline)*factor]
            np.testing.assert_allclose(expected,[r['raw_mean'],r['raw_hw'],r['nonprivate_mean']],rtol=1e-10,atol=1e-13)
            np.testing.assert_allclose(np.array(means)*factor,r['private_by_run'])
            checked+=ids.size
    target=d/f'replay-{name}.json'; tmp=target.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(dict(summary_sha256=sha(src),winners_sha256=sha(archive),
        cells=n,draws_replayed=checked,source_files_hashed=len(hashes),status='pass'),indent=2));tmp.replace(target)
    print(target.read_text(),flush=True)

if __name__=='__main__': replay(Path(sys.argv[1]),int(sys.argv[2]))
