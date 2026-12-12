"""Bound the native automatic-count branch using each recording's measured input size."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import pickletools
import subprocess
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=(ROOT/'.artifacts').resolve()
def read(path):
    return json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(512*1024),b''):
            h.update(b)
        return h.hexdigest()

def source(tree,p):
    assert (tree/p).read_bytes()==subprocess.check_output(['git','-C',str(tree),'show','HEAD:'+str(p)])
    return (tree/p).read_text()

def main():
    coverage=read(HERE/'crops/coverage.json')
    rows=read(HERE/'crops/result.json')
    assert sha(HERE/'crops/result.json')==coverage['native_comparison_sha256']
    previous=read(HERE/'branch-scope.json')
    checkpoint=ART/'models/community/segmentation/pytorch_model.bin'
    assert sha(checkpoint)==coverage['checkpoint_sha256']
    with zipfile.ZipFile(checkpoint) as z:
        entry,=[p for p in z.namelist() if p.endswith('/data.pkl')]
        ops=list(pickletools.genops(z.read(entry)))
    start,=[i for i,(_,v,_) in enumerate(ops) if v=='classes']
    end=next(i for i in range(start,len(ops)) if ops[i][0].name=='APPENDS')
    slots=[v for _,v,_ in ops[start+1:end] if type(v)==str]
    assert slots==['speaker#1','speaker#2','speaker#3']
    bounds={}
    total=0
    for uid,digest in rows['records'].items():
        file=HERE/'crops/meetings'/(uid+'.json')
        assert sha(file)==digest
        item=read(file)
        assert item['uri']==uid and all(item['whole_matches'].values()) and not item['divergent_windows']
        n=item['windows']
        bounds[uid]=n*len(slots)
        total+=n
    assert total==coverage['windows']==31313 and len(bounds)==coverage['meetings']==490
    assert set(bounds)==set(previous['panel'])
    source_hashes={}
    controls={}
    for version in ('community','community-benchmark-20250814'):
        tree=ART/'src'/version
        p=Path('src/pyannote/audio/pipelines/clustering.py')
        code=source(tree,p)
        assert 'np.where(active * valid)' in code and 'embeddings[chunk_idx, speaker_idx]' in code
        assert 'np.unique(ahc_clusters, return_inverse=True)' in code
        assert 'q[:, sp > 1e-7]' in code and 'train_embeddings.shape[0] < 2' in code
        vb=Path('src/pyannote/audio/utils/vbx.py')
        code=source(tree,vb)
        for line in ('ahc_init.max() + 1','pi=qinit.shape[1]','pi = pi / pi.sum()','return gamma, pi'):
            assert line in code
        spec=importlib.util.spec_from_file_location('vbx_fixture',tree/vb)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        target=np.arange(48,dtype='float64').reshape(12,4)/40
        labels=np.arange(12)%3
        q,sp=module.cluster_vbx(labels,target,np.asarray([.1,.2,.3,.4]),.07,.8)
        assert q.shape==(12,3) and sp.shape==(3,) and np.isfinite(sp).all() and sp.min()>=0
        assert abs(sp.sum()-1)<1e-12 and sp.max()>=1/3-1e-12 and np.any(sp>1e-7)
        controls[version]=dict(mass=float(sp.sum()),weights=sp.tolist())
        source_hashes[version]=dict(cluster=sha(tree/p),vbx=sha(tree/vb))
    K=max(bounds.values())
    remaining=previous['not_decidable_from_labels']
    assert len(remaining)==194
    small_K=max(bounds[k] for k in remaining)
    assert K*1e-7<.01 and small_K*1e-7<.01
    assert all(np.count_nonzero(row>1e-7)==n for row,n in [
        (np.ones(K)/K,K),(np.array([1.,0.]),1),(np.array([np.nan,np.nan]),0)])
    result=dict(registration=sha(HERE/'vbx-normalization-registration.md'),code=sha(Path(__file__)),
        pinned_source=source_hashes,coverage=sha(HERE/'crops/coverage.json'),checkpoint=sha(checkpoint),
        previous=sha(HERE/'branch-scope.json'),slots=slots,fixtures=controls,cutoff=1e-7,
        actual_native_mixing_vectors_observed_by_this_check=0,
        finite_normalization_bound=dict(total=len(bounds),max_k=K,min_max_coefficient=1/K,
          remaining_from_single_label=len(remaining),remaining_max_k=small_K,remaining_min_max_coefficient=1/small_K,
          remaining_cutoff_multiple=(1/small_K)/1e-7),
        maximum_slots_by_recording=bounds,
        interpretation='For normalized weights on these rosters a centroid must survive. The fallback would require an invalid or unnormalized VBx result. Historic individual weights were not captured.')
    dest=HERE/'vbx-normalization.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    tmp.replace(dest)
    print(result['finite_normalization_bound'])
if __name__=='__main__':
    main()
