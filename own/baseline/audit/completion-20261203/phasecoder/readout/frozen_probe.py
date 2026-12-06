"""Evaluate a speaker-disjoint linear readout of already recorded 48k representations."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT/'recipes'))
import phasecoder_1p5m_retrain_20261202 as R
import phasecoder_1p5m_gates_20261202 as gate


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ridge(x, y, train):
    mean = x[train].mean(0)
    sd = x[train].std(0)
    x = (x-mean)/np.where(sd > 1e-12, sd, 1.0)
    target = np.stack((np.cos(np.deg2rad(y)), np.sin(np.deg2rad(y))), axis=1)
    center = target[train].mean(0)
    a = x[train]
    coef = np.linalg.solve(a.T @ a + len(a)*0.01*np.eye(a.shape[1]), a.T @ (target[train]-center))
    pred = x @ coef + center
    return np.rad2deg(np.arctan2(pred[:,1], pred[:,0]))


def metrics(pred, y, mask):
    err = np.abs((pred[mask] - y[mask] + 180) % 360 - 180)
    return dict(n=len(err), mae=float(err.mean()), hits10=int((err<=10).sum()), acc10=float(100*(err<=10).mean()),
                predicted_bins=len(np.unique(np.round(pred[mask]/10).astype(int)%36)))


def main():
    native = ROOT/'audit/phasecoder-continuous-rotation'
    features = HERE/'cohorts.npz'
    archived = native/'predictions.npz'
    bound = json.loads((HERE/'cohorts-result.json').read_bytes())
    assert digest(features) == bound['tensors_sha256']
    assert digest(archived) == bound['archived_indices']
    assert digest(native/'final-params.npz') == bound['checkpoint_sha256']
    paths = R.train_pool_files(9,900)[600:]
    files = [(p,sf.info(p).frames) for p in paths]
    assert min(n for _,n in files) >= R.FRAME
    rng = np.random.default_rng(999)
    mics = gate._gate3d_microphones(rng,512,4)
    truth = rng.uniform(-180,180,512)
    rng.uniform(1,3,512)
    speakers = []
    utterances = []
    for _ in truth:
        path, length = files[int(rng.integers(len(files)))]
        rng.integers(0,length-R.FRAME+1)
        speakers.append(path.stem.split('-')[0])
        utterances.append(path.stem)
    with np.load(archived) as old:
        np.testing.assert_array_equal(truth,old['truth_az'])
        np.testing.assert_array_equal(mics,old['arbitrary_mics'])
        assert (old['circle_correct']==23).all() and (old['arbitrary_correct']==23).all()
    fit = np.array([int(hashlib.sha256(s.encode()).hexdigest(),16)%5!=0 for s in speakers])
    y = np.tile(truth,2)
    mask = np.tile(fit,2)
    perm = np.random.default_rng(20261204).permutation(truth[fit])
    shuffled = truth.copy()
    shuffled[fit] = perm
    results = {}
    with np.load(features) as feats:
        for key in ('norm2','representation','audio_direction_control'):
            if key == 'audio_direction_control':
                x = np.stack((np.cos(np.deg2rad(y)),np.sin(np.deg2rad(y))),axis=1)
            else:
                x = np.concatenate([feats[name+'_'+key] for name in ('circle','arbitrary')]).astype('f8')
            pred = ridge(x,y,mask)
            null = ridge(x,np.tile(shuffled,2),mask)
            results[key] = {}
            for j, family in enumerate(('circle','arbitrary')):
                test = (~mask) & (np.arange(len(y))//512 == j)
                results[key][family] = dict(fitted=metrics(pred,y,test), shuffled=metrics(null,y,test),
                                          constant=metrics(np.full_like(y,50.),y,test))
    assert all(v['fitted']['acc10']==100 for v in results['audio_direction_control'].values())
    report = dict(checkpoint=bound['checkpoint_sha256'], features=digest(features), registered=digest(HERE/'frozen-probe-registration.md'),
                  native_recipe=digest(Path(R.__file__)), replayed_indices=digest(archived),
                  speaker_ids={str(v):sorted(set(np.array(speakers)[fit==v])) for v in (True,False)},
                  rows_per_family=dict(train=int(fit.sum()),test=int((~fit).sum())), unique_utterances=len(set(utterances)),results=results)
    dest = HERE/'frozen-probe.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(report,indent=1)+'\n')
    tmp.replace(dest)
    for key,v in results.items():
        print(key,[(k,round(row['fitted']['mae'],2),round(row['fitted']['acc10'],2),round(row['shuffled']['mae'],2)) for k,row in v.items()])

if __name__ == '__main__':
    main()
