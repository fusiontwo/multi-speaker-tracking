"""Frozen official network features, training-only fitting set and paired test interventions."""
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import HERE, ORIGINAL, R, RECORD, CHECKPOINT, gate, digest
sys.path.insert(0,str(HERE.parent))
from continuous_axes import renderer, SourceDraws


def main():
    started=time.monotonic()
    assert all(d.platform=='cpu' for d in jax.devices())
    model,hp,state_digest=R.load_trained_model(CHECKPOINT)
    assert state_digest==RECORD['params_digest'] and R.MIC_LAYOUT=='repeat'
    utils=R.import_official()[-1]
    render=renderer()
    @jax.jit
    def forward(w,m):
        return R.forward_logits(model,utils.get_mag_phase_features(w,hparams=hp),m)
    def wave(dry,dist):
        return np.concatenate([np.asarray(render(dry[k:k+8],dist[k:k+8])) for k in range(0,len(dry),8)])
    def extract(w,m):
        parts=[tuple(np.asarray(v) for v in forward(w[k:k+8],m[k:k+8])) for k in range(0,len(w),8)]
        return {key:np.concatenate(v) for key,v in zip(('az','dist','el','h'),zip(*parts))}
    pool=R.load_pool(R.train_pool_files(9,900),threads=1)
    assert len(pool)==900
    rng,grng=np.random.default_rng(1000),np.random.default_rng(571)
    grids=R.grids()
    train=[]
    for _ in range(32):
        m=gate._gate3d_microphones(None,128,4,geometry_rng=grng,continuous=True)
        dry,d,mpe,labels,az=gate._gate3d_source_scene(rng,m,pool[:600],grids)
        train.append(dict(extract(wave(dry,d),mpe),labels=labels,truth=az))
    data={'train__'+k:np.concatenate([batch[k] for batch in train]) for k in train[0]}
    old=np.load(ORIGINAL/'predictions.npz')
    rng=np.random.default_rng(999)
    arb=gate._gate3d_microphones(rng,512,4)
    tr=SourceDraws(rng)
    dry,d,arb_mpe,labels,az=gate._gate3d_source_scene(tr,arb,pool[600:],grids)
    eq=json.loads((ORIGINAL/'cpu-equivalence.json').read_text())
    assert [digest(v) for v in (dry,d,arb_mpe,labels,az)]==eq['original_random_arrays']
    circ=gate._gate3d_microphones(None,512,4,geometry_rng=np.random.default_rng(17),continuous=True)
    assert np.array_equal(arb,old['arbitrary_mics']) and np.array_equal(circ,old['circle_mics'])
    src=np.stack((np.cos(np.deg2rad(az)),np.sin(np.deg2rad(az)),np.zeros(512)),axis=1)*tr.ranges[:,None]
    data.update(test_labels=labels,test_truth=az,test_utterance=np.array(tr.utterance))
    archive_matches={}
    for cohort,mics in [('circle',circ),('arbitrary',arb)]:
        coords=R.mpe_batch(mics).astype('f4')
        w=wave(dry,np.linalg.norm(src[:,None]-mics,axis=2).astype('f4'))
        order=old['coordinate_order']
        moved=coords[np.arange(512)[:,None],order]
        relabeled=np.take_along_axis(w,order[:,None,:],axis=2)
        for cond,audio,geometry in [
            ('correct',w,coords),
            ('coords_exchange',w,np.roll(coords,1,axis=0)),
            ('audio_exchange',np.roll(w,1,axis=0),coords),
            ('both_exchange',np.roll(w,1,axis=0),np.roll(coords,1,axis=0)),
            ('joint_permute',relabeled,moved),
            ('mono_repeated',np.repeat(w.mean(2,keepdims=True),4,axis=2),coords),
            ('deranged',w,moved)]:
            rep=extract(audio,geometry)
            for key,v in rep.items():
                data[f'{cohort}__{cond}__{key}']=v
            if cond in ('correct','deranged'):
                pred=np.column_stack((rep['az'][:,:37].argmax(1),rep['az'].argmax(1)))
                archive_matches[cohort+'_'+cond]=int(np.all(pred==old[cohort+'_'+cond],axis=1).sum())
            if cond=='both_exchange':
                for key,v in rep.items():
                    np.testing.assert_allclose(v,np.roll(data[f'{cohort}__correct__{key}'],1,axis=0),atol=2e-5,rtol=1e-5)
        print('extracted',cohort,flush=True)
    assert set(archive_matches.values())=={512}
    assert all(np.isfinite(v).all() for v in data.values())
    dest=HERE/'features.npz'
    with R.atomic_output(dest,'wb') as f:
        np.savez_compressed(f,**data)
    R.write_json(HERE/'features.json',dict(file_sha256=R.tb.sha256(dest),checkpoint_sha256=RECORD['checkpoint_sha256'],
                  params_digest=state_digest,matched_archived_full_and_forced=archive_matches,backend=jax.default_backend(),
                  train_examples=len(data['train__h']),heldout_examples=len(az),heldout_utterances=len(set(tr.utterance)),
                  seconds=time.monotonic()-started))


if __name__=='__main__':
    main()
