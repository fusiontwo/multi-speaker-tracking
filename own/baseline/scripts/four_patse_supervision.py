"""Check the held-out roster, native source-image alignment and achieved SNR for all rendered inputs."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from evaluation.io import digest,read_jsonl
from scripts.serial_experiments import save

ROOT=Path('results/metrics/four_model_validation/patse')
OLD=Path('results/metrics/patse_full_dialogue_recovery')
def main():
    plan=json.loads((ROOT/'plan.json').read_text());scene={s['session']:s for s in read_jsonl('data_external/patse_simulation/scenes.jsonl')}
    prior=json.loads((OLD/'room_history.json').read_text())
    roster={k:set(v) for k,v in plan['rooms'].items()}
    roster['train'].update(r['session'] for r in prior if r['split']=='train')
    roster['dev'].add('dev_0000')
    def tags(ids):
        rooms=[scene[i] for i in ids]
        return dict(speakers={p['speaker'] for r in rooms for p in r['speakers']},
            source_audio={e['sha256'] for r in rooms for p in r['speakers'] for e in p['events']},
            noise={r['noise']['git_blob'] for r in rooms})
    sets={k:tags(ids) for k,ids in roster.items()}
    intersections={}
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        intersections[a+'_'+b]={k:len(v & sets[b][k]) for k,v in sets[a].items()}
        if any(intersections[a+'_'+b].values()):raise ValueError('Reused physical source asset across roles')
    receipts=[]
    for f in sorted(Path('/dev/shm/four_model_patse').glob('*.npz')):
        sid=f.stem.removesuffix('_single');r=scene[sid]
        with np.load(f) as z:
            assert str(z['plan'])==digest(ROOT/'plan.json')
            x,y,mask=z['x'],z['y'],z['m']
            assert x.shape==(4,960000) and y.shape==mask.shape and y.shape[1]==len(x[0]) and mask.dtype==bool
            mixture=x[0].astype('float64');speech=y.astype('float64').sum(0);noise=mixture-speech
            snr=float(10*np.log10(speech@speech/(noise@noise)))
            peak=float(np.max(np.abs(y[mask]),initial=0));assert peak<=2e-5
            assert abs(snr-r['noise']['snr_db'])<.001
            receipts.append(dict(id=f.stem,snr_db=snr,configured_snr_db=r['noise']['snr_db'],max_silent_target=peak,
                mixture_sha256=sha256(x.tobytes()).hexdigest(),target_sha256=sha256(y.tobytes()).hexdigest(),
                mask_sha256=sha256(mask.tobytes()).hexdigest()))
    assert len(receipts)==42
    save(ROOT/'supervision.json',dict(rooms={k:len(ids) for k,ids in roster.items()},unique={role:{k:len(v) for k,v in tags.items()} for role,tags in sets.items()},
        intersections=intersections,mixture_and_reference_audit=receipts,prior=digest(OLD/'room_history.json'),plan=digest(ROOT/'plan.json'),
        caveat='Counts include historical room training and the pilot dev room. External TIGER pretraining source identities are not certified disjoint. For the single-source controls the additive DNS gain is recomputed at the original target SNR.'))
if __name__=='__main__':main()
