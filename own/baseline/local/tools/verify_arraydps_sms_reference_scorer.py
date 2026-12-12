"""Check per-speaker mixture SDR against the independent published SMS-WSJ listening-test page."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_score import compare, digest

root=(base/'.artifacts').resolve()
inputs=base/'evidence/inputs'


def check(full):
    asset=inputs/'arraydps-sms-unssor-reference.json'
    source=json.loads(asset.read_bytes())
    folder=root/'data/sms-wsj-unssor-demos'
    pilot_id='0_442c040o_443c040g'
    report={}
    for uid,item in source['examples'].items():
        if not full and uid!=pilot_id:
            continue
        if full and uid==pilot_id:
            prior=json.loads((inputs/'arraydps-sms-unssor-score-pilot.json').read_bytes())
            assert prior['assets_sha256']==digest(asset) and prior['scorer_sha256']==digest(base/'recipes/arraydps_spatial_score.py')
            report[uid]=prior['examples'][uid]
            continue
        files=[item['mixture'],*item['images']]
        wave=[]
        for name in files:
            assert digest(folder/name)==source['inputs'][name]['file_sha256']
            x,sr=sf.read(folder/name,dtype='float64')
            assert sr==8000 and x.shape==(item['frames'],)
            wave.append(x)
        ref=np.stack(wave[1:])
        scores=compare(ref,np.stack([wave[0],wave[0]]))
        by_speaker=scores['per_source']['SDR_dB']
        reference_scores=item['published_mixture_sdr_db']
        diag=dict(frames=len(wave[0]),published_sdr_db=reference_scores,scored=scores,
                  unrounded_minus_published_db=(np.array(by_speaker)-reference_scores).tolist())
        if 'arraydps_comparison' in item:
            proof=inputs/('arraydps-sms-author-render-'+uid.split('_')[0]+'.json')
            render=json.loads(proof.read_bytes())
            path=root/'outputs/arraydps-sms-demo-renders'/uid/'signals.npz'
            assert digest(path)==render['six_channel_outputs_sha256']
            with np.load(path,allow_pickle=False) as f:
                mixture=f['observation'][0].astype('float64')
                ref=(f['speech_reverberation_early'][:,0].astype('float64')+f['speech_reverberation_tail'][:,0].astype('float64'))
            regenerated=compare(ref,np.stack([mixture,mixture]))
            diag.update(render_receipt_sha256=digest(proof),reconstructed=regenerated,
                        reconstructed_minus_published_db=(np.array(regenerated['per_source']['SDR_dB'])-reference_scores).tolist())
        report[uid]=diag
    assert len(report)==(10 if full else 1)
    differences=[v for r in report.values() for v in r['unrounded_minus_published_db']]
    replay=[v for r in report.values() for v in r.get('reconstructed_minus_published_db',[])]
    result=dict(assets_sha256=digest(asset),scorer_sha256=digest(base/'recipes/arraydps_spatial_score.py'),
                python=sys.executable,mir_eval=version('mir_eval'),examples=report,scored_sources=len(differences),
                within_one_decimal_rounding=sum(abs(v)<=.05 for v in differences),maximum_absolute_db=max(map(abs,differences)),
                regenerated_sources=len(replay),regenerated_within_rounding=sum(abs(v)<=.05 for v in replay),
                regenerated_maximum_absolute_db=max(map(abs,replay)),
                scope='Mixture control with clean speech images. These per-speaker published scores are BSS Eval SDR from the UNSSOR demo. '
                      'No diffusion separation is inferred by this check.')
    name='arraydps-sms-unssor-score-'+('ten' if full else 'pilot')+'.json'
    (inputs/name).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['scored_sources'],result['within_one_decimal_rounding'],result['maximum_absolute_db'],
          result['regenerated_sources'],result['regenerated_within_rounding'],result['regenerated_maximum_absolute_db'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    check(p.parse_args().full)
