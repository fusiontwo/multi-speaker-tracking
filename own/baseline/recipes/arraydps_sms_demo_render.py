"""Render the public anechoic playback tracks through the corresponding FGNT room and compare mic 1."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
source=root/'src/sms-wsj'
sys.path.insert(0,str(source))
from sms_wsj.database.create_intermediate_json import get_randomized_example
from sms_wsj.database.utils import scenario_map_fn


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def compare(pred,reference):
    assert pred.shape==reference.shape and pred.ndim==1 and np.isfinite(pred).all()
    gain=np.dot(pred,reference)/np.dot(pred,pred)
    residual=reference-gain*pred
    return dict(samples=len(pred),unity_gain_max_abs=float(np.max(np.abs(pred-reference))),
                least_squares_gain=float(gain),correlation=float(np.corrcoef(pred,reference)[0,1]),
                playback_adjusted_max_abs=float(np.max(np.abs(residual))),
                playback_adjusted_snr_db=float(10*np.log10(np.sum(reference**2)/np.sum(residual**2))),
                equal_pcm16_with_unity_gain=int(np.count_nonzero(np.rint(pred*32768)==np.rint(reference*32768))))


def render(uid,directory):
    proofs=base/'evidence/inputs'
    preset=read(proofs/'arraydps-sms-author-ground-truth.json')
    room_receipt=read(proofs/'arraydps-sms-room-test.json')
    assert uid in preset['examples']
    number,first,second=uid.split('_')
    assert subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()==room_receipt['source_commit']
    subprocess.run(['git','-C',source,'diff','--quiet','HEAD','--','sms_wsj/database','sms_wsj/reverb'],check=True)
    rooms=root/'outputs/arraydps-sms-rooms/test/rooms/scenarios.json'
    assert sha(rooms)==room_receipt['geometry_sha256']
    geometry=read(rooms)['datasets']['test_eval92'][number]
    def demo(key):
        path=root/'data/arraydps/author-spatial'/key
        info=preset['files'][key]
        assert sha(path)==info['file_sha256'] and info['channels']==1
        wav,sr=sf.read(str(path),dtype='float64')
        assert sr==8000 and wav.shape==(info['frames'],)
        return wav,path
    mix,mixpath=demo(f'demo_results/mixture/smswsj/{uid}.wav')
    tracks=[demo(f'demo_results/anechoic/smswsj/{uid}/s{i}.wav') for i in (1,2)]
    images=[demo(f'demo_results/clean/smswsj/{uid}/s{i}.wav')[0] for i in (1,2)]
    filters=[directory/'test_eval92'/number/f'h_{i}.wav' for i in range(2)]
    if number=='0':
        for path in filters:
            assert sha(path)==room_receipt['filters'][path.name]['file_sha256']
    else:
        sub=read(directory/'scenarios.json')
        assert sub['datasets']['test_eval92'][number]==geometry
        generation=read(directory/'generation.json')
        assert generation['source_commit']==room_receipt['source_commit'] and generation['scenario_sha256']==sha(directory/'scenarios.json')
        assert all(generation['filters'][str(path.relative_to(directory))]==sha(path) for path in filters)
    rir=[]
    for path in filters:
        h,rate=sf.read(str(path),always_2d=True,dtype='float64')
        assert rate==8000 and h.shape==(8192,6)
        rir.append(h.T)
    geometry=dict(geometry,audio_path={'rir':[str(p) for p in filters]})
    # The demo has already padded both dry tracks to observation length.
    # The public metadata are used only for room-dependent weights and timing.
    descriptions=[dict(example_id=id_,speaker_id=id_[:3],num_samples=len(w),audio_path={'observation':str(p)},
                       gender=None,kaldi_transcription=None) for id_,(w,p) in zip((first,second),tracks)]
    example=get_randomized_example(geometry,descriptions,None,'test_eval92')
    assert example['example_id']==uid and example['offset']==[0,0] and example['num_samples']['observation']==len(mix)
    example['audio_data']=dict(original_source=[w for w,_ in tracks],rir=np.stack(rir))
    result=scenario_map_fn(example,sync_speech_source=True,add_speech_image=True,
                           add_speech_reverberation_early=True,add_speech_reverberation_tail=True,add_noise_image=True)
    signals=result['audio_data']
    assert np.allclose(signals['speech_reverberation_early']+signals['speech_reverberation_tail'],signals['speech_image'])
    assert np.array_equal(signals['speech_image'].sum(axis=0)+signals['noise_image'],signals['observation'])
    out=root/'outputs/arraydps-sms-demo-renders'/uid
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'signals.npz'
    if not dest.exists():
        np.savez_compressed(dest,**{k:signals[k].astype(np.float32) for k in
            ('observation','speech_reverberation_early','speech_reverberation_tail','speech_image','noise_image')})
    with np.load(dest,allow_pickle=False) as stored:
        assert all(np.array_equal(stored[k],signals[k].astype(np.float32)) for k in stored.files)
    record=dict(example=uid,source_commit=room_receipt['source_commit'],render_source_sha256=sha(source/'sms_wsj/database/utils.py'),
                author_demos_sha256=sha(proofs/'arraydps-sms-author-ground-truth.json'),room_manifest_sha256=sha(rooms),
                filter_sha256={p.name:sha(p) for p in filters},observation_reference_sha256=sha(mixpath),
                dry_track_sha256=[sha(p) for _,p in tracks],log_weights=example['log_weights'],snr_db=example['snr'],
                microphone_1_full_images=[compare(signals['speech_image'][i,0],images[i]) for i in range(2)],
                microphone_1_observation=compare(signals['observation'][0],mix),six_channel_outputs_sha256=sha(dest),
                scope='From published, already synchronized PCM16 demo playback. Only microphone one has published reference audio. Fitted gains are descriptive and are never applied to the benchmark.')
    (proofs/f'arraydps-sms-author-render-{number}.json').write_text(json.dumps(record,indent=2)+'\n')
    print(uid,record['microphone_1_observation'],[r['correlation'] for r in record['microphone_1_full_images']],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('example')
    parser.add_argument('rir_root',type=Path)
    args=parser.parse_args()
    render(args.example,args.rir_root)
