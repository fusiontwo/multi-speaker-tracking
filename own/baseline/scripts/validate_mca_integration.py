"""Check the actually executed synthesis -> native features -> KD contract."""
from pathlib import Path
import json
import numpy as np
import soundfile as sf
from evaluation.io import digest,read_jsonl
from baselines.mca_dcf_ds.session_nsd import select_speakers


def validate():
    root=Path('results/metrics/mca_synthesis_integration');s=json.loads((root/'summary.json').read_text())
    source=Path('results/metrics/mca_adaptation_synthesis/dev/000')
    assert not s['full_paper_training'] and not s['ground_truth_used'] and s['updates']==1
    assert s['original_tensors']==531 and s['teacher_before']==s['teacher_after']
    assert s['student_before']!=s['student_after']
    for p,h in s['source_hashes'].items():assert digest(p)==h
    for p,h in [('frontend/metadata.json','feature_metadata_sha256'),('frontend/features.npz','features_sha256'),('inputs.npz','inputs_sha256')]:
        assert digest(root/p)==s[h]
    commands=json.loads((root/'frontend/commands.json').read_text())
    assert commands and all(c['returncode']==0 for c in commands)
    recipe=read_jsonl(source/'recipes.jsonl')[0]
    pool={r['segment_id']:r for r in read_jsonl(source/'selected_segments.jsonl')}
    expected=[]
    for e in recipe['events']:
        r=pool[e['segment_id']];expected.append(dict(speaker=e['speaker_id'],start=e['offset_sample']/16000,
            end=(e['offset_sample']+r['end_sample']-r['start_sample'])/16000))
    prior=json.loads((root/'prior.json').read_text())
    assert prior['segments']==expected and prior['conditioning']=='estimated'
    wave=source/'first_mixture.wav';assert digest(wave)==s['input_audio_sha256']
    original,sr=sf.read(wave,dtype='float32',always_2d=True)
    derived,sr2=sf.read(s['input_quantization']['path'],dtype='float32')
    assert sr==sr2==16000 and np.array_equal(original[:,0],derived)
    assert s['input_quantization']['max_absolute_quantization_error']==0.
    x=np.load(root/'inputs.npz');f=np.load(root/'frontend/features.npz')
    selected=select_speakers(f['initial_activity'][:,:800])
    assert len(selected)==4 and not s['padding_ids']
    np.testing.assert_array_equal(x['fbank'][0],f['fbank'][:800].T)
    np.testing.assert_array_equal(x['ivectors'][0],f['ivectors'][selected])
    np.testing.assert_array_equal(x['labels'][0],f['initial_activity'][selected,:800])
    init=x['labels'][0].copy();init[:,f['initial_activity'][:,:800].sum(0)>=2]=0
    np.testing.assert_array_equal(x['initial_activity'][0],init)
    loss=s['losses'];assert abs(loss['total']-((1-s['alpha'])*loss['bce']+s['alpha']*loss['kd']))<1e-6
    result=dict(status='actual_generated_audio_native_features_KD_contract_verified',
        native_commands=len(commands),native_frames=len(f['fbank']),enrolled_speakers=len(f['ivectors']),
        original_tensors=531,optimizer_updates=1,full_paper_training=False,
        artifact_hashes={str(root/p):digest(root/p) for p in ['summary.json','prior.json','inputs.npz','frontend/metadata.json','frontend/features.npz','frontend/commands.json']},
        validator_sha256=digest(__file__))
    Path('results/logs/mca_synthesis_integration_validation.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':print(json.dumps(validate(),indent=2))
