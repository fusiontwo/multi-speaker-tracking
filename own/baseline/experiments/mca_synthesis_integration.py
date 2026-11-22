"""Actual Eq14 waveform -> native Kaldi -> original full NSD KD contract.

One generated development mixture is an integration check, not the five-epoch
paper experiment. Teacher provenance remains explicitly unverified for MCA.
"""
from pathlib import Path
import json
import subprocess
import time
import numpy as np
import soundfile as sf
import torch
import kaldiio
from evaluation.io import digest,read_jsonl,write_jsonl
from baselines.mca_dcf_ds.session_nsd import select_speakers,BANK
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
from baselines.mca_dcf_ds.kd_adaptation import KDAdaptation
from experiments.mca_kd_contract import state_hash


def main():
    out=Path('results/metrics/mca_synthesis_integration');out.mkdir(parents=True,exist_ok=False)
    source=Path('results/metrics/mca_adaptation_synthesis/dev/000')
    meta=json.loads((source/'summary.json').read_text());recipe=read_jsonl(source/'recipes.jsonl')[0]
    pool={r['segment_id']:r for r in read_jsonl(source/'selected_segments.jsonl')}
    audio=source/'first_mixture.wav';info=sf.info(audio)
    assert info.samplerate==16000 and info.channels==7
    identity=dict(dataset='libricss_adaptation_synthesis',session=meta['session']+'::mixture0',recording='array')
    record=dict(recording='array',sample_rate=16000,channels=7,duration=info.frames/16000,audio_paths=[str(audio.resolve())])
    write_jsonl(out/'manifest.jsonl',[dict(dataset=identity['dataset'],session=identity['session'],recordings=[record])])
    labels=[]
    for e in recipe['events']:
        r=pool[e['segment_id']];labels.append(dict(speaker=e['speaker_id'],start=e['offset_sample']/16000,
            end=(e['offset_sample']+r['end_sample']-r['start_sample'])/16000))
    prior=dict(**identity,conditioning='estimated',segments=labels,
        provenance=dict(source='Generated pseudo-speaker activities from actual Eq14 recipe; not GT acoustic truth',
            recipe_path=str(source/'recipes.jsonl'),recipe_file_sha256=digest(source/'recipes.jsonl')))
    (out/'prior.json').write_text(json.dumps(prior,indent=2))
    command=['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features','--manifest',str(out/'manifest.jsonl'),
        '--dataset',identity['dataset'],'--session',identity['session'],'--recording','array','--channel','0',
        '--prior',str(out/'prior.json'),'--output',str(out/'frontend'),'--fbank-frame-shift-ms','10','--allow-pcm16-cache']
    (out/'command.json').write_text(json.dumps(command,indent=2))
    with (out/'frontend.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    fm=json.loads((out/'frontend/metadata.json').read_text());features=np.load(out/'frontend/features.npz')
    speakers=fm['speakers'];N=len(features['fbank'])
    if N<800:raise ValueError('No full original 800-frame training window')
    pseudo=features['initial_activity'][:,:800].copy();selected=select_speakers(pseudo)
    # Padding is real CHiME7 training enrollment, never invented embeddings.
    with kaldiio.ReadHelper(f'ark:{BANK}') as reader:items=list(reader)
    bank=np.stack([v for _,v in items]).reshape(len(items),100)
    rng=np.random.RandomState(2026);chosen=rng.choice(len(bank),4-len(selected),replace=False)
    embedding=np.concatenate([features['ivectors'][selected],bank[chosen]])
    target=np.concatenate([pseudo[selected],np.zeros((len(chosen),800),np.float32)])
    initialization=target.copy();initialization[:,pseudo.sum(0)>=2]=0
    inputs=dict(fbank=features['fbank'][:800].T[None],ivectors=embedding[None],
        initial_activity=initialization[None],labels=target[None])
    np.savez_compressed(out/'inputs.npz',**inputs)
    torch.manual_seed(2026);torch.set_num_threads(4)
    checkpoint='checkpoints/dcf_ds/SC_DCF_DS.model'
    student,provenance=load_predecessor_nsd(checkpoint);teacher,_=load_predecessor_nsd(checkpoint)
    old_t=state_hash(teacher);old_s=state_hash(student)
    trainer=KDAdaptation(student,teacher)
    batch={k:torch.as_tensor(v,device='cuda',dtype=torch.float32) for k,v in inputs.items()}
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
    losses=trainer.step(batch)
    torch.cuda.synchronize();seconds=time.perf_counter()-begin
    new_t,new_s=state_hash(teacher),state_hash(student)
    assert new_t==old_t and new_s!=old_s
    result=dict(status='completed_actual_synthesis_frontend_full_NSD_KD_integration_contract',
        full_paper_training=False,examples=1,updates=1,teacher='Independent SC checkpoint copy; NOT verified MCA training-set teacher',
        dataset=identity,input_audio_sha256=digest(audio),original_channels=7,NSD_reference_channel=0,
        synthesized_pseudo_labels=True,ground_truth_used=False,frame_count=N,window_frames=800,
        enrolled_speakers=speakers,window_speakers=[speakers[i] for i in selected],
        padding_ids=[items[i][0] for i in chosen],padding_bank_sha256=digest(BANK),
        feature_metadata_sha256=digest(out/'frontend/metadata.json'),features_sha256=digest(out/'frontend/features.npz'),
        inputs_sha256=digest(out/'inputs.npz'),checkpoint_sha256=provenance['checkpoint_sha256'],
        original_tensors=provenance['state_tensors'],student_before=old_s,student_after=new_s,teacher_before=old_t,teacher_after=new_t,
        losses=losses,learning_rate=1e-5,alpha=.005,seed=2026,update_seconds=seconds,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        input_quantization=fm.get('pcm_conversion',fm.get('pcm16_conversion')),
        source_hashes={p:digest(p) for p in [__file__,'baselines/mca_dcf_ds/kaldi_features.py','baselines/mca_dcf_ds/kd_adaptation.py']},
        limitation='Actual generated-waveform integration is verified for one development example. No claim of full generated-corpus feature extraction, five-epoch training, verified teacher or adapted accuracy.')
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
