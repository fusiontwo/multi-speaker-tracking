"""Grade every fixed sample and mixture-only selected output; no GT selector."""
import argparse
import dataclasses
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from meeteval.wer.wer.cp import cp_word_error_rate
from evaluation.io import read_jsonl,load_audio,digest,write_jsonl
from experiments.arraydps_asr import normalize
from baselines.arraydps.selection import mixture_snr,select_maximum_likelihood


def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    root=Path('results/metrics/arraydps_five_trials');plan=json.loads((root/'protocol.json').read_text())
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    model_path=sorted(Path('/home/yereum/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*'))[-1]
    model=WhisperModel(str(model_path),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    asr_hash=digest(model_path/'model.bin');rows=[]
    for i,c in enumerate(plan['cases']):
        folder=root/f'case_{i:02d}';start=time.monotonic()
        while not (folder/'run.json').exists():
            if not a.wait or time.monotonic()-start>1800:raise RuntimeError('Required complete sampling output unavailable')
            time.sleep(5)
        old=Path(plan['first_trial_reused'])/f'case_{i:02d}'
        previous=json.loads((old/'run.json').read_text());current=json.loads((folder/'run.json').read_text())
        old_asr=json.loads((old/'asr.json').read_text())
        if old_asr['checkpoint_sha256']!=asr_hash:raise ValueError('ASR checkpoint mismatch')
        if json.loads((old/'input_case.json').read_text())!=c:raise ValueError('Reused candidate differs')
        for key in ['recipe','steps','hop_length','sigma_min','Schurn','channels','num_sources','checkpoint_sha256','start','duration']:
            if previous[key]!=current[key]:raise ValueError('Reused/new sampling setting differs: '+key)
        if previous['trials']!=1 or current['trials']!=4 or current['trial_start']!=1:raise ValueError('Expected exact five fixed samples')
        session=sessions[c['session']];rec=next(r for r in session['recordings'] if r['recording']=='array')
        raw,sr=load_audio(rec,c['start'],c['end'],[0]);assert sr==16000
        mixture=resample_poly(raw,1,2,axis=0).astype('float32')[:,0]
        scores=[];arrays=[];sources=[]
        for trial in range(5):
            source=old if trial==0 else folder
            paths=[source/f'trial{trial}_reference_s{k}.wav' for k in range(2)]
            tracks=[]
            for path in paths:
                data,rate=sf.read(path,dtype='float32');assert rate==8000 and data.shape==mixture.shape
                tracks.append(data)
            audio=np.stack(tracks);arrays.append(audio)
            scores.append(float(mixture_snr(torch.from_numpy(mixture),torch.from_numpy(audio))))
            measurement=previous['measurements'][0] if trial==0 else current['measurements'][trial-1]
            sources.append(dict(trial=trial,seed=measurement['seed'],run_sha256=digest(source/'run.json'),
                source_run=str(source/'run.json'),audio_hashes={str(path):digest(path) for path in paths},
                sampling_seconds=measurement['sampling_and_postfilter_seconds'],
                peak_gpu_allocated_bytes=measurement['peak_gpu_memory_bytes']))
        selected=select_maximum_likelihood(scores)
        selection=dict(case=i,selected_trial=selected,mixture_snr_db=scores,
            criterion='Exact original FCP reference-channel mixture reconstruction SNR; first argmax; no GT',
            selection_timestamp_ns=time.time_ns(),source_trials=sources,
            protocol_sha256=digest(root/'protocol.json'),code_sha256=digest('baselines/arraydps/selection.py'))
        # Commit selection before reading any new ASR result or reference text.
        (folder/'selection.json').write_text(json.dumps(selection,indent=2))
        refs=old_asr['references'];outputs=[old_asr['outputs']['arraydps_3ch']]
        for trial in range(1,5):
            hypotheses={};segments={};elapsed=0.
            for k,wave in enumerate(arrays[trial]):
                before=time.perf_counter()
                result,_=model.transcribe(resample_poly(wave,2,1),language='en',task='transcribe',beam_size=5,
                    temperature=0.,condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
                result=[dataclasses.asdict(x) for x in result]
                hypotheses[str(k)]=' '.join(' '.join(normalize(x['text'])) for x in result)
                segments[str(k)]=result;elapsed+=time.perf_counter()-before
            outputs.append(dict(hypotheses=hypotheses,segments=segments,asr_seconds=elapsed,
                cpwer=dataclasses.asdict(cp_word_error_rate(refs,hypotheses))))
        result=dict(case=i,references=refs,outputs=outputs,raw_output=old_asr['outputs']['raw_channel_0'],
            selected_trial=selected,asr_checkpoint_sha256=asr_hash,asr_local_revision=model_path.name,
            normalization=old_asr['normalization'],beam_size=5,device='cpu',compute_type='int8',
            source_asr_sha256=digest(old/'asr.json'),runtime_note='New CPU ASR can overlap GPU sampling; not isolated speed benchmark',
            generation_total_seconds=sum(r['sampling_seconds'] for r in sources),
            selected_output_asr_seconds=outputs[selected]['asr_seconds'],
            selection_sha256=digest(folder/'selection.json'),code_sha256=digest(__file__))
        (folder/'five_trial_asr.json').write_text(json.dumps(result,indent=2))
        rows.append(dict(case=i,selected_trial=selected,mixture_snr_db=scores,
            selected_cpWER=outputs[selected]['cpwer']['error_rate']))
        write_jsonl(root/'asr_progress.jsonl',rows);print(json.dumps(rows[-1]),flush=True)


if __name__=='__main__':main()
