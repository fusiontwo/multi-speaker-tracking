"""Measured GT-initialized cACGMM/MVDR on the frozen ArrayDPS dev cohort.

An oracle diagnostic, NOT a trained MCA-DCF-DS or SI-SSD reproduction. Reports
real costs and text, retaining masks/audio for inspection. No simulated metrics.
"""
from pathlib import Path
import dataclasses
import json
import time
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from meeteval.wer.wer.cp import cp_word_error_rate
from meeteval.wer.wer.orc import orc_word_error_rate
from evaluation.io import read_jsonl, load_audio, digest
from evaluation.spatial import souden_mvdr
from baselines.mca_dcf_ds.spatial_clustering import long_window_masks
from .arraydps_asr import normalize


def main():
    config_path=Path('configs/mvdr_oracle_pilot.json');cfg=json.loads(config_path.read_text())
    cases=json.loads(Path(cfg['cohort']).read_text());sessions=read_jsonl('results/manifests/sessions.jsonl')
    root=Path('results/metrics/mvdr_oracle_pilot');root.mkdir(parents=True,exist_ok=True)
    revision='0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
    path=Path('/home/yereum/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots')/revision
    checkpoint=digest(path/'model.bin')
    if checkpoint!='e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da':
        raise ValueError('ASR checkpoint differs from controlled ArrayDPS pilot')
    t=time.perf_counter();model=WhisperModel(str(path),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    load_time=time.perf_counter()-t
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
    window=torch.hann_window(cfg['n_fft'])
    for i,c in enumerate(cases):
        folder=root/f'case_{i:02d}';folder.mkdir(exist_ok=True)
        result=folder/'result.json'
        if result.exists():
            old=json.loads(result.read_text())
            if old['config_sha256']!=digest(config_path):raise ValueError('Existing results use another protocol')
            continue
        session=next(s for s in sessions if s['dataset']=='libricss' and s['session']==c['session'])
        if session['split']!='dev':raise ValueError('Pilot must not tune on test')
        start=time.perf_counter();raw,sr=load_audio(session['recordings'][0],c['start'],c['end'])
        io_seconds=time.perf_counter()-start
        if sr!=cfg['sample_rate']:raise ValueError('Rate mismatch')
        ref={u['speaker']:' '.join(normalize(u['text'])) for u in c['utterances']}
        if len(ref)!=2:raise ValueError('Frozen two-speaker cohort mismatch')
        outputs={}
        for channels in cfg['channel_subsets']:
            action=f'oracle_cacgmm_mvdr_{len(channels)}ch';start=time.perf_counter()
            z=torch.stft(torch.from_numpy(raw[:,channels].T.copy()),n_fft=cfg['n_fft'],hop_length=cfg['hop'],
                         window=window,center=True,pad_mode='reflect',return_complex=True).numpy()
            times=np.arange(z.shape[-1])*cfg['hop']/sr+c['start']
            prior=np.stack([(times>=u['start'])&(times<u['end']) for u in c['utterances']]).astype(float)
            masks,metadata=long_window_masks(z,prior,**cfg['cACGMM'])
            signals=[]
            for speaker in range(2):
                interference=masks.sum(axis=0)-masks[speaker]
                enhanced,_=souden_mvdr(z,masks[speaker],interference,
                    reference=channels.index(cfg['reference_channel']),diagonal_loading=cfg['diagonal_loading'])
                wav=torch.istft(torch.from_numpy(enhanced.astype(np.complex64)),n_fft=cfg['n_fft'],
                    hop_length=cfg['hop'],window=window,center=True,length=len(raw)).numpy()
                if not np.isfinite(wav).all():raise RuntimeError('Nonfinite output')
                signals.append(wav)
            separation_seconds=time.perf_counter()-start
            hyp={};segments={};asr_seconds=0.
            for k,wav in enumerate(signals):
                sf.write(folder/f'{action}_s{k}.wav',wav,sr,subtype='FLOAT')
                start=time.perf_counter()
                decoded,_=model.transcribe(wav,language='en',task='transcribe',beam_size=5,temperature=0.,
                    condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
                seg=[dataclasses.asdict(s) for s in decoded];asr_seconds+=time.perf_counter()-start
                hyp[str(k)]=' '.join(' '.join(normalize(s['text'])) for s in seg);segments[str(k)]=seg
            np.savez_compressed(folder/f'{action}_masks.npz',masks=masks,initial_activity=prior,frame_times_seconds=times)
            cp=dataclasses.asdict(cp_word_error_rate(ref,hyp))
            orc=dataclasses.asdict(orc_word_error_rate(list(ref.values()),hyp))
            outputs[action]=dict(channel_subset=channels,hypotheses=hyp,segments=segments,cpwer=cp,orcwer=orc,
                separation_seconds=separation_seconds,asr_seconds=asr_seconds,
                measured_processing_seconds=separation_seconds+asr_seconds,
                peak_gpu_allocated_bytes=0,flops=None,cacgmm=metadata)
            print(json.dumps(dict(case=i,action=action,cpWER=cp['error_rate'],ORC_WER=orc['error_rate'],
                                 seconds=separation_seconds+asr_seconds)),flush=True)
        result.write_text(json.dumps(dict(status='supplemental_oracle_diagnostic_completed',case=i,
            dataset='libricss',session=c['session'],split='dev',leakage_group='libricss:session0',duration=c['duration'],
            config_sha256=digest(config_path),cohort_sha256=digest(cfg['cohort']),references=ref,
            outputs=outputs,shared_audio_read_seconds=io_seconds,asr_load_seconds=load_time,
            asr_model='mobiuslabsgmbh/faster-whisper-large-v3-turbo',asr_revision=revision,asr_sha256=checkpoint,
            oracle_source_count=True,oracle_boundaries=True,oracle_initial_activity=True,
            cost_scope='Warm STFT+GT-prior construction+cACGMM+MVDR+iSTFT+ASR; audio read/load separate; no realistic candidate detector',
            not_evaluated=['session diarization','localization','clean-reference separation','FLOPs','full scheduler end-to-end latency']),indent=2))


if __name__=='__main__':main()
