"""Explicit source-session enrollment profile for the generated adaptation corpus.

The same actual Kaldi i-vectors used for original-recording NSD are retained for
that recording's synthetic speakers. This is a disclosed, qualified training
interface choice; the MCA paper does not specify its adaptation enrollment unit.
It is NOT an automatic fallback from failed per-mixture enrollment. The latter
experiment and all failures remain separate. No evaluation labels are consumed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import traceback

import numpy as np
import soundfile as sf

from evaluation.io import digest, read_jsonl, write_jsonl
from .adaptation_data import read_pool, render, array_hash
from .adaptation_corpus import recipe_prior, validate_features


SCOPE = ('Qualified LibriCSS adaptation corpus with fixed real source-session enrollment; '
         'not verified original MCA adaptation enrollment or training')


def select_enrollment(meta, embeddings, session, audio_path, speakers):
    if (meta['session']!=session or meta['conditioning']!='estimated' or
            Path(meta['audio_path']).resolve()!=Path(audio_path).resolve()):
        raise ValueError('Cross-recording or oracle enrollment is forbidden')
    if embeddings.shape!=(len(meta['speakers']),100) or not np.isfinite(embeddings).all():
        raise ValueError('Malformed source enrollment')
    if len(set(meta['speakers']))!=len(meta['speakers']) or not set(speakers)<=set(meta['speakers']):
        raise ValueError('Missing or ambiguous source-speaker enrollment')
    return np.stack([embeddings[meta['speakers'].index(s)] for s in speakers])


def exact_pcm16(x):
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Finite mono source channel required')
    values=np.rint(x.astype(np.float64)*32768)
    if values.min() < -32768 or values.max()>32767:
        raise ValueError('Clipping would be required; refusing implicit normalization')
    pcm=values.astype(np.int16)
    error=np.max(np.abs(x.astype(np.float64)-pcm.astype(np.float64)/32768))
    if error!=0:raise ValueError('This exact profile forbids waveform quantization error')
    return pcm


def native_fbank(scratch, audio, commands):
    root=Path.cwd();bins=root/'.kaldi/bin';source=root/'vendor/nsd_ms2s'
    sf.write(scratch/'input.wav',exact_pcm16(audio[:,0]),16000,subtype='PCM_16')
    (scratch/'wav.scp').write_text(f'recording {scratch}/input.wav\n')
    cfg=scratch/'fbank.conf'
    cfg.write_text((source/'conf/fbank_16k.conf').read_text()+'\n--frame-shift=10.0\n--channel=0\n')
    calls=[('compute-fbank-feats',[f'--config={cfg}',f'scp:{scratch}/wav.scp',f'ark:{scratch}/raw.ark']),
           ('copy-feats',['--compress=true',f'ark:{scratch}/raw.ark',f'ark:{scratch}/compressed.ark']),
           ('apply-cmvn-sliding',['--norm-vars=false','--center=true','--cmn-window=300',
                                f'ark:{scratch}/compressed.ark',f'ark:{scratch}/fbank.ark'])]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for name,args in calls:
        begin=time.perf_counter();cmd=[str(bins/name),*args]
        with (scratch/f'{name}.log').open('w') as log:
            result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        commands.append(dict(argv=cmd,seconds=time.perf_counter()-begin,returncode=result.returncode))
        if result.returncode:raise RuntimeError(f'Native {name} failed')
    import kaldiio
    with kaldiio.ReadHelper(f'ark:{scratch}/fbank.ark') as reader:items=dict(reader)
    return items['recording']


def prepare_recording(source, enrollment, output, resume=False):
    source=Path(source).resolve();enrollment=Path(enrollment).resolve();output=Path(output).resolve()
    begin=time.perf_counter();sm=json.loads((source/'summary.json').read_text())
    fm=json.loads((enrollment/'metadata.json').read_text())
    with np.load(enrollment/'features.npz') as f:emb=f['ivectors'].copy()
    pool_rows=read_jsonl(source/'selected_segments.jsonl');pool={r['segment_id']:r for r in pool_rows}
    recipes=read_jsonl(source/'recipes.jsonl');rendered=read_jsonl(source/'rendered.jsonl')
    if len(recipes)!=sm['mixtures'] or len(rendered)!=len(recipes):raise ValueError('Incomplete synthesis')
    if digest(sm['source_audio'])!=sm['source_audio_sha256']:raise ValueError('Source audio changed')
    select_enrollment(fm,emb,sm['session'],sm['source_audio'],sorted({r['speaker_id'] for r in pool_rows}))
    protocol=dict(scope=SCOPE,source_recording=sm['session'],source_split=source.parent.name,
        enrollment_profile='fixed_source_session_actual_Kaldi_ivectors',
        enrollment_unit_not_specified_by_paper=True,ground_truth_used=False,
        expected_mixtures=len(recipes),window_frames=800,training_hop_frames=400,
        feature_frame_shift_ms=10,decision_grid='n*0.01, existing DCF convention',
        source_hashes={str(p):digest(p) for p in [source/'summary.json',source/'recipes.jsonl',
            source/'selected_segments.jsonl',source/'rendered.jsonl',enrollment/'metadata.json',
            enrollment/'features.npz',Path(__file__),Path('baselines/mca_dcf_ds/adaptation_corpus.py')]})
    if output.exists():
        if not resume or json.loads((output/'protocol.json').read_text())!=protocol:
            raise ValueError('Existing output requires identical --resume protocol')
    else:
        output.mkdir(parents=True);(output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    bank=read_pool(sm['source_audio'],pool_rows,16000,7);rows=[]
    for i,recipe in enumerate(recipes):
        target=output/f'{i:05d}';receipt=target/'receipt.json'
        if receipt.exists():
            row=json.loads(receipt.read_text())
            if row['status']=='completed' and digest(target/'features.npz')!=row['features_sha256']:
                raise ValueError('Prepared feature changed')
            rows.append(row);continue
        if shutil.disk_usage(output).free<3*2**30:raise OSError('Less than3GiB disk headroom; resume required')
        target.mkdir(exist_ok=True);started=time.perf_counter();commands=[]
        row=dict(mixture_id=i,source_recording=sm['session'],source_split=source.parent.name,
                 generated_samples=recipe['length_samples'])
        with tempfile.TemporaryDirectory(prefix='mca_session_features_') as td:
            scratch=Path(td)
            try:
                audio=render(recipe,bank)
                if array_hash(audio)!=rendered[i]['waveform_sha256']:raise ValueError('Synthesis waveform mismatch')
                identity=dict(dataset='libricss_adaptation_synthesis',session=sm['session']+f'::mixture{i}',recording='array')
                prior=recipe_prior(recipe,pool,identity,source)
                speakers=sorted({s['speaker'] for s in prior['segments']})
                enrollment_values=select_enrollment(fm,emb,sm['session'],sm['source_audio'],speakers)
                fbank=native_fbank(scratch,audio,commands)
                activity=np.zeros((len(speakers),len(fbank)),np.float32)
                for segment in prior['segments']:
                    first=int(segment['start']*1000/10)
                    last=first+int((segment['end']-segment['start'])*1000/10)
                    activity[speakers.index(segment['speaker']),first:last]=1
                features=dict(fbank=fbank,ivectors=enrollment_values,initial_activity=activity,
                              decision_times_seconds=np.arange(len(fbank))*.01)
                metadata=dict(**identity,speakers=speakers,conditioning='estimated',source_recording=sm['session'],
                    source_split=source.parent.name,scope=SCOPE,enrollment_profile=protocol['enrollment_profile'],
                    source_enrollment_metadata_sha256=digest(enrollment/'metadata.json'),
                    source_enrollment_features_sha256=digest(enrollment/'features.npz'),
                    source_waveform_array_sha256=rendered[i]['waveform_sha256'],
                    fbank_provenance=fm['fbank_provenance'],frame_count=len(fbank),
                    pcm_conversion=dict(clipping=False,resampling=False,normalization=False,max_absolute_quantization_error=0.),
                    temporary_audio_and_ark_removed=True,replay=dict(source=str(source),mixture_id=i),
                    prior=prior,original_paper_training_complete=False)
                starts=validate_features(features,metadata)
                np.savez_compressed(target/'features.npz',**features)
                (target/'metadata.json').write_text(json.dumps(metadata))
                row.update(status='completed',frames=len(fbank),speakers=speakers,training_windows=len(starts),
                    feature_bytes=(target/'features.npz').stat().st_size,features_sha256=digest(target/'features.npz'),
                    metadata_sha256=digest(target/'metadata.json'),pcm_max_absolute_error=0.)
            except Exception as exc:
                row.update(status='failed',error_type=type(exc).__name__,error=str(exc))
                (scratch/'failure.log').write_text(traceback.format_exc())
            finally:
                (target/'commands.json').write_text(json.dumps(commands))
                with gzip.open(target/'native_logs.txt.gz','wt') as log:
                    for p in sorted(scratch.glob('*.log')):log.write('\nFILE '+p.name+'\n'+p.read_text(errors='replace'))
        row['wall_seconds']=time.perf_counter()-started;receipt.write_text(json.dumps(row));rows.append(row)
        if i%100==0:print(json.dumps(dict(split=source.parent.name,index=source.name,done=len(rows),total=len(recipes),status=row['status'])),flush=True)
    complete=[r for r in rows if r['status']=='completed'];write_jsonl(output/'mixtures.jsonl',rows)
    summary=dict(scope=SCOPE,status='complete_native_feature_corpus' if len(complete)==len(recipes) else 'incomplete_native_feature_corpus',
        source_recording=sm['session'],source_split=source.parent.name,expected_mixtures=len(recipes),completed_mixtures=len(complete),
        failed_mixtures=len(rows)-len(complete),native_frames=sum(r['frames'] for r in complete),
        training_windows=sum(r['training_windows'] for r in complete),feature_bytes=sum(r['feature_bytes'] for r in complete),
        generated_seconds=sum(r['generated_samples'] for r in complete)/16000,max_pcm_absolute_error=0.,
        manifest_sha256=digest(output/'mixtures.jsonl'),protocol_sha256=digest(output/'protocol.json'),
        elapsed_seconds=time.perf_counter()-begin,original_paper_training_complete=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2));return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='results/metrics/mca_adaptation_synthesis')
    p.add_argument('--enrollment',default='results/metrics/nsd_full_cohort')
    p.add_argument('--output',default='results/metrics/mca_session_enrolled_features')
    p.add_argument('--split',choices=['dev','test'],required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true')
    a=p.parse_args();dirs=sorted(p.parent for p in (Path(a.source)/a.split).glob('*/summary.json'))
    if not dirs or a.workers<1:raise ValueError('Complete input cohort and positive worker count required')
    out=Path(a.output)/a.split;out.mkdir(parents=True,exist_ok=True);begin=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(prepare_recording,str(d),str(Path(a.enrollment)/a.split/d.name/'frontend'),str(out/d.name),a.resume):d for d in dirs}
        for f in as_completed(jobs):
            try:r=f.result()
            except Exception as exc:r=dict(status='interrupted',source_recording=str(jobs[f]),error=str(exc))
            rows.append(r);(out/'batch_progress.json').write_text(json.dumps(rows,indent=2))
    result=dict(scope=SCOPE,split=a.split,recordings=len(dirs),workers=a.workers,
        completed_recordings=sum(r['status']=='complete_native_feature_corpus' for r in rows),
        wall_seconds=time.perf_counter()-begin,results=rows,full_paper_training_complete=False)
    (out/'batch_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)
    if result['completed_recordings']!=len(dirs):raise SystemExit(2)


if __name__=='__main__':main()
