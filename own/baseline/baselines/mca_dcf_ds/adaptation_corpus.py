"""Materialize native training features from the measured Eq.14 recipes.

Each output corpus belongs to ONE source recording. No teacher, training claim,
GT label, missing enrollment or missing waveform is synthesized by this module.
The existing qualified frontend is executed for every mixture, not approximated
by concatenating features of its component segments. Scratch WAV/ARK files are
discarded only after compact features, complete logs and provenance are saved.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import gzip
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import soundfile as sf

from evaluation.io import digest, read_jsonl, write_jsonl
from .adaptation_data import array_hash, read_pool, render


SCOPE = ('Full generated-corpus native feature preparation using qualified SC/spatial '
         'priors on LibriCSS; not original MCA training or clean acoustic references')


def training_starts(total, width=800, hop=400):
    """Original reader_sc_s2s.prepare_segment, restricted to full windows.

    A short mixture is reported as unusable, never padded with invented silence.
    This is the predecessor's training enumeration, NOT its inference enumeration.
    """
    if not isinstance(total, (int, np.integer)) or total < width or not 0 < hop <= width:
        raise ValueError('A full window and valid hop are required')
    starts = []
    at = 0
    while at < total:
        if at + width < total:
            starts.append(at)
            at += hop
        else:
            starts.append(max(0, total-width))
            break
    return starts


def recipe_prior(recipe, pool, identity, source):
    segments = []
    for event in recipe['events']:
        row = pool[event['segment_id']]
        if str(event['speaker_id']) != str(row['speaker_id']):
            raise ValueError('Recipe/pool identity disagreement')
        start = event['offset_sample']
        end = start + row['end_sample'] - row['start_sample']
        if not 0 <= start < end <= recipe['length_samples']:
            raise ValueError('Recipe event outside waveform')
        segments.append(dict(speaker=str(event['speaker_id']), start=start/16000, end=end/16000))
    return dict(**identity, conditioning='estimated', segments=segments,
        provenance=dict(source='Eq14 recipe pseudo-labels, not ground truth',
                        recipes_sha256=digest(source/'recipes.jsonl')))


def validate_features(features, meta):
    f = features['fbank']; e = features['ivectors']; y = features['initial_activity']
    n = len(meta['speakers'])
    if (f.ndim != 2 or f.shape[1] != 40 or e.shape != (n,100) or
            y.shape != (n,len(f)) or len(set(meta['speakers'])) != n):
        raise ValueError('Native feature/enrollment/label shapes disagree')
    if not all(np.isfinite(x).all() for x in (f,e,y)) or not np.isin(y,[0,1]).all():
        raise ValueError('Nonfinite features or nonbinary pseudo-labels')
    if meta['fbank_provenance']['frame_shift_ms'] != 10:
        raise ValueError('Only the explicit original NSD 10ms frontend is supported')
    if not (y.sum(axis=1)>0).all():
        raise ValueError('An enrolled identity has no pseudo-label activity')
    return training_starts(len(f))


def _preserve_logs(scratch, target):
    """One compressed log keeps every native command output, including failures."""
    with gzip.open(target/'native_logs.txt.gz', 'wt') as out:
        for p in sorted(scratch.rglob('*.log')):
            out.write('\nFILE '+str(p.relative_to(scratch))+'\n')
            out.write(p.read_text(errors='replace'))


def prepare_recording(source, output, resume=False, minimum_free_gib=3.):
    from . import kaldi_features
    source = Path(source).resolve(); output = Path(output).resolve()
    begin = time.perf_counter()
    meta = json.loads((source/'summary.json').read_text())
    pools = read_jsonl(source/'selected_segments.jsonl')
    recipes = read_jsonl(source/'recipes.jsonl')
    rendered = {r['mixture_id']:r for r in read_jsonl(source/'rendered.jsonl')}
    if len(recipes) != meta['mixtures'] or len(rendered) != len(recipes):
        raise ValueError('Synthesis corpus is incomplete')
    if digest(meta['source_audio']) != meta['source_audio_sha256']:
        raise ValueError('Source waveform changed')
    source_hashes = {str(source/name):digest(source/name) for name in
                     ['summary.json','selected_segments.jsonl','recipes.jsonl','rendered.jsonl']}
    protocol = dict(scope=SCOPE, source_recording=meta['session'], source_hashes=source_hashes,
        expected_mixtures=len(recipes), source_split=source.parent.name,
        feature_frame_shift_ms=10, window_frames=800, training_hop_frames=400,
        training_window_source='vendor/nsd_ms2s/local/reader_sc_s2s.py:prepare_segment',
        original_MCA_adaptation_window_recipe_verified=False, ground_truth_used=False,
        scripts={p:digest(p) for p in [__file__, 'baselines/mca_dcf_ds/kaldi_features.py',
                                     'baselines/mca_dcf_ds/adaptation_data.py']},
        intermediate_storage='Temporary WAV/ARK only; all command receipts/logs and compact NPZ kept')
    if output.exists():
        if not resume or json.loads((output/'protocol.json').read_text()) != protocol:
            raise ValueError('Existing corpus requires --resume and an identical protocol')
    else:
        output.mkdir(parents=True)
        (output/'protocol.json').write_text(json.dumps(protocol, indent=2))
    bank = read_pool(meta['source_audio'], pools, 16000, 7)
    pool = {r['segment_id']:r for r in pools}
    rows = []
    for mixture_id, recipe in enumerate(recipes):
        target = output/f'{mixture_id:05d}'
        receipt = target/'receipt.json'
        if receipt.exists():
            row = json.loads(receipt.read_text())
            if row['status'] == 'completed':
                if digest(target/'features.npz') != row['features_sha256']:
                    raise ValueError('Prepared feature changed after completion')
                rows.append(row)
                continue
            # A failure is retained, never silently turned into a skipped example.
            rows.append(row)
            continue
        if shutil.disk_usage(output).free < minimum_free_gib*2**30:
            raise OSError('Insufficient disk headroom; corpus remains partial and resumable')
        target.mkdir(exist_ok=True)
        started = time.perf_counter()
        row = dict(mixture_id=mixture_id, source_recording=meta['session'],
                   source_split=source.parent.name, generated_samples=recipe['length_samples'])
        with tempfile.TemporaryDirectory(prefix='mca_features_') as temp:
            scratch = Path(temp)
            try:
                audio = render(recipe, bank)
                if array_hash(audio) != rendered[mixture_id]['waveform_sha256']:
                    raise ValueError('Regenerated waveform differs from verified synthesis')
                sf.write(scratch/'mixture.wav', audio, 16000, subtype='FLOAT')
                identity = dict(dataset='libricss_adaptation_synthesis',
                    session=meta['session']+f'::mixture{mixture_id}', recording='array')
                rec = dict(recording='array', sample_rate=16000, channels=7,
                           duration=len(audio)/16000, audio_paths=[str(scratch/'mixture.wav')])
                write_jsonl(scratch/'manifest.jsonl', [dict(dataset=identity['dataset'],
                            session=identity['session'], recordings=[rec])])
                prior = recipe_prior(recipe, pool, identity, source)
                (target/'prior.json').write_text(json.dumps(prior))
                args = ['--manifest',str(scratch/'manifest.jsonl'),'--dataset',identity['dataset'],
                    '--session',identity['session'],'--recording','array','--channel','0',
                    '--prior',str(target/'prior.json'),'--output',str(scratch/'frontend'),
                    '--fbank-frame-shift-ms','10','--allow-pcm16-cache']
                # One worker executes serially; no threads mutate global argv.
                old_argv = sys.argv
                try:
                    sys.argv = ['kaldi_features',*args]
                    with (scratch/'frontend_stdout.log').open('w') as log, contextlib.redirect_stdout(log):
                        kaldi_features.main()
                finally:
                    sys.argv = old_argv
                fm = json.loads((scratch/'frontend/metadata.json').read_text())
                with np.load(scratch/'frontend/features.npz') as features:
                    starts = validate_features(features, fm)
                shutil.copyfile(scratch/'frontend/features.npz', target/'features.npz')
                shutil.copyfile(scratch/'frontend/commands.json', target/'commands.json')
                fm['source_waveform_array_sha256'] = rendered[mixture_id]['waveform_sha256']
                fm['temporary_audio_and_ark_removed'] = True
                fm['replay'] = dict(source=str(source),mixture_id=mixture_id)
                (target/'metadata.json').write_text(json.dumps(fm, indent=2))
                row.update(status='completed', features_sha256=digest(target/'features.npz'),
                    metadata_sha256=digest(target/'metadata.json'), frames=fm['fbank_shape'][0],
                    speakers=fm['speakers'], training_windows=len(starts),
                    feature_bytes=(target/'features.npz').stat().st_size,
                    pcm_max_absolute_error=fm['pcm_conversion']['max_absolute_quantization_error'],
                    native_seconds=fm['wall_seconds'])
            except Exception as exc:
                row.update(status='failed', error_type=type(exc).__name__, error=str(exc))
                (scratch/'failure.log').write_text(traceback.format_exc())
                if (scratch/'frontend/commands.json').exists():
                    shutil.copyfile(scratch/'frontend/commands.json', target/'commands.json')
            finally:
                _preserve_logs(scratch,target)
        row['wall_seconds'] = time.perf_counter()-started
        receipt.write_text(json.dumps(row, indent=2)); rows.append(row)
        if mixture_id%50 == 0:
            print(json.dumps(dict(recording=source.name,split=source.parent.name,
                                  mixtures_attempted=len(rows),total=len(recipes),last_status=row['status'])),flush=True)
    complete = [r for r in rows if r['status']=='completed']
    write_jsonl(output/'mixtures.jsonl', rows)
    summary = dict(scope=SCOPE, status='complete_native_feature_corpus' if len(complete)==len(recipes)
        else 'incomplete_native_feature_corpus', source_recording=meta['session'],
        source_split=source.parent.name, expected_mixtures=len(recipes),completed_mixtures=len(complete),
        failed_mixtures=len(rows)-len(complete), native_frames=sum(r['frames'] for r in complete),
        training_windows=sum(r['training_windows'] for r in complete),
        feature_bytes=sum(r['feature_bytes'] for r in complete),
        generated_seconds=sum(r['generated_samples'] for r in complete)/16000,
        max_pcm_absolute_error=max((r['pcm_max_absolute_error'] for r in complete),default=None),
        elapsed_seconds=time.perf_counter()-begin, protocol_sha256=digest(output/'protocol.json'),
        manifest_sha256=digest(output/'mixtures.jsonl'),original_paper_training_complete=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary


def iter_training_windows(corpus, bank, seed=2026):
    """Every full predecessor window once, with stable sample IDs and real padding.

    Selection retains the previously declared top-four contract, not a claim of
    a released MCA training sampler. Caller must explicitly accept this profile.
    """
    from .session_nsd import select_speakers
    corpus = Path(corpus)
    summary = json.loads((corpus/'summary.json').read_text())
    rows = read_jsonl(corpus/'mixtures.jsonl')
    if summary['status'] != 'complete_native_feature_corpus' or len(rows)!=summary['expected_mixtures']:
        raise ValueError('Refusing an incomplete corpus')
    if digest(corpus/'mixtures.jsonl')!=summary['manifest_sha256']:
        raise ValueError('Corpus manifest changed')
    if bank.ndim!=2 or bank.shape[1]!=100 or len(bank)<4 or not np.isfinite(bank).all():
        raise ValueError('Real verified 100-dimensional padding i-vector bank required')
    seen = set()
    for row in rows:
        i = row['mixture_id']
        if i in seen or row['status']!='completed':raise ValueError('Duplicate/failed corpus member')
        seen.add(i)
        folder = corpus/f'{i:05d}'
        if digest(folder/'features.npz')!=row['features_sha256']:
            raise ValueError('Feature file does not match receipt')
        meta = json.loads((folder/'metadata.json').read_text())
        with np.load(folder/'features.npz') as f:
            for start in validate_features(f,meta):
                rng = np.random.default_rng(np.random.SeedSequence([seed,i,start]))
                pseudo = f['initial_activity'][:,start:start+800].copy()
                selected = select_speakers(pseudo)
                chosen = rng.choice(len(bank),4-len(selected),replace=False)
                y = np.concatenate([pseudo[selected],np.zeros((len(chosen),800),np.float32)])
                initial = y.copy();initial[:,pseudo.sum(0)>=2]=0
                batch = dict(fbank=f['fbank'][start:start+800].T.copy(),
                    ivectors=np.concatenate([f['ivectors'][selected],bank[chosen]]).astype(np.float32),
                    initial_activity=initial,labels=y)
                yield f'{i}:{start}',batch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='results/metrics/mca_adaptation_synthesis')
    p.add_argument('--output',default='results/metrics/mca_adaptation_features')
    p.add_argument('--split',choices=['dev','test'],required=True)
    p.add_argument('--recording-indices',nargs='+',type=int)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.workers<1:raise ValueError('Positive worker count required')
    dirs=sorted(p.parent for p in (Path(a.source)/a.split).glob('*/summary.json'))
    if a.recording_indices is not None:dirs=[d for d in dirs if int(d.name) in a.recording_indices]
    if not dirs:raise ValueError('No synthesis recordings selected')
    out=Path(a.output)/a.split;out.mkdir(parents=True,exist_ok=True)
    begin=time.perf_counter();results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as executor:
        futures={executor.submit(prepare_recording,str(d),str(out/d.name),a.resume):d for d in dirs}
        for future in as_completed(futures):
            d=futures[future]
            try:result=future.result()
            except Exception as exc:result=dict(source_recording=str(d),status='interrupted',error=str(exc))
            results.append(result)
            (out/'batch_progress.json').write_text(json.dumps(results,indent=2))
    result=dict(split=a.split,recordings=len(dirs),workers=a.workers,wall_seconds=time.perf_counter()-begin,
        completed_recordings=sum(r['status']=='complete_native_feature_corpus' for r in results),results=results,
        full_paper_training_complete=False,scope=SCOPE)
    (out/'batch_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)
    if result['completed_recordings']!=len(dirs):raise SystemExit(2)


if __name__=='__main__':main()
