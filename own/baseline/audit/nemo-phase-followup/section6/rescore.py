"""Read saved outputs on CPU. Reconstruct recording DER, official counts and cache-to-RTTM identity."""
import csv
import gzip
import hashlib
import inspect
import json
import math
import os
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf
from nemo.collections.asr.modules.sortformer_modules import SortformerModules
from nemo.collections.asr.metrics.der import _count_speakers_in_manifest_region as count
from nemo.collections.asr.parts.utils.diarization_utils import convert_pred_mat_to_segments
from nemo.collections.asr.parts.utils.sortformer_utils import get_prediction_cache_metadata, load_prediction_tensors
from nemo.collections.asr.parts.utils.speaker_utils import audio_rttm_map
from nemo.collections.asr.parts.utils.transcribe_utils import read_and_maybe_sort_manifest

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
ART = (BASE / '.artifacts').resolve()
sys.path.insert(0, str(HERE.parent / 'clean-repeat'))
from analyse import measure
from study import sha, dump, load
from nemotron import card, segments, FIELDS, TOL


def ordered(run):
    manifest = str(run / 'audio.jsonl')
    mapping = audio_rttm_map(manifest)
    ids = [Path(r['audio_filepath']).stem for r in read_and_maybe_sort_manifest(manifest, try_sort=True)]
    assert len(mapping) == len(ids) == len(set(ids))
    return {uid: mapping[uid] for uid in ids}


def replay(run, mapping, predictions):
    results = {}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        hyps, refs, _ = convert_pred_mat_to_segments(mapping, None, predictions, 1, True, tmp)
        for (uid, row), (hid, hyp), (rid, ref), pred in zip(mapping.items(), hyps, refs, predictions, strict=True):
            assert uid == hid == rid
            path = run / 'rttm' / (uid + '.rttm')
            assert (Path(tmp) / path.name).read_bytes() == path.read_bytes(), path
            r, _ = measure(row, path)
            nr, nh = count(ref, row), count(hyp, row)
            assert (nr, nh) == (r['ref_speakers'], r['hyp_speakers'])
            assert row['offset'] == 0
            valid = pred[0, :math.ceil(row['duration'] * 100)]
            peaks = valid.amax(dim=0)
            assert int((peaks > 0.5).sum()) == nh
            weakest = (peaks.masked_fill(peaks <= .5, torch.inf)).argmin().item() if nh else None
            # Earliest point at which the cumulative distinct output labels exceed the *final* reference count.
            # This avoids naming a particular slot as the erroneous speaker.
            first = {}
            for start, _, speaker in segments(path, row['offset'], row['offset'] + row['duration']):
                first[speaker] = min(start, first.get(speaker, start))
            assert len(first) == nh
            over_at = sorted(first.values())[nr] if nh > nr else None
            results[uid] = dict(**r, first_excess_count_s=over_at, ref_sha256=sha(Path(row['rttm_filepath'])),
                                audio=os.path.relpath(Path(row['audio_filepath']).resolve(), ART),
                                offset=row['offset'], duration=row['duration'],
                                weakest_active_slot=weakest, weakest_peak=float(peaks[weakest]) if nh else None,
                                weakest_active_frames=int((valid[:, weakest] > .5).sum()) if nh else 0,
                                strongest_inactive_peak=float(peaks[peaks <= .5].max()) if nh < len(peaks) else None)
    return results


def metrics(rows, saved):
    ref = sum(v['reference_s'] for v in rows.values())
    errors = [v['hyp_speakers'] - v['ref_speakers'] for v in rows.values()]
    hist = Counter(errors)
    n = len(rows)
    out = dict(recordings=n, hits=hist[0], absolute_error_sum=sum(map(abs, errors)),
               signed_count_error_histogram=dict(sorted(hist.items())),
               SCA_percent=100*hist[0]/n, speaker_count_MAE=sum(map(abs, errors))/n)
    for key, field in [('DER','error'), ('miss','miss'), ('false_alarm','false_alarm'), ('confusion','confusion')]:
        out[key+'_percent'] = 100*sum(v[field+'_s'] for v in rows.values())/ref
    for key in FIELDS + ('miss_percent', 'false_alarm_percent', 'confusion_percent'):
        assert math.isclose(out[key], saved[key], abs_tol=1e-7, rel_tol=0), (key, out[key], saved[key])
    return out


def inspect_cpu():
    status = load(HERE.parent / 'full-meeting-cpu/status.json')
    assert status['state'] == 'complete'
    root = HERE.parent / 'full-meeting-cpu' / status['attempt']
    previous = load(root / 'comparison.json')
    a, b = (root / k for k in ('official', 'lean'))
    assert sha(a/'posterior.npy') == sha(b/'posterior.npy')
    assert (a/'audio.jsonl').read_bytes() == (b/'audio.jsonl').read_bytes()
    n, end, fifo, populated, compressed = 0, 0, None, None, None
    with gzip.open(a/'steps.jsonl.gz', 'rt') as left, gzip.open(b/'steps.jsonl.gz', 'rt') as right:
        for i,(x,y) in enumerate(zip(left,right,strict=True)):
            s = json.loads(x)
            assert s == json.loads(y) and s['step'] == i
            assert s['posterior'][0] == end < s['posterior'][1]
            end = s['posterior'][1]
            cache = s['cache']
            if fifo is None and cache['fifo'][0][1]: fifo = i
            if populated is None and cache['spkcache'][0][1]: populated = i
            if compressed is None and cache['spkcache_compressed']: compressed = i
            n += 1
    assert (n,end)==(10709,257000)
    records = {}
    for side in (a,b):
        record = load(side/'result.json')
        assert record['frontend_calls']['featurizer_forward_'+side.name] == 1
        assert record['outcome']=='complete' and not record['cuda_initialized']
        assert record['features']==load(a/'result.json')['features']
        for file, h in previous['arm_evidence'][side.name].items():
            assert sha(side/file)==h
        pred = np.load(side/'posterior.npy', allow_pickle=False)
        assert pred.shape==(1,end,8) and hashlib.sha256(memoryview(pred).cast('B')).hexdigest()==record['posterior'][2]
        mapping = ordered(side)
        row, = mapping.values()
        assert sha(Path(row['rttm_filepath'])) == record['sha256']['ref']
        assert sha(Path(row['audio_filepath'])) == record['sha256']['wav']
        rows = replay(side, mapping, [torch.from_numpy(pred)])
        score = metrics(rows, dict(record['score'], speaker_count_MAE=0))
        records[side.name] = dict(score=score, recording=rows['TS3003c'], posterior_sha256=record['posterior'][2],
                                 trace_sha256=sha(side/'steps.jsonl.gz'), features=record['features'])
    return dict(arms=records,steps_equal=n,frames=end,first_fifo=fifo,first_speaker_cache=populated,
                first_compression=compressed, result_path=str(root.relative_to(BASE)))


@torch.inference_mode()
def compression_schedule(settings, cfg):
    # Exercise the actual synchronous state update with constant tensors. Compression timing
    # depends on frame counts. These synthetic values are never used for diarization scoring.
    options = {k:v for k,v in cfg.sortformer_modules.items() if k != '_target_'}
    for key in ('chunk_len','chunk_left_context','chunk_right_context','spkcache_len','fifo_len','spkcache_update_period'):
        options[key] = settings[key]
    module = SortformerModules(**options).eval()
    state = module.init_streaming_state(batch_size=1, device=torch.device('cpu'))
    chunk = torch.zeros(1,module.chunk_len + module.chunk_right_context,module.fc_d_model)
    for i in range(1000):
        length = state.spkcache.shape[1] + state.fifo.shape[1] + chunk.shape[1]
        preds = torch.full((1,length,module.n_spk),0.1)
        state, emitted = module.streaming_update(state,chunk,preds,lc=0,rc=module.chunk_right_context)
        assert emitted.shape[1] == module.chunk_len
        if state.spkcache_compressed:
            return dict(first_compression_step=i, next_step_start_s=(i+1)*module.chunk_len*cfg.encoder.subsampling_factor/100)
    raise ValueError("The registered synchronous update did not reach cache compression")


def cache_for(run, model, mapping):
    flags = dict(v.split('=',1) for v in load(run/'command.json')[2:])
    settings = {k:int(flags[k]) for k in ('chunk_len','chunk_left_context','chunk_right_context','fifo_len',
                                           'spkcache_len','spkcache_update_period')}
    cfg = SimpleNamespace(model_path=flags['model_path'], dataset_manifest=flags['dataset_manifest'],
                          precision='bf16', presort_manifest=True, async_streaming=False, async_pad_to_max=False,
                          async_desync_updates=False, output_subsampling_factor=model._cfg.output_subsampling_factor,
                          **settings)
    assert Path(cfg.dataset_manifest).samefile(run/'audio.jsonl') and flags['precision']==cfg.precision
    expected = get_prediction_cache_metadata(cfg,model,mapping)
    path = run/'predictions.pt'
    return load_prediction_tensors(str(path),expected), dict(manifest_sha256=sha(run/'audio.jsonl'),
            cache_sha256=sha(path), command_sha256=sha(run/'command.json'), metadata=expected)


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ckpt = ART/'models/nemotron/Nemotron-3-Diarization.nemo'
    with tarfile.open(ckpt) as f:
        cfg = OmegaConf.create(f.extractfile('model_config.yaml').read().decode())
    model = SimpleNamespace(_cfg=cfg, sortformer_modules=cfg.sortformer_modules, streaming_mode=cfg.streaming_mode)
    checks = dict(ts3003c=inspect_cpu(), checkpoint_sha256=sha(ckpt), counting_source_sha256=sha(Path(inspect.getfile(count))),
                  cache_source_sha256=sha(Path(inspect.getfile(load_prediction_tensors))),
                  state_update_source_sha256=sha(Path(inspect.getfile(SortformerModules))), conditions={})
    all_rows=[]
    conditions = load(BASE/'evidence/inputs/nemotron-paperfaithful-20261202.json')['conditions']
    for c in conditions:
        ch,lat=c['channel'],c['latency']
        target=card(ch,lat)
        # Select by the preregistered two-stack metric rule before opening per-recording artifacts.
        if not all(abs(c[s]['metrics'][FIELDS[0]]-target[0])<=TOL[0] for s in 'AB'): continue
        if all(abs(c[s]['metrics'][FIELDS[1]]-target[1])<=TOL[1] for s in 'AB'): continue
        key=ch+'/'+lat
        print(key,flush=True)
        runs, by_side = {}, {}
        for side in 'AB':
            run=BASE/c[side]['run']
            mapping=ordered(run)
            predictions, receipt=cache_for(run,model,mapping)
            rows=replay(run,mapping,predictions)
            del predictions
            score=metrics(rows,load(run/'score.json'))
            assert abs(score[FIELDS[0]]-target[0])<=TOL[0]
            schedule=compression_schedule(receipt['metadata'],cfg)
            if lat=='0.32':
                assert schedule['first_compression_step']==checks['ts3003c']['first_compression']
            excess=[r['first_excess_count_s'] for r in rows.values() if r['first_excess_count_s'] is not None]
            schedule['excess_before_compressed_state_used']=sum(t<schedule['next_step_start_s'] for t in excess)
            schedule['excess_at_or_after']=len(excess)-schedule['excess_before_compressed_state_used']
            runs[side]=dict(run=c[side]['run'],cache_timing=schedule,**score,**receipt)
            by_side[side]=rows
            all_rows.extend(dict(condition=key,side=side,**r) for r in rows.values())
        a,b=by_side.values()
        assert a.keys()==b.keys()
        for uid in a:
            assert all(a[uid][k]==b[uid][k] for k in ('ref_sha256','audio','offset','duration','ref_speakers'))
        changes={uid:[a[uid]['ref_speakers'],a[uid]['hyp_speakers'],b[uid]['hyp_speakers']]
                 for uid in a if a[uid]['hyp_speakers']!=b[uid]['hyp_speakers']}
        n=len(a)
        target_hits,= [i for i in range(n+1) if abs(100*i/n-target[1])<.00501]
        checks['conditions'][key]=result=dict(target=target,target_hits=target_hits,
             target_absolute_error_sum=round(target[2]*n),runs=runs,changed_counts_ref_A_B=changes,
             only_A_correct=[u for u in changes if a[u]['count_correct']],
             only_B_correct=[u for u in changes if b[u]['count_correct']])
        if ch=='nsf-mhm':
            pairs=defaultdict(list)
            for u in a: pairs[a[u]['audio']].append(u)
            assert len(pairs)==80 and all(len(p)==2 for p in pairs.values())
            result['same_ref_and_hyp_counts_per_audio_pair']={s:sum(
                (rows[x]['ref_speakers'],rows[x]['hyp_speakers'])==(rows[y]['ref_speakers'],rows[y]['hyp_speakers'])
                for x,y in pairs.values()) for s,rows in by_side.items()}
    assert len(checks['conditions'])==7 and len(all_rows)==1680 and not torch.cuda.is_initialized()
    with (HERE/'recordings.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    dump(HERE/'rescore.json',dict(**checks,recordings_csv_sha256=sha(HERE/'recordings.csv')))
    print('Verified',len(all_rows),'recording-arm scores and two full TS3003c exports.',flush=True)


if __name__=='__main__':
    main()
