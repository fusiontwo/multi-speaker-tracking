"""Compare the pinned official and lean Nemotron pathways on first-cohort CPU inputs."""
import argparse
import gc
import hashlib
import json
import os
import random
import resource
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
ART = BASE / '.artifacts'
CHECKPOINT = ART / 'models/nemotron/Nemotron-3-Diarization.nemo'
CHANNELS = ('sdm', 'ali-far', 'ihm', 'ali-near')
SEED = 1741
RATE = 16000
COUNTERS = ('featurizer_forward_official', 'featurizer_forward_lean', 'lean_stft', 'lean_power_sum', 'process_signal')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', choices=('window', 'full', 'posterior'))
parser.add_argument('channel', choices=CHANNELS)
parser.add_argument('--indices', nargs='+', type=int)
parser.add_argument('--results', type=Path, default=HERE/'results')
args = parser.parse_args()
results = args.results.resolve()
results.mkdir(parents=True,exist_ok=True)
work = tempfile.TemporaryDirectory()
os.chdir(work.name)
for key in ('XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','HF_HOME','TORCH_HOME','NEMO_CACHE_DIR','TMPDIR'):
    os.environ[key] = str(Path(work.name) / key)
    Path(os.environ[key]).mkdir()
tempfile.tempdir = os.environ['TMPDIR']

import numpy as np
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
assert os.sched_getaffinity(0) == {8,9}
assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not torch.cuda.is_available()
cgroup = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
assert int((cgroup/'memory.max').read_text()) <= 4608 * 2**20
sys.path.insert(0, str(BASE/'tools'))
import nemotron_lean_frontend as lean
from nemo.collections.asr.parts.preprocessing.features import WaveformFeaturizer
from nemo.collections.asr.models import SortformerEncLabelModel

def digest_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def digest(t):
    # Band-wise blocks cap transient copies, including transposed complex STFT views.
    h = hashlib.sha256()
    blocks = (t,) if t.is_contiguous() else t.split(8, dim=0)
    for block in blocks:
        h.update(memoryview(block.detach().contiguous().view(torch.uint8).numpy()).cast('B'))
    return h.hexdigest()

def record(t, ids):
    return dict(shape=list(t.shape), dtype=str(t.dtype), rows={uid:digest(x) for uid,x in zip(ids,t,strict=True)})

def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

def phases(model, audio, lengths, ids, window):
    posterior = args.mode=='posterior'
    output_key = 'returned_fp32' if posterior else 'mel_bf16'
    expected_input = record(audio, ids)
    runs = {}
    for name in ('official', 'lean'):
        reset_seed()
        fz = model.preprocessor.featurizer
        observed = {}
        def observe_stft(fn):
            def wrapped(*a, **kw):
                out = fn(*a, **kw)
                observed['complex_stft'] = record(out,ids)
                return out
            return wrapped
        def observe_mel(module, inputs, out):
            mel, lens = out
            assert mel.dtype == torch.float32 and mel.device.type == 'cpu'
            observed['mel_fp32'] = record(mel, ids)
        def observe_features(module, inputs, out):
            features, lens = out
            assert features.dtype == model.dtype and features.device.type == 'cpu'
            observed[output_key] = record(features, ids)
            observed['valid_'+output_key] = {u:digest(x[:,:n]) for u,x,n in zip(ids,features,lens.tolist(),strict=True)}
            observed['feature_lengths'] = lens.tolist()

        is_lean = name=='lean'
        lean.use_featurizer(fz, lean=is_lean)
        fn = lean.lean_process_signal if is_lean else lean.OFFICIAL_PROCESS_SIGNAL
        before = {k:lean.SPY[k] for k in COUNTERS}
        t0 = time.monotonic()
        with ExitStack() as stack:
            stack.enter_context(patch.object(model, 'process_signal', fn.__get__(model)))
            if window:
                owner,key = (lean,'_lean_stft') if is_lean else (fz,'stft')
                stack.enter_context(patch.object(owner,key,observe_stft(getattr(owner,key))))
            stack.callback(fz.register_forward_hook(observe_mel).remove)
            stack.callback(model.preprocessor.register_forward_hook(observe_features).remove)
            with torch.inference_mode(), torch.autocast('cpu', dtype=model.dtype):
                if posterior:
                    values = model.forward(audio_signal=audio, audio_signal_length=lengths)
                    assert torch.isfinite(values).all()
                    observed['posteriors'] = record(values, ids)
                    observed['target_row_peak_by_speaker'] = values[0].amax(dim=0).tolist()
                    if name=='official':
                        target_posteriors = values[0].float().clone()
                    del values
                else:
                    features, output_lengths = model.process_signal(audio_signal=audio, audio_signal_length=lengths)
                    assert observed['feature_lengths'] == output_lengths.tolist()
                    assert observed[output_key] == record(features,ids)
                    del features
        assert expected_input == record(audio, ids)
        counts = {k:lean.SPY[k]-v for k,v in before.items()}
        assert counts == dict(zip(COUNTERS, (0,1,1,1,1) if is_lean else (1,0,0,0,0)))
        runs[name] = dict(observed=observed,calls=counts,seconds=time.monotonic()-t0)
    left,right=(r['observed'] for r in runs.values())
    result = dict(input=expected_input,runs=runs,equals={k:left[k]==right[k] for k in left})
    if posterior:
        result['_target'] = target_posteriors
    return result

def main():
    reset_seed()
    dtype = torch.float32 if args.mode=='posterior' else torch.bfloat16
    model = SortformerEncLabelModel.restore_from(str(CHECKPOINT.resolve()), map_location=torch.device('cpu')).to(dtype).eval()
    model.max_batch_dur = 36000.
    model.async_streaming = model.async_pad_to_max = model.sortformer_modules.async_desync_updates = False
    for k,v in dict(chunk_len=340,chunk_right_context=40,chunk_left_context=0,spkcache_len=264,
                    spkcache_update_period=300,fifo_len=40).items():
        setattr(model.sortformer_modules,k,v)
    model.output_subsampling_factor=1
    model._check_streaming_parameters()
    assert model.streaming_mode and not model.preprocessor.featurizer.training
    loader = WaveformFeaturizer(sample_rate=RATE)
    ch = args.channel
    source = ART/'outputs'/f'nemo-official-cu13-{ch}-30.4'/'audio.jsonl'
    items = {Path(r['audio_filepath']).stem:r for r in map(json.loads,source.read_text().splitlines())}
    trace = BASE/'evidence/inputs'/f'nemotron-full-batch-features-nemo-official-cu13-{ch}-30.4-cu12.json'
    batch = json.loads(trace.read_text())['managed']['result']['batches'][0]
    lo,hi = batch['sub_batches_card'][0]
    assert lo==0 and hi==(12 if ch in ('sdm','ihm') else 17)
    ids = batch['recording_ids'][:hi]
    lens = batch['sample_lengths'][:hi]
    assert ids==sorted(items,key=lambda u:-items[u]['duration'])[:hi]
    padded = batch['padded_samples']
    window = args.mode!='full'
    width = 204800 if window else padded
    # One common, hop-aligned interior interval crosses the shortest member's endpoint.
    offset = ((min(lens) - 96000)//160)*160 if window else 0
    if not window:
        # Instantiate the same sorted Lhotse dataset as the official CLI.
        # Indexing one item avoids materializing the multi-GiB outer collation.
        from nemo.collections.asr.parts.utils.transcribe_utils import read_and_maybe_sort_manifest
        from omegaconf import OmegaConf
        ordered = read_and_maybe_sort_manifest(str(source),try_sort=True)
        assert [Path(r['audio_filepath']).stem for r in ordered][:hi] == ids
        manifest = Path(work.name) / 'sorted.jsonl'
        manifest.write_text(''.join(json.dumps(r)+'\n' for r in ordered))
        cfg = OmegaConf.create(OmegaConf.to_container(model._cfg.test_ds,resolve=True))
        cfg.manifest_filepath = str(manifest)
        OmegaConf.set_struct(cfg,False)
        cfg.use_lhotse = True
        cfg.use_bucketing = False
        cfg.batch_duration = 100000
        cfg.drop_last = False
        cfg.num_workers = 0
        cfg.num_spks = -1
        cfg.pin_memory = False
        model.setup_test_data(test_data_config=cfg)
        from lhotse import CutSet
        dataset = model._test_dl.dataset
        cuts = list(next(iter(model._test_dl.sampler)))
        cut_ids = [Path(c.recording.sources[0].source).stem for c in cuts]
        assert cut_ids == batch['recording_ids'], cut_ids
        window_record = json.loads((results/f'{ch}-window-cohort.json').read_text())
        if ch=='sdm' and args.indices and 0 not in args.indices:
            # Validate the pilot's already-computed input without repeating inference.
            raw,lens0,*_ = dataset[CutSet.from_cuts([cuts[0]])]
            pilot = json.loads((results/'sdm-full-00.json').read_text())
            assert lens0.tolist()==pilot['sample_lengths'] and record(raw,[ids[0]])==pilot['positive']['input']
            begin=window_record['offset_samples']
            crop=raw[0,begin:begin+window_record['padded_samples']]
            assert digest(crop)==window_record['positive']['input']['rows'][ids[0]]
            print('Verified full pilot and crop against official Lhotse PCM',flush=True)
            del raw,crop
    rows = [list(range(hi))] if window else [[i] for i in (args.indices or range(hi))]
    for indices in rows:
        names = [ids[i] for i in indices]
        current = [min(width,lens[i]-offset) for i in indices]
        assert all(n>0 for n in current)
        lengths = torch.tensor(current)
        audio = torch.zeros(len(indices),width,dtype=torch.float32)
        for j,(idx,uid,n) in enumerate(zip(indices,names,current,strict=True)):
            item = items[uid]
            assert item['offset']==0
            # NeMo's real decoder floors duration * rate. nextafter avoids losing
            # a sample to binary seconds conversion for an explicit crop.
            dur = np.nextafter(n/RATE,np.inf) if window else item['duration']
            if window:
                wave = loader.process(item['audio_filepath'],offset=float(np.nextafter(offset/RATE,np.inf)),duration=dur)
            else:
                waves, returned_lengths, *_ = dataset[CutSet.from_cuts([cuts[idx]])]
                wave = waves[0]
                assert returned_lengths.tolist()==[n], (uid,returned_lengths,n)
                del waves
                start = window_record['offset_samples']
                excerpt = torch.zeros(window_record['padded_samples'])
                sub = wave[start:start+len(excerpt)]
                excerpt[:len(sub)].copy_(sub)
                assert digest(excerpt)==window_record['positive']['input']['rows'][uid]
                del sub, excerpt
            assert wave.shape==(n,), (uid,wave.shape,n)
            audio[j,:n].copy_(wave)
            del wave
        result = dict(mode=args.mode,channel=ch,indices=indices,recordings=names,first_cohort_size=hi,
                      full_card_padded_samples=padded,offset_samples=offset,padded_samples=width,
                      sample_lengths=current,original_lengths=[lens[i] for i in indices],source_window_validated_against_dataset=not window,torch=torch.__version__,
                      seed=SEED,configured_dither=model.preprocessor.featurizer.dither,effective_eval_dither=0,
                      checkpoint_sha256=cksha,patch_sha256=lean.SPY['patch_sha256'],manifest_sha256=digest_file(source),
                      cohort_trace_sha256=digest_file(trace),cpu_affinity=sorted(os.sched_getaffinity(0)),
                      memory_limit=int((cgroup/'memory.max').read_text()),positive=phases(model,audio,lengths,names,window))
        if window:
            # Perturb only one real row. Both paths consume the very same negative-control tensor.
            g=torch.Generator().manual_seed(SEED+1)
            noise=(torch.randint(2,(8192,),generator=g)-torch.randint(2,(8192,),generator=g)).float()/32768
            audio[0,32000:40192]+=noise
            result['perturbation']=dict(row=names[0],offset_in_window_samples=32000,samples=8192,
                                        changed_samples=int(noise.count_nonzero()),seed=SEED+1)
            neg=result['negative']=phases(model,audio,lengths,names,window)
            pos=result['positive']
            changed={}
            if args.mode=='posterior':
                original = json.loads((results/f'{ch}-window-cohort.json').read_text())
                assert pos['input']==original['positive']['input'] and neg['input']==original['negative']['input']
                clean, noisy = (branch.pop('_target') for branch in (pos,neg))
                delta = (clean-noisy).abs()
                loc = np.unravel_index(int(delta.argmax()),tuple(delta.shape))
                result['target_row_posterior_delta'] = dict(changed=int(delta.count_nonzero()),total=delta.numel(),
                    max_abs=float(delta.max()),frame=int(loc[0]),slot=int(loc[1]),clean=float(clean[loc]),perturbed=float(noisy[loc]))
            stages = ('complex_stft','mel_fp32','returned_fp32','posteriors') if args.mode=='posterior' else ('complex_stft','mel_fp32','mel_bf16')
            for k in stages:
                a,b=(branch['runs']['official']['observed'][k]['rows'] for branch in (pos,neg))
                changed[k]=[u for u in names if a[u]!=b[u]]
            result['changed_rows_negative_vs_clean']=changed
        result['rss_peak_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        result['cgroup_peak_bytes']=int((cgroup/'memory.peak').read_text())
        assert not torch.cuda.is_initialized()
        key='cohort' if window else str(indices[0]).zfill(2)
        out=results/f'{ch}-{args.mode}-{key}.json'
        with out.open('x') as f:
            json.dump(result,f,indent=1)
            f.write('\n')
        print(ch,args.mode,key,result['positive']['equals'],'rss MiB',result['rss_peak_bytes']//2**20,flush=True)
        del audio,result
        gc.collect()

if __name__=='__main__':
    cksha=digest_file(CHECKPOINT)
    lock = json.loads((BASE/'locks/hub.json').read_text())['nemotron']['files'][CHECKPOINT.name]
    assert cksha == lock['sha256']
    main()
