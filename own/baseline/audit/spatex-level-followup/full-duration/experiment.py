"""Execute the frozen CPU-only source-level intervention on archived direction-control IDs."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

START = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for number in range(1, 10000):
    ATTEMPT = HERE / f'attempt-{number:03d}'
    try:
        ATTEMPT.mkdir()
        break
    except FileExistsError:
        continue
else:
    raise RuntimeError('No free attempt directory')
cache = tempfile.TemporaryDirectory(dir=ATTEMPT)
os.environ.update(MPLCONFIGDIR=cache.name, TMPDIR=cache.name, XDG_CACHE_HOME=cache.name)
sys.path.insert(0, str(ROOT/'tools/spatex_fixed4_compat'))
import direction_controls as dc
import torch
import numpy as np

CROPS = (0, 5, 10, 15)
LENGTH = 16000
HOLD3 = 'c18e62c504d5da135723252628f594b44c6f3147cec6a642a68a26da27934222'


def read(path):
    return json.loads(path.read_bytes())


def save(name, value):
    path = ATTEMPT/name
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=1, allow_nan=False)+'\n')
    temp.replace(path)


def digest(x):
    return dc.sha(x.detach().contiguous().numpy().tobytes())


def identity(ds, index):
    # Replay only the native generator's leading identity draws on a separate RNG.
    rng, _, _ = ds._rng_for_index(index)
    target = rng.choice(ds.speaker_ids)
    speakers = [target, *rng.sample([s for s in ds.speaker_ids if s!=target], 2)]
    target_utt, enrollment = rng.sample(ds.speaker_utts[target], 2)
    return dict(speaker_ids=speakers, source_utterances=[str(target_utt), *[str(rng.choice(ds.speaker_utts[s])) for s in speakers[1:]]],
                enrollment_utterance=str(enrollment))


def prepare(cfg, receipt):
    train = dc.LibriSpeechTSEDataset(**cfg['train_data'], random_seed=230, return_source_components=True)
    test = dc.LibriSpeechTSEDataset(**cfg['test_data'], random_seed=20261203, return_source_components=True)
    assert set(train.speaker_ids).isdisjoint(test.speaker_ids)
    test.set_epoch(0)
    group = receipt['sets']['unseen']
    assert group['subsets']==['test-clean'] and group['base_seed']==20261203
    full = dc.make_scenes(test)
    assert [s[-1] for s in full]==group['scenes'] and len(full)==16
    prior = read(HERE.parent/'attempt-001/roster.json')
    assert dc.sha((HERE.parent/'attempt-001/roster.json').read_bytes()) == '517ac9cc900dd1ba42da49dbeb4c030b7d6bc8a19bfaf9874fdeca5da8acd896'
    manifest, selected = [], []
    for i,(mixed,refs,mask,xyz,enroll,cues,info) in enumerate(full):
        assert mixed.shape==(1,4,16000) and refs.shape==(3,4,16000)
        assert digest((refs[0]+refs[1])+refs[2])==info['mixture_sha256']==digest(mixed)
        row = dict(**info, **identity(test,i), full_image_sha256=[digest(r) for r in refs],
                   enrollment_sha256=digest(enroll), cue_sha256=[digest(c) for c in cues],
                   mask_sha256=digest(mask), mic_xyz_sha256=digest(xyz))
        manifest.append(row)
        archived = prior['rows'][i]
        assert all(archived[k]==v for k,v in row.items())
        row['prior_crop'] = i in CROPS
        originals = refs.contiguous()
        p0,p1 = originals[:2,0].double().square().mean(-1).tolist()
        assert min(p0,p1)>0
        np.save(ATTEMPT/f'scene-{i:02d}-images.npy', originals.numpy(), allow_pickle=False)
        np.save(ATTEMPT/f'scene-{i:02d}-mixture.npy', mixed.numpy(), allow_pickle=False)
        arms = {}
        for arm,db in [('original',None),('sham',None),('low',-9),('high',9)]:
            gain = 1.0 if db is None else math.sqrt(p0/p1)*10**(db/20)
            images = originals.clone()
            images[1] = originals[1]*gain
            mx = mixed.contiguous() if arm=='original' else ((images[0]+images[1])+images[2])[None]
            p = images[:,0].double().square().mean(-1).tolist()
            observed = 10*math.log10(p[1]/p[0])
            if db is not None:
                assert abs(observed-db)<1e-5
            meta = dict(gain=gain,power_mic0=p,power1_minus_0_db=observed,mixture=digest(mx),
                        references=[digest(r) for r in images],mix_si_snr=dc.scores(mx,images))
            arms[arm] = mx,images,meta
        assert arms['original'][2]==arms['sham'][2]
        assert len({entry[2]['mixture'] for entry in arms.values()})==3
        assert all(arm[2]['references'][j]==digest(originals[j]) for arm in arms.values() for j in (0,2))
        row.update(samples=LENGTH,arms={k:v[2] for k,v in arms.items()})
        selected.append((i,arms,cues,mask,xyz))
    save('roster.json',dict(train_speakers=len(train.speaker_ids),test_speakers=len(test.speaker_ids),
                            overlap=0, rows=manifest))
    return selected


def run():
    cg = Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::',1)[1].lstrip('/')
    assert int((cg/'memory.max').read_text())==4608*1024**2 and int((cg/'memory.swap.max').read_text())==0
    assert Path.cwd()==ROOT and os.sched_getaffinity(0)=={8,9} and os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261203)
    cfgpath=dc.RUN/'run/config.json'
    refpath=ROOT/'evidence/inputs/spatex-fixed4-direction-controls.json'
    assert dc.sha(refpath.read_bytes())=='914d6037873fd40512614437406cac1c38b5f262237204ad4e256c3e93942249'
    receipt=read(refpath)
    assert dc.sha(Path(dc.__file__).read_bytes())==receipt['script_sha256']
    assert dc.sha(cfgpath.read_bytes())==receipt['config_sha256'] and dc.pyroomacoustics.constants.get('num_threads')==2
    commit=subprocess.check_output(['git','-C',dc.TREE,'rev-parse','HEAD'],text=True).strip()
    assert commit==receipt['official_revision']
    subprocess.run(['git','-C',dc.TREE,'diff','--quiet','HEAD','--','src/training','src/helpers'],check=True)
    cfg=read(cfgpath)
    assert cfg['model_params']['cue_mode']=='doa_only'
    release=receipt['release']
    hold=read(ROOT/'evidence/inputs/spatex-fixed4-hold3-20261203.json')
    assert release['epoch']==85 and (hold['passes'],hold['optimizer_steps'])==(355,2840)
    manifest=dict(device='cpu',torch=str(torch.__version__), torchaudio=str(dc.torchaudio.__version__),
                  pyroomacoustics=dc.pyroomacoustics.__version__,commit=commit,config_sha256=receipt['config_sha256'],
                  design_sha256=dc.sha((HERE/'PREREG.md').read_bytes()), runner_sha256=dc.sha(Path(__file__).read_bytes()),
                  checkpoints={'85.pt':release['sha256'],'hold3':HOLD3},
                  cgroup=str(cg),cpu_max=(cg/'cpu.max').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)),
                  memory_max_bytes=int((cg/'memory.max').read_text()),swap_max_bytes=0,threads=2,
                  direction_control_sha256=dc.sha(refpath.read_bytes()), enrollment_argument=None)
    save('run.json',manifest)
    scenes=prepare(cfg,receipt)
    assert len(scenes)==16
    print(f'Verified 16 full mixtures and reconstructions; using all 16 complete scenes, elapsed {time.monotonic()-START:.1f}s',flush=True)
    completed=0
    with (ATTEMPT/'scores.jsonl').open('x',buffering=1) as f, torch.inference_mode():
        for name,path in [('85.pt',dc.TREE/release['checkpoint']),('hold3',dc.RUN/'gates/gate3_state.pt')]:
            model,passes=dc.load_model(path,manifest['checkpoints'][name],cfg['model_params'])
            assert name!='hold3' or passes==355
            for i,arms,cues,mask,xyz in scenes:
                originals={}
                for arm,(mix,images,meta) in arms.items():
                    for j in (0,1):
                        start=time.monotonic()
                        wave=model(mix,gt=None,enrollment=None,azim_vec=cues[j],mic_mask=mask,mic_xyz=xyz)
                        assert wave.shape==mix.shape and wave.dtype==torch.float32 and torch.isfinite(wave).all()
                        np.save(ATTEMPT/f'{name}-{i:02d}-{arm}-cue{j}.npy', wave.numpy(), allow_pickle=False)
                        scores=dc.scores(wave,images)
                        h=digest(wave)
                        if arm=='original':
                            originals[j]=h
                        if arm=='sham':
                            assert originals[j]==h
                        row=dict(scene=i,prior_crop=i in CROPS,arm=arm,model=name,cue=j,elapsed_seconds=time.monotonic()-start,
                                 output_sha256=h,mixture_sha256=digest(mix),reference_sha256=[digest(r) for r in images],
                                 cue_sha256=digest(cues[j]),si_snr=scores,
                                 si_snri=[s-b for s,b in zip(scores,meta['mix_si_snr'])])
                        assert row['mixture_sha256']==meta['mixture'] and row['reference_sha256']==meta['references']
                        print(json.dumps(row,allow_nan=False),file=f)
                        completed+=1
                print(f'{name} scene {i}: {completed}/256 forwards, {time.monotonic()-START:.1f}s',flush=True)
            del model
    assert completed==256 and not torch.cuda.is_initialized()
    save('resources.json',dict(completed=completed,elapsed_seconds=time.monotonic()-START,
                               peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               cgroup_peak_bytes=int((cg/'memory.peak').read_text()),
                               memory_events=(cg/'memory.events').read_text(),cuda_initialized=torch.cuda.is_initialized()))
    print(ATTEMPT,flush=True)


if __name__=='__main__':
    run()
