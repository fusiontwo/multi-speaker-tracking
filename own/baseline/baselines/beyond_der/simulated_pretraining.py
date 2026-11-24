"""Render reference-labelled 1–8 speaker pretraining scenes with the cited EEND simulator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

import numpy as np
import soundfile as sf
import webrtcvad

from evaluation.io import digest, write_jsonl

ROOT=Path('data_external/beyond_der_simulation').resolve()
UP=Path('vendor/eend_simulation').resolve()
SP=Path('data_external/spatialnet_original').resolve()
RATE=16000
BETAS=(2,2,5,9,34,54,47,50)


def clipped_silence(intervals, rng):
    """Map sample times across shared pauses. Speaker durations and overlaps are invariant."""
    merged=[]
    for a,b in sorted(intervals):
        if a<0 or b<=a:raise ValueError('Invalid source activity interval')
        if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    cuts=[]
    end=0
    for a,b in merged:
        if a-end>5*RATE:
            keep=int(rng.integers(RATE,5*RATE+1))
            cuts.append((end+keep,a))
        end=b
    def clock(t):
        return t-sum(max(0,min(t,b)-a) for a,b in cuts)
    return cuts,clock


def write_scp(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(f'{k} {v}\n' for k,v in rows))


def prepare():
    rir_zip=ROOT/'sim_rir_16k.zip'
    if not rir_zip.exists():
        from evaluation.http_range_stream import RangeStream
        url='https://www.openslr.org/resources/26/sim_rir_16k.zip'
        tmp=rir_zip.with_suffix('.checked_partial')
        with RangeStream(url,connections=8,chunk_bytes=2**20) as response,tmp.open('wb') as f:
            if response.length!=178818025:raise ValueError('Unexpected original archive header')
            while part:=response.read(2**20):f.write(part)
        if tmp.stat().st_size!=178818025:raise ValueError('Unexpected SLR26 package length')
        tmp.replace(rir_zip)
    with zipfile.ZipFile(rir_zip) as z:
        paths=sorted(p for p in z.namelist() if p.endswith('.wav'))
        if z.testzip() is not None:raise ValueError('Corrupt original RIR package')
    write_scp(ROOT/'rir/wav.scp',[(str(i),p) for i,p in enumerate(paths)])
    archive=UP/'egs/mini_librispeech/v1/musan_bgnoise.tar.gz'
    with tarfile.open(archive) as f:
        noises=[]
        for m in f:
            if m.isfile() and Path(m.name).parent==Path('data/local/musan_bgnoise') and m.name.endswith('.wav'):
                p=ROOT/'noise'/Path(m.name).name
                p.parent.mkdir(exist_ok=True)
                raw=f.extractfile(m).read()
                p.write_bytes(raw);noises.append((p.stem,p))
    write_scp(ROOT/'noise/wav.scp',sorted(noises))
    source=json.loads((SP/'librispeech_inventory.json').read_text())
    groups={};files={}
    for row in source['rows']:
        uid=row['id'];spk=str(row['speaker_id'])
        groups.setdefault(spk,[]).append(uid)
        files[uid]=SP/'LibriSpeech'/row['subset']/spk/str(row['chapter_id'])/(uid+'.flac')
    write_scp(ROOT/'speech/wav.scp',[(uid,uid) for uid in sorted(files)])
    write_scp(ROOT/'speech/spk2utt',[(s,' '.join(sorted(ids))) for s,ids in sorted(groups.items())])
    return files,source,dict(utterances=len(files),speakers=len(groups),RIRs=len(paths),noises=len(noises),
        rir_source_sha256=digest(rir_zip),noise_package_sha256=digest(archive),
        simulator_commit=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip())


def vad_extent(pcm,sr,uid):
    if pcm.ndim!=1 or sr!=RATE:raise ValueError('Unexpected original source PCM')
    model=webrtcvad.Vad(2)
    blocks=pcm[:len(pcm)//160*160].reshape(-1,160)
    active=[i for i,v in enumerate(blocks) if model.is_speech(v.astype('<i2',copy=False).tobytes(),RATE)]
    if not active:raise ValueError(f'No activity in selected original {uid}')
    return active[0]*160,(active[-1]+1)*160


def render(n,replica,read_speech,environment,out):
    stem=f'k{n}_r{replica:06d}'
    folder=out/stem;folder.mkdir(exist_ok=True)
    receipt=folder/'complete.json'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        files = {'wav_sha256': stem+'.wav', 'segments_sha256': 'segments',
                 'source_segments_sha256': 'source_segments.jsonl', 'render_plan_sha256': 'render.scp'}
        if (old['protocol_sha256'] != digest(out/'protocol.json')
                or any(digest(folder/name) != old[key] for key, name in files.items())):
            raise ValueError('Conflicting original simulation')
        return old
    seed=2026+100000*(n-1)+replica
    args=[sys.executable,str(UP/'eend/bin/random_mixture.py'),'--n_speakers',str(n),'--n_mixtures','1','--sil_scale',str(BETAS[n-1]),
          '--speech_rvb_probability','0.5','--random_seed',str(seed),str(ROOT/'speech'),str(ROOT/'noise'),str(ROOT/'rir')]
    line=subprocess.check_output(args,env=environment,text=True)
    proposal=json.loads(line.split(None,1)[1])
    (folder/'author_random_plan.json').write_text(json.dumps(proposal,indent=2))
    proposal['recid']=stem
    per_speaker=[];all_turns=[]
    # The original sampler selects utterance identities before fetching any audio.
    utterances = sorted({uid for speaker in proposal['speakers'] for uid in speaker['utts']})
    with ThreadPoolExecutor(3) as pool:
        sources = dict(zip(utterances, pool.map(read_speech, utterances)))
    with zipfile.ZipFile(ROOT/'sim_rir_16k.zip') as z:
        for s in proposal['speakers']:
            if s['rir']:
                member=s['rir'];rir=ROOT/'selected_rirs'/member
                rir.parent.mkdir(parents=True,exist_ok=True);rir.write_bytes(z.read(member))
                s['rir']=str(rir)
            pos=0;turns=[];render_inputs=[]
            for gap,uid in zip(s['intervals'],s['utts']):
                raw = sources[uid]
                original,sr=sf.read(io.BytesIO(raw),dtype='int16')
                a,b=vad_extent(original,sr,uid)
                start=pos+int(gap*RATE);end=start+b-a;pos=end
                # Kaldi receives a native PCM WAV. Check every decoded file against the original FLAC samples.
                decoded=ROOT/'selected_pcm'/(uid+'.wav')
                decoded.parent.mkdir(exist_ok=True)
                if not decoded.exists():sf.write(decoded,original,sr,subtype='PCM_16')
                check,rate=sf.read(decoded,dtype='int16')
                if sr!=rate or not np.array_equal(check,original):raise ValueError('FLAC transport altered source samples')
                render_inputs.append([str(decoded),a/RATE,b/RATE])
                t=dict(speaker=s['spkid'],uid=uid,sha256=hashlib.sha256(raw).hexdigest(),dry_start=a,dry_end=b,start=start,end=end)
                turns.append(t);all_turns.append(t)
            s['utts']=render_inputs;per_speaker.append(turns)
    cuts,map_time=clipped_silence([(t['start'],t['end']) for t in all_turns],np.random.default_rng(seed))
    for s,turns in zip(proposal['speakers'],per_speaker):
        last=0;gaps=[]
        for t in turns:
            a,b=map_time(t['start']),map_time(t['end'])
            if b-a!=t['dry_end']-t['dry_start']:raise ValueError('Silence compression changed speaker duration')
            # The upstream renderer converts gap seconds to int(gap*fs). A quarter-sample offset avoids binary boundary rounding.
            gaps.append((a-last+.25)/RATE);last=b
            t.update(render_start=a,render_end=b)
        s['intervals']=gaps
    plan=folder/'render.scp';plan.write_text(stem+' '+json.dumps(proposal)+'\n')
    cmd=[sys.executable,str(UP/'eend/bin/make_mixture.py'),'--rate',str(RATE),str(plan),str(folder),str(folder)]
    with (folder/'render.log').open('w') as log:subprocess.run(cmd,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
    wav=folder/(stem+'.wav');info=sf.info(wav)
    times=sorted((r['speaker'],r['render_start'],r['render_end']) for r in all_turns)
    parsed=[]
    spk=dict(v.split() for v in (folder/'utt2spk').read_text().splitlines())
    for x in (folder/'segments').read_text().splitlines():
        uid,scene,a,b=x.split()
        parsed.append((spk[uid],round(float(a)*RATE),round(float(b)*RATE)))
    if (sorted(parsed)!=times or info.frames!=max(t[2] for t in times) or info.samplerate!=RATE or info.channels!=1):
        raise ValueError('Unmodified simulator speech boundaries do not agree with sample-accurate plan')
    write_jsonl(folder/'source_segments.jsonl',all_turns)
    result=dict(scene=stem,seed=seed,speakers=n,beta=BETAS[n-1],turns=len(times),samples=info.frames,
        original_duration_before_shared_silence_compression=max(t['end'] for t in all_turns)/RATE,
        duration=info.duration,shared_silence_cuts=cuts,protocol_sha256=digest(out/'protocol.json'),wav_sha256=digest(wav),
        render_plan_sha256=digest(plan),segments_sha256=digest(folder/'segments'),source_segments_sha256=digest(folder/'source_segments.jsonl'))
    receipt.write_text(json.dumps(result,indent=2)+'\n')
    print(stem,len(times),'source turns,',info.duration,'seconds',flush=True)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenes-per-count',type=int,default=1)
    parser.add_argument('--output',type=Path,default=Path('results/metrics/beyond_der_simulation_audit'))
    a=parser.parse_args()
    if not 1<=a.scenes_per_count<=100000:raise ValueError('1 to 100,000 scenes per roster size supported')
    ROOT.mkdir(exist_ok=True,parents=True)
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lockfile=(ROOT/'preparation.lock').open('a')
    fcntl.flock(lockfile,fcntl.LOCK_EX)
    files,inventory,assets=prepare()
    fcntl.flock(lockfile,fcntl.LOCK_UN)
    run_lock=(out/'simulation.lock').open('a')
    fcntl.flock(run_lock,fcntl.LOCK_EX)
    sox=Path('.runtime/eend_sox/usr').resolve()
    env=dict(os.environ,PATH=os.pathsep.join([str(Path('.kaldi/bin').resolve()),str(sox/'bin'),os.environ['PATH']]),
             LTDL_LIBRARY_PATH=str(sox/'lib/x86_64-linux-gnu/sox')+os.pathsep+os.environ.get('LTDL_LIBRARY_PATH',''),
             LD_LIBRARY_PATH=str(sox/'lib/x86_64-linux-gnu')+os.pathsep+os.environ.get('LD_LIBRARY_PATH',''),
             PYTHONPATH=str(UP)+os.pathsep+os.environ.get('PYTHONPATH',''),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    tool_versions=dict(sox=subprocess.check_output(['sox','--version'],env=env,text=True).strip(),kaldi_wav_reverberate=digest('.kaldi/bin/wav-reverberate'))
    spec=dict(seed=2026,tool_versions=tool_versions,betas=BETAS,scenes_per_count=a.scenes_per_count,assets=assets,origin='https://github.com/hitachi-speech/EEND',
        source_sha256=digest(__file__),upstream_sources={s:digest(UP/s) for s in ['eend/bin/random_mixture.py','eend/bin/make_mixture.py','eend/kaldi_data.py']},
        sources='Verified LibriSpeech train-clean-100 and train-clean-360. Native 16 kHz SLR26 RIRs and original EEND MUSAN background release. train-other-500 excluded from this registered source-pool transfer.',
        choices='Native trimmed utterance between first and last WebRTC mode2 10ms speech decisions. Internal pauses retain original utterance labels. Original example RIR probability 0.5, original 10–20 utterances and 5/10/15/20 dB. Trim shared pauses over five seconds to uniform integer-sample lengths of 1–5s before reverberant speech/noise assembly. Seeds and upstream defaults are reconstruction choices.',
        role='Mixture generation and source-labelled diagnostics. A completed synthesis study is not a completed pretrained backbone.')
    lock=out/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=json.loads(json.dumps(spec)):raise ValueError('Changed simulation procedure')
    lock.write_text(json.dumps(spec,indent=2)+'\n')
    from baselines.spatialnet.verified_source import VerifiedSpeech, original_hashes
    rows = inventory['rows']
    indices = {row['id']: i for i,row in enumerate(rows)}
    hashes = original_hashes()
    transport = VerifiedSpeech(rows, inventory['repository'], inventory['revision'], hashes)
    def read_speech(uid):
        local = files[uid]
        if local.is_file():
            raw = local.read_bytes()
            sha, size = hashes[uid]
            if len(raw) != size or hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f'LibriSpeech member differs from its original archive: {uid}')
            return raw
        return transport.fetch(indices[uid])
    scenes=[render(n,i,read_speech,env,out) for i in range(a.scenes_per_count) for n in range(1,9)]
    write_jsonl(out/'scenes.jsonl',scenes)
    (out/'complete.json').write_text(json.dumps(dict(scenes=len(scenes),hours=sum(s['duration'] for s in scenes)/3600,
        source_turns=sum(s['turns'] for s in scenes),protocol_sha256=digest(lock),index_sha256=digest(out/'scenes.jsonl')),indent=2)+'\n')


if __name__=='__main__':main()
