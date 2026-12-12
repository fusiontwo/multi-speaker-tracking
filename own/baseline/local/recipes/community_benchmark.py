"""Run the pinned upstream Community-1 benchmark and its in-memory DER on verified raw audio."""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

import pandas as pd
import soundfile as sf
import torch
import yaml
from pyannote.audio.__main__ import benchmark, Device, NumSpeakers, Subset
from pyannote.audio.core.task import Problem, Resolution, Specifications
from community_native_trace import trace_native_scores
from community_recovery import archive_interrupted, resume_native

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
COUNTS = dict(sdm=16, ihm=16, alimeeting=20, aishell4=20, msdwild=490, ava=54, ramc=43, voxconverse=232)
COUNTS["dihard3-sample"] = 1


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def inputs(mode, alimeeting_channel=None, ava_excerpts=False):
    data = ROOT / 'data'
    if mode in ('sdm', 'ihm'):
        protocol = ROOT / 'src/pyami'
        rows = [r for r in read(data/'ami/manifest.json') if r['channel'] == mode]
        assert {r['session'] for r in rows} == set((protocol/'lists/test.meetings.txt').read_text().split())
        for r in rows:
            uid = r['session']
            yield uid, data/'ami'/r['file'], r['sha256'], protocol/'only_words/rttms/test'/(uid+'.rttm'), protocol/'uems/test'/(uid+'.uem')
    elif mode == 'voxconverse':
        folder = data / mode
        original = folder/'published-wav/verified.json'
        wavs = {}
        if original.is_file():
            receipt = read(original)
            publisher = BASE/'evidence/inputs/voxconverse-original-pcm.json'
            assert receipt['original_member_checksums_sha256'] == digest(publisher)
            expected = read(publisher)['recordings']
            wavs = {uid:r['original_wav_sha256'] for uid,r in expected.items()}
            assert len(wavs) == receipt['recordings'] == 232 and wavs == receipt['files']
        for r in read(folder/'manifest.json'):
            uid = r['uid']
            ref = folder/'refs'/(uid+'.rttm')
            assert digest(ref) == r['reference_sha256']
            if wavs:
                yield uid, folder/'published-wav'/(uid+'.wav'), wavs[uid], ref, None
            else:
                yield uid, folder/'audio'/(uid+'.flac'), r['lossless_sha256'], ref, None
    elif mode == 'aishell4':
        for r in read(BASE/'locks/aishell4.json')['files']:
            audio = data/mode/r['rfilename']
            if audio.suffix == '.flac':
                yield audio.stem, audio, r['lfs']['sha256'], data/mode/'test/TextGrid'/(audio.stem+'.rttm'), None
    elif mode == 'alimeeting':
        ref = ROOT / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/rttm'
        manifest = read(data/mode/'manifest.json')
        for r in manifest['files']:
            if r['channels'] == 8 and alimeeting_channel is not None:
                # The original eight-channel recording; database.yml selects the channel, as for AISHELL-4.
                audio = data/'alimeeting-far-8ch'/(Path(r['file']).stem+'.wav')
                with sf.SoundFile(audio) as source:
                    assert source.channels == 8 and source.frames == r['frames'] and source.samplerate == 16000 and source.subtype=='PCM_16'
                yield audio.stem, audio, r['original_wav_sha256'], ref, None
            elif r['channels'] == 8:
                audio = data/mode/r['file']
                selected_sha = r.get('selected_pcm_sha256')
                if selected_sha is None:
                    proof = read(BASE/'evidence/inputs/alimeeting-microphone1.json')
                    verified = proof['files'][r['file']]
                    assert proof['archive_sha256']==manifest['archive_sha256'] and proof['channel']==0
                    assert verified['original_wav_sha256']==r['original_wav_sha256'] and verified['multichannel_pcm_sha256']==r['pcm_sha256']
                    selected_sha = verified['selected_pcm_sha256']
                with sf.SoundFile(audio) as source:
                    assert source.channels == 1 and source.frames == r['frames'] and source.samplerate == 16000 and source.subtype=='PCM_16'
                    pcm = hashlib.sha256()
                    for block in source.blocks(blocksize=65536, dtype='int16'):
                        pcm.update(block.astype('<i2', copy=False).tobytes())
                    assert pcm.hexdigest() == selected_sha
                yield audio.stem, audio, digest(audio), ref, None
    else:
        folder = data/'ava-avd/fixed-window' if mode == 'ava' else data/'diarization-benchmarks'/mode
        if mode == 'ava' and ava_excerpts:
            folder = data/'ava-avd/benchmark-excerpts'
        for r in read(folder/'manifest.json'):
            ref = Path(r['ref'])
            assert digest(ref) == r['reference_sha256']
            # The benchmark excerpts are scored on [0, 300] s; nine of them are a few milliseconds longer.
            yield r['uid'], Path(r['file']), r['sha256'], ref, Path(r['uem']) if 'uem' in r else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=COUNTS)
    p.add_argument('output', type=Path)
    p.add_argument('--record-native-details', action=argparse.BooleanOptionalAction, default=None,
                   help='Preserve full-precision scoring intervals and errors for each new raw run (default enabled).')
    p.add_argument('--pilot', action='store_true', help='only the shortest recording of at least 15 seconds')
    p.add_argument('--pilot-uri', help='select a specific recording for a pilot')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--microphone1-wav', action='store_true', help='decode AISHELL channel one into a seekable PCM file')
    p.add_argument('--alimeeting-channel', type=int, choices=range(8),
                   help='zero-based channel of the original eight-channel AliMeeting recordings, passed to the benchmark through '
                        'the database.yml channel key (evidence/inputs/community-benchmark-protocol-first-divergence.json: index 1)')
    p.add_argument('--ava-excerpts', action='store_true',
                   help='AVA-AVD excerpts cut from the original videos by container timestamps (data/ava-avd/benchmark-excerpts, '
                        'evidence/inputs/ava-avd-benchmark-excerpts.json) instead of the sample-index windows')
    p.add_argument('--alimeeting-tier-names', action='store_true',
                   help='use the published Far TextGrid conversion with original speaker names')
    p.add_argument('--run-lock-fd',type=int,help=argparse.SUPPRESS)
    p.add_argument('--resume-interrupted',action='store_true',
                   help='Continue exact same-environment raw results after a stopped AliMeeting or VoxConverse run.')
    args = p.parse_args()
    if args.microphone1_wav and args.mode != 'aishell4':
        p.error('--microphone1-wav requires aishell4')
    if args.alimeeting_tier_names and args.mode != 'alimeeting':
        p.error('--alimeeting-tier-names requires alimeeting')
    if args.alimeeting_channel is not None and args.mode != 'alimeeting':
        p.error('--alimeeting-channel requires alimeeting')
    if args.ava_excerpts and args.mode != 'ava':
        p.error('--ava-excerpts requires ava')
    if args.pilot_uri and not args.pilot:
        p.error('--pilot-uri requires --pilot')
    if args.resume_interrupted and (args.mode not in ('alimeeting','voxconverse') or args.record_native_details is False):
        p.error('Resumption requires AliMeeting or VoxConverse with native traces enabled')
    dest = args.output.resolve()
    lock_path = dest.parent / ('.'+dest.name+'.lock')
    with (lock_path.open('a') if args.run_lock_fd is None else os.fdopen(args.run_lock_fd,'a')) as lock:
        assert os.path.samestat(os.fstat(lock.fileno()), lock_path.stat())
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (dest/'protocol.json').is_file():
            assert read(dest/'protocol.json').get('alimeeting_tier_names',False) == args.alimeeting_tier_names
        if (dest/'score.json').is_file():
            saved = read(dest/'protocol.json')
            assert saved['mode'] == args.mode and saved['pilot'] == args.pilot
            assert saved.get('pilot_uri') == args.pilot_uri
            if args.record_native_details:
                assert saved.get('record_native_details')
            if args.mode == 'aishell4':
                assert saved['audio_channel'] == 0
            if args.mode == 'alimeeting':
                assert saved.get('audio_channel') == args.alimeeting_channel
            if args.mode == 'ava':
                assert saved.get('ava_excerpts', False) == args.ava_excerpts
            return
        if args.record_native_details is None:
            args.record_native_details = True
        if args.resume_interrupted:
            archive_interrupted(dest,args.mode,sys.executable,args.device,args.pilot,args.pilot_uri)
        workspace = tempfile.TemporaryDirectory(prefix='community-mic1-', dir='/dev/shm') if args.microphone1_wav else nullcontext()
        with workspace as tmp:
            run(args, dest, Path(tmp) if tmp else None)


def microphone1(source, target):
    pcm = hashlib.sha256()
    with sf.SoundFile(source) as original, sf.SoundFile(target, 'w', 16000, 1, subtype='PCM_16') as wav:
        assert original.channels == 8 and original.subtype == 'PCM_16' and original.samplerate == 16000
        for block in original.blocks(blocksize=65536, dtype='int16', always_2d=True):
            first = np.ascontiguousarray(block[:, 0], dtype='<i2')
            pcm.update(first.tobytes())
            wav.write(first)
    restored = hashlib.sha256()
    with sf.SoundFile(target) as wav:
        assert wav.channels == 1 and wav.subtype == 'PCM_16' and wav.samplerate == 16000
        for block in wav.blocks(blocksize=65536, dtype='int16'):
            restored.update(block.astype('<i2', copy=False).tobytes())
    assert pcm.digest() == restored.digest()
    return dict(pcm_sha256=pcm.hexdigest(), wav_sha256=digest(target), frames=sf.info(target).frames)


def run(args,dest,scratch):
    dest.mkdir(parents=True, exist_ok=False)
    folder = dest/'protocol'
    (folder/'audio').mkdir(parents=True)
    (folder/'truth').mkdir()
    rows = list(inputs(args.mode, args.alimeeting_channel, args.ava_excerpts))
    assert len(rows) == len({r[0] for r in rows}) == COUNTS[args.mode]
    if args.pilot_uri:
        rows = [r for r in rows if r[0] == args.pilot_uri]
        if len(rows) != 1:
            raise ValueError(f'Unknown recording in {args.mode}: {args.pilot_uri}')
    elif args.pilot:
        rows = [min((r for r in rows if sf.info(r[1]).duration >= 15), key=lambda r: (sf.info(r[1]).duration,r[0]))]
    records, regions = [], []
    for uid, audio, sha, reference, uem in rows:
        assert digest(audio) == sha and reference.is_file()
        if args.microphone1_wav:
            staged = scratch/(uid+'.wav')
            selected = microphone1(audio, staged)
            (folder/'audio'/staged.name).symlink_to(staged)
        else:
            (folder/'audio'/(uid+audio.suffix)).symlink_to(audio)
        # The AliMeeting release stores all recordings in a single RTTM.
        if args.alimeeting_tier_names:
            from alimeeting_tier_reference import write_reference
            write_reference(uid,folder/'truth'/(uid+'.rttm'))
        elif args.mode == 'alimeeting':
            lines = [line for line in reference.read_bytes().splitlines(keepends=True) if line.split()[1].decode() == uid]
            assert lines
            (folder/'truth'/(uid+'.rttm')).write_bytes(b''.join(lines))
        else:
            (folder/'truth'/(uid+'.rttm')).symlink_to(reference)
        if uem is None:
            info = sf.info(audio)
            regions.append(f'{uid} 1 0 {info.frames/info.samplerate:.12f}\n')
        else:
            regions.append(uem.read_text().rstrip()+'\n')
        records.append(dict(uri=uid, source=str(audio), input_sha256=sha,
                            reference_sha256=digest(folder/'truth'/(uid+'.rttm'))))
        if args.mode == 'alimeeting' and args.alimeeting_channel is not None:
            records[-1]['audio_channel'] = args.alimeeting_channel
        if args.mode == 'aishell4':
            records[-1]['audio_channel'] = 0
            if args.microphone1_wav:
                records[-1]['seekable_microphone1'] = selected
    (folder/'test.lst').write_text(''.join(r['uri']+'\n' for r in records))
    (folder/'test.uem').write_text(''.join(regions))
    db = 'Eval'+args.mode
    protocol = f'{db}.SpeakerDiarization.Benchmark'
    registry = folder/'database.yml'
    test = dict(uri='test.lst', annotation='truth/{uri}.rttm', annotated='test.uem')
    if args.mode == 'aishell4':
        test['channel'] = 0  # AISHELL.SpeakerDiarization.Benchmark uses microphone 1.
    if args.mode == 'alimeeting' and args.alimeeting_channel is not None:
        test['channel'] = args.alimeeting_channel  # AliMeeting.SpeakerDiarization.Benchmark reads channel index 1.
    registry.write_text(yaml.safe_dump(dict(Databases={db:str(folder/'audio/{uri}.*')},
        Protocols={db:{'SpeakerDiarization':{'Benchmark':{'test':test}}}}), sort_keys=False))
    # Include the exact source used to score the unrounded Annotation.
    import pyannote.audio.__main__ as release
    module = Path(release.__file__)
    revision = read(BASE/'locks/sources.json')['community']['commit']
    original = subprocess.check_output(['git','-C',str(ROOT/'src/community'),'show',
                                        revision+':src/pyannote/audio/__main__.py'])
    assert module.read_bytes() == original
    config = dict(python=sys.executable, source_commit=revision, benchmark_sha256=digest(module),
                  mode=args.mode, pilot=args.pilot, records=len(records), device=args.device,
                  metric='DiarizationErrorRate', num_speakers='auto', optimize=False,
                  registry_sha256=digest(registry), uem_sha256=digest(folder/'test.uem'))
    if args.alimeeting_tier_names:
        config['alimeeting_tier_names'] = True
    if args.record_native_details:
        config['record_native_details'] = True
    if args.pilot_uri:
        config['pilot_uri'] = args.pilot_uri
    if args.mode == 'aishell4':
        config['audio_channel'] = test['channel']
        config['seekable_microphone1'] = args.microphone1_wav
    if args.mode == 'alimeeting' and args.alimeeting_channel is not None:
        config['audio_channel'] = test['channel']
    if args.ava_excerpts:
        config['ava_excerpts'] = True
    (dest/'command.json').write_text(json.dumps([sys.executable,*sys.argv],indent=2)+'\n')
    (dest/'protocol.json').write_text(json.dumps(config,indent=2)+'\n')
    if fraction := os.environ.get('COMMUNITY_GPU_FRACTION'):
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    kwargs = dict(pipeline=str(ROOT/'models/community'),protocol=protocol,into=dest,subset=Subset.test,
                  device=Device(args.device),registry=registry,num_speakers=NumSpeakers.AUTO,
                  cache=None,optimize=False,progress=False,per_file=True)
    trace = trace_native_scores(release, dest/'native-details') if args.record_native_details else nullcontext()
    resume = (resume_native(release,dest,config,records,BASE/'evidence/inputs/community-frame-recovery.json',
                            ROOT/'models/community') if args.resume_interrupted else nullcontext())
    with torch.serialization.safe_globals([Problem, Resolution, Specifications]), trace, resume:
        benchmark(**kwargs)
    name = protocol+'.test'
    report = pd.read_csv(dest/(name+'.csv'), header=[0,1], index_col=0)
    assert set(report.index) == {r['uri'] for r in records} | {'TOTAL'}
    total = report.loc['TOTAL']
    score = float(total[('diarization error rate','%')])
    for r in records:
        uid = r['uri']
        if args.record_native_details:
            details = dest/'native-details'/(uid+'.json')
            observed = read(details)
            assert observed['uri'] == uid
            for component in ('total','false alarm','missed detection','confusion','correct'):
                # The official CSV orders the component's duration before its percentage.
                seconds = report[component].iloc[:, 0].at[uid]
                assert np.isclose(observed['components'][component], seconds, rtol=1e-12, atol=1e-10)
            r['unrounded_annotation_and_score_sha256'] = digest(details)
        r['output_sha256'] = digest(dest/name/'rttm'/(uid+'.rttm'))
        r['observation_file'] = str(Path(name)/'rttm'/(uid+'.rttm'))
    (dest/'recordings.json').write_text(json.dumps(records,indent=2)+'\n')
    result = dict(DER_percent=score, scorer='DiarizationErrorRate', in_memory=True,
                  source_commit=revision, official_csv=name+'.csv', csv_sha256=digest(dest/(name+'.csv')))
    if (receipt:=dest/'raw-resumption.json').exists():
        resume=read(receipt)
        recovered,current=set(resume['previous_raw']),set(resume['new_raw'])
        assert recovered.isdisjoint(current) and recovered|current=={r['uri'] for r in records}
        result.update(resumed_raw_recordings=len(recovered),new_raw_recordings=len(current),
                      raw_resumption_sha256=digest(receipt))
    pending = dest/'score.json.pending'
    pending.write_text(json.dumps(result,indent=2)+'\n')
    pending.replace(dest/'score.json')
    print(result,flush=True)


if __name__ == '__main__':
    main()
