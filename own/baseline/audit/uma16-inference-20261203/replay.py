"""Replay part of a completed RECOVER-16 recording through the research adapter on CPU."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

BASE = Path(__file__).resolve().parents[2]
EPISODE = BASE.parents[1] / 'uma16-data-gen/data/N01_2026-11-25/episodes/A1'
GEOMETRY = BASE / 'research_baseline/inference/uma16_spread8.json'
OUT = BASE / '.artifacts/outputs/uma16-inference-20261203'
RATE = 16000


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    qc = json.loads((EPISODE / 'qc.json').read_bytes())
    source = EPISODE / 'uma16-01.wv'
    eight = list(map(str, json.loads(GEOMETRY.read_bytes())['uma16_channels']))
    slot = next(s for s in qc['slots'] if s['slot'] == 'S08')
    target = (90 - slot['start']['az']) % 360
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='attempt-', dir=OUT))
    summary = dict(episode=str(EPISODE), input=str(source), input_sha256=digest(source),
                   content_start_frame=qc['content_start_frame'], rate=RATE, geometry_sha256=digest(GEOMETRY),
                   spatex_slot=slot['slot'], spatex_cue_degrees=target, results={})
    order = [('community', 'community', []), ('diarizen', 'diarizen', []), ('diarizen-v2', 'diarizen-v2', []),
             ('lseend', 'lseend', []), ('nemotron', 'nemotron', ['--latency','0.32']),
             ('phasecoder-raw', 'phasecoder', ['--gain','raw']), ('phasecoder-causal','phasecoder',['--gain','causal']),
             ('spatex', 'spatex', ['--azimuth',str(target)])]
    for name, model, options in order:
        duration = 2 if model == 'spatex' else 16
        audio = work / f'uma16-{duration}s.wav'
        if not audio.exists():
            start = qc['content_start_frame']
            subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-i',source,'-af',
                            f'atrim=start_sample={start}:end_sample={start+duration*RATE}',
                            '-c:a','pcm_s32le',audio],check=True)
        suffix = {'phasecoder':'.csv','spatex':'.wav'}.get(model,'.rttm')
        result = work / (name + suffix)
        channels = eight if model in ('phasecoder','spatex') else ['7']
        args = [sys.executable, '-B', '-m','research_baseline.inference', model, str(audio), str(result),
                '--uma16-channels', *channels, *options]
        if model in ('phasecoder','spatex'):
            args += ['--geometry',str(GEOMETRY)]
        rss = work / (name + '.resources')
        started = time.monotonic()
        with (work / (name+'.log')).open('wb') as log:
            ret = subprocess.run(['/usr/bin/time','-f','%M','-o',rss,*args], env=env, cwd=BASE,
                                 stdout=log,stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - started
        row = dict(exit_code=ret.returncode, audio_seconds=duration, elapsed_s=elapsed, cold_rtf=elapsed/duration,
                   peak_rss_kib=int(rss.read_text().splitlines()[-1]), command=args,
                   input_sha256=digest(audio))
        if ret.returncode == 0:
            row['output_sha256'] = digest(result)
            if suffix == '.csv':
                with result.open() as stream:
                    frames = list(csv.DictReader(stream))
                row.update(frames=len(frames), emitted=sum(bool(r['azimuth_deg']) for r in frames))
            if suffix == '.rttm':
                row['turns'] = len(result.read_text().splitlines())
            if suffix == '.wav':
                row['stream'] = json.loads(subprocess.check_output(['ffprobe','-v','error','-of','json','-show_entries',
                    'stream=channels,sample_rate,duration_ts',result]))['streams'][0]
        print(name,ret.returncode,round(elapsed,2),flush=True)
        summary['results'][name] = row
        (work/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(work,flush=True)
    if any(r['exit_code'] for r in summary['results'].values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
