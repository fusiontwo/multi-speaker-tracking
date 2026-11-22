"""Verify near-field source identities from the publisher and retrieve original audio for matched cohorts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests
import soundfile as sf
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from evaluation.io import digest
from scripts.acquire_notsofar_simulation_crops import REV
from scripts.serial_experiments import save

DATA = Path('/home/yereum/proj/multi-speaker/own/data/notsofar')
ROOT = Path('data_external/notsofar_close_talk')
COHORTS = ('dev/scores', 'test/scores_first_pair')


def inventory():
    records = [json.loads(line) for line in (DATA/'remote_inventory.jsonl').open()]
    if json.loads((DATA/'remote_inventory_summary.json').read_text())['revision'] != REV:
        raise ValueError('Different local publisher snapshot')
    files = {r['path']: r for r in records}
    sessions = {}
    rows = []
    for annotation in sorted((DATA/'raw/benchmark-datasets').glob('*/*/MTG/*/gt_transcription.json')):
        relative = annotation.relative_to(DATA/'raw')
        split = relative.parts[1].removesuffix('_set')
        source = annotation.read_bytes()
        blob = b'blob ' + str(len(source)).encode() + b'\0' + source
        if hashlib.sha1(blob).hexdigest() != files[str(relative)]['oid']:
            raise ValueError('Transcript differs from pinned publisher Git blob')
        turns = json.loads(source)
        roster = {}
        for turn in turns:
            speaker = turn['speaker_id']
            filename = turn.get('ct_wav_file_name')
            if not filename:
                continue
            published = str(relative.parent/filename)
            record = files[published]
            if speaker in roster and roster[speaker] != published:
                raise ValueError('Speaker changes personal microphone during this meeting')
            roster[speaker] = published
            rows.append(dict(split=split,meeting=relative.parent.name,speaker=speaker,
                start=turn['start_time'],end=turn['end_time'],file=published,lfs_sha256=record['lfs']['oid']))
        if len(set(roster.values())) != len(roster):
            raise ValueError('Ambiguous close-talk speaker identity')
        sessions[(split, relative.parent.name)] = roster
    return files,sessions,pd.DataFrame(rows)


def acquire(record, root=ROOT):
    relative = Path(record['path'])
    out = root/relative
    out.parent.mkdir(exist_ok=True,parents=True)
    sha = record['lfs']['oid']
    if not out.is_file():
        scratch = out.with_suffix('.part')
        with requests.Session() as client:
            client.mount('https://', HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
            with client.get('https://huggingface.co/datasets/microsoft/NOTSOFAR/resolve/'+REV+'/'+str(relative),
                            timeout=(20,90),stream=True) as response, scratch.open('wb') as sink:
                response.raise_for_status()
                for chunk in response.iter_content(512*1024):
                    sink.write(chunk)
        if scratch.stat().st_size != record['size'] or digest(scratch) != sha:
            raise IOError('Incomplete original close-talk waveform')
        scratch.replace(out)
    if digest(out) != sha:
        raise ValueError('Different local close-talk waveform')
    info=sf.info(out)
    if info.channels!=1 or info.samplerate!=16000:
        raise ValueError('Unexpected source format')
    return str(relative),dict(sha256=sha,samples=info.frames,sample_rate=info.samplerate,subtype=info.subtype)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cohorts',action='store_true')
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    files,sessions,turns=inventory()
    table=ROOT/'speaker_turns.csv.gz'
    turns.to_csv(table,index=False,compression={'method':'gzip','mtime':0})
    split_stats={}
    for split,g in turns.groupby('split'):
        published=[r for r in files.values() if '/'+split+'_set/' in r['path'] and '/close_talk/' in r['path']]
        split_stats[split]=dict(meetings=g.meeting.nunique(),named_wearer_meetings=g[['meeting','speaker']].drop_duplicates().shape[0],
            turns=len(g),named_files=g.file.nunique(),all_published_files=len(published),
            published_bytes=sum(r['size'] for r in published))
    save(ROOT/'inventory.json',dict(revision=REV,by_split=split_stats,turns_sha256=digest(table),
        publisher_index_sha256=digest(DATA/'remote_inventory.jsonl'),
        scope='Wearer labels and intervals use the native paired transcription. A close-talk microphone records room bleed. Evaluation microphones serve only as analysis references. Split membership refers to physical recordings, not a speaker-disjoint split.'))
    if not args.cohorts:
        return
    chosen=set()
    for cohort in COHORTS:
        split='dev' if cohort.startswith('dev') else 'eval'
        d=json.loads((Path('results/metrics/notsofar_adapted_separation')/cohort/'summary.json').read_text())
        for recording in d['receipts']:
            chosen.update(sessions[split,recording.split('/')[0]].values())
    with ThreadPoolExecutor(3) as workers:
        actual=dict(workers.map(acquire,(files[p] for p in sorted(chosen))))
    save(ROOT/'matched_audio.json',dict(files=actual,revision=REV,roster_sha256=digest(table),cohorts=COHORTS))
    print(split_stats, len(actual), 'original waveforms',flush=True)


if __name__=='__main__':
    main()
