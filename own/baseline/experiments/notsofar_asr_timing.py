"""Measure device and paired-meeting Whisper throughput on a fixed prefix or full roster."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from scripts.serial_experiments import save

ROOT = Path('results/metrics/notsofar_native_whisper/test')
SOURCES = Path('results/metrics/notsofar_challenge_sc_nsd/test')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('meetings', type=int, choices=[10, 80])
    n = parser.parse_args().meetings
    protocol = ROOT/'protocol.json'
    roster = json.loads(protocol.read_text())['roster']
    control = SOURCES/'completion.json'
    inventory = json.loads(control.read_text())['receipts']
    names = sorted({sid for sid,_ in roster})
    groups = {sid for sid in names[:n]}
    if len(names) != 80 or len(roster) != 160 or {s+'/'+d for s,d in roster} != set(inventory):
        raise ValueError('Different physical device roster')
    timings = []
    sources = {}
    total = 0.
    pp = digest(protocol)
    for sid, device in roster:
        key = sid+'/'+device
        meta = SOURCES/key/'complete.json'
        if digest(meta) != inventory[key]:
            raise ValueError('Changed input duration')
        seconds = json.loads(meta.read_text())['source_seconds']
        total += seconds
        if sid not in groups:
            continue
        path = ROOT/key/'complete.json'
        r = json.loads(path.read_text())
        if r['protocol_sha256'] != pp or r['source_seconds'] != seconds or digest(path.parent/'ctm.jsonl') != r['word_sha256']:
            raise ValueError('Timing or original ASR output changed')
        timings.append(dict(meeting=sid,device=device,input_s=seconds,asr_s=r['seconds'],words=r['words'],
                            peak_gpu_bytes=r['peak_cuda_allocated_bytes']))
        sources[key] = digest(path)
    df = pd.DataFrame(timings)
    if len(df)!=2*n or not df.groupby('meeting').size().eq(2).all():
        raise ValueError('Require both arrays in each selected meeting')
    by_meeting = df.groupby('meeting')[['asr_s','input_s']].sum().to_numpy()
    picks = np.random.default_rng(2026).integers(0,n,size=(4000,n))
    reps=by_meeting[picks].sum(axis=1)
    observed, audio=by_meeting.sum(axis=0)
    rate=observed/audio
    limits=np.quantile(reps[:,0]/reps[:,1],[.025,.975])
    remaining=max(0.,total-audio) if n<80 else 0.
    out=ROOT/('timing_'+str(n)+'_meetings')
    out.mkdir(exist_ok=True)
    table=out/'devices.csv'
    df.to_csv(table,index=False)
    save(out/'summary.json',dict(meetings=n, devices=len(df), recognized_words=int(df.words.sum()), observed_s=observed,
            source_s=audio,all_source_s=total,ASR_RTF=rate,RTF_paired_recording_bootstrap_CI95=limits.tolist(),
            remaining_input_s=remaining,projected_remaining_s=rate*remaining,
            conditional_estimate_sensitivity_s=(limits*remaining).tolist(),peak_gpu_bytes=int(df.peak_gpu_bytes.max()),
            receipts=sources,table_sha256=digest(table),protocol_sha256=pp,roster_sha256=digest(control),code_sha256=digest(__file__),
            scope='Frozen original Large-v3, registered 160-device roster. Time is synchronized ASR, including original word alignment. '
                  'Startup, queue waits, DER scoring, target adaptation and separated-stream recognition are excluded. '
                  'Both arrays remain paired in the bootstrap. Sorted prefix representativeness is unknown. '
                  'Remainder sensitivity assumes comparable throughput and is not a prediction interval for future wall time.'))


if __name__=='__main__':
    main()
