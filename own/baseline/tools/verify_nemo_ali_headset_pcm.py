"""Compare the AliMeeting near benchmark waveforms to the publisher's individual headset PCM."""
from contextlib import ExitStack
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
corpus = root/'data/alimeeting'
origin = json.loads((corpus/'manifest.json').read_text())
originals = {Path(r['file']).name:r for r in origin['files'] if r['channels']==1}
meetings = json.loads((root/'data/nemotron-eval/ali-mhm.json').read_text())
assert len(originals)==60 and len(meetings)==20


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def tail_activity(path, start_frame, stop_frame):
    seconds = Decimal(0)
    start, stop = Decimal(start_frame)/16000, Decimal(stop_frame)/16000
    for line in path.read_text().splitlines():
        fields = line.split()
        begin = Decimal(fields[3])
        seconds += max(Decimal(0), min(stop,begin+Decimal(fields[4])) - max(start,begin))
    return float(seconds)


verified = set()
rows = []
for record in meetings:
    uid = record['session']
    mix = Path(record['file'])
    gold = Path(record['ref'])
    names = [v['source'] for v in record['headsets']]
    assert len(names)==len(set(names)) and set(names).isdisjoint(verified)
    assert digest(mix)==record['sha256'] and digest(gold)==record['reference_sha256']
    hashes = [hashlib.sha256() for n in names]
    error = 0
    with ExitStack() as opened:
        inputs = [opened.enter_context(sf.SoundFile(corpus/originals[n]['file'])) for n in names]
        output = opened.enter_context(sf.SoundFile(mix))
        assert all(s.samplerate==16000 and s.channels==1 and s.subtype=='PCM_16' for s in inputs)
        lengths = [s.frames for s in inputs]
        assert output.frames==max(lengths)==record['frames'] and output.samplerate==16000
        assert output.channels==1 and output.subtype=='PCM_24'
        for start in range(0,output.frames,65536):
            frames = min(65536,output.frames-start)
            total = np.zeros(frames,dtype=np.int64)
            for source,sha in zip(inputs,hashes):
                pcm = source.read(frames,dtype='int16')
                sha.update(pcm.astype('<i2',copy=False).tobytes())
                total[:len(pcm)] += pcm
            output_24 = output.read(frames,dtype='int32').astype(np.int64) >> 8
            # Each PCM16 count corresponds to 256 PCM24 counts.
            difference = np.abs(output_24*len(inputs)-256*total)
            error = max(error,int(difference.max()))
    assert all(x.hexdigest()==originals[n]['pcm_sha256'] for n,x in zip(names,hashes))
    assert error<=len(names)
    shortest,longest = min(lengths),max(lengths)
    assert longest-shortest == record['tail_zero_pad_samples']
    hypotheses = {}
    for latency in ('30.4','1.04','0.64','0.32'):
        run = root/'outputs'/f'nemo-ali-near-{latency}'
        if (run/'score.json').is_file():
            rttm = run/'rttm'/(uid+'.rttm')
            hypotheses[latency] = dict(tail_speaker_seconds=tail_activity(rttm,shortest,longest),sha256=digest(rttm))
    rows.append(dict(uid=uid, headsets=dict(zip(names,lengths)), frames=longest, padded_span_frames=longest-shortest,
                     headset_pcm_sha256={n:s.hexdigest() for n,s in zip(names,hashes)}, mix_sha256=record['sha256'],
                     max_error_pcm24_lsb=error/len(names), forced_reference_sha256=record['reference_sha256'],
                     forced_reference_tail_speaker_seconds=tail_activity(gold,shortest,longest), hypotheses=hypotheses))
    verified.update(names)
    print(uid,len(rows),flush=True)
assert verified==set(originals)
report = dict(archive_sha256=origin['archive_sha256'], meetings=len(rows), headsets=len(verified),
              frames=sum(r['frames'] for r in rows), unequal_length_meetings=sum(r['padded_span_frames']>0 for r in rows),
              summed_padded_span_frames=sum(r['padded_span_frames'] for r in rows),
              max_error_pcm24_lsb=max(r['max_error_pcm24_lsb'] for r in rows),
              forced_reference_tail_speaker_seconds=sum(r['forced_reference_tail_speaker_seconds'] for r in rows),rows=rows)
(base/'evidence/inputs/nemo-ali-headset-pcm.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='rows'},flush=True)
