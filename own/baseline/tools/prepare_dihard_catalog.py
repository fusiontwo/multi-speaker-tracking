"""Verify the public LDC DIHARD recording, RTTM and speech mask against the published evaluation roster."""
from decimal import Decimal
import hashlib
import json

import soundfile as sf

from fetch_reference_assets import BASE, ROOT, fetch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        assert 0 <= start < end
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


data = ROOT / 'data/dihard-catalog'
for name, asset in json.loads((BASE/'locks/dihard-catalog.json').read_text()).items():
    fetch(data/name, asset['url'], asset['sha256'])

sample = data/'desc/addenda/LDC2022S14'
audio, ref, labels = (sample.with_suffix(ext) for ext in ('.flac', '.rttm', '.lab'))
info = sf.info(audio)
assert (info.samplerate, info.channels, info.subtype) == (16000, 1, 'PCM_16')
turns = [row.split() for row in ref.read_text().splitlines()]
uid, = {r[1] for r in turns}
assert uid == 'DH_EVAL_0002' and all(r[0]=='SPEAKER' and r[2]=='1' for r in turns)
intervals = [(Decimal(r[3]),Decimal(r[3])+Decimal(r[4])) for r in turns]
speech = []
for line in labels.read_text().splitlines():
    start, end, label = line.split()
    assert label == 'speech'
    speech.append([Decimal(start), Decimal(end)])
assert merged(intervals) == speech and speech[-1][1] <= Decimal(info.frames)/info.samplerate
speaker_time = sum(end-start for start,end in intervals)
scorefile = data/'DIHARD.SpeakerDiarization.Benchmark.test.eval'
scores = {v[0]:v[1:] for row in scorefile.read_text().splitlines() if (v:=row.split()) and v[0].startswith('DH_EVAL_')}
assert set(scores) == {f'DH_EVAL_{i:04}' for i in range(1,260)}
assert abs(Decimal(scores[uid][1])-speaker_time) <= Decimal('0.005')
folder = ROOT/'data/diarization-benchmarks/dihard3-sample'
folder.mkdir(parents=True, exist_ok=True)
(folder/'rttm').write_bytes(ref.read_bytes())
row = dict(uid=uid, file=str(audio), ref=str(ref), sha256=sha(audio), reference_sha256=sha(ref),
           frames=info.frames, session=uid)
(folder/'manifest.json').write_text(json.dumps([row],indent=2)+'\n')
protocol = dict(catalog='LDC2022S14',recording=uid,frames=info.frames,sample_rate=info.samplerate,
                seconds=info.duration,reference_turns=len(turns),speakers=len({r[7] for r in turns}),
                speech_regions=len(speech),speech_seconds=float(sum(b-a for a,b in speech)),
                speaker_seconds=float(speaker_time),speech_mask_matches_union_of_rttm=True,
                catalog_audio_sha256=sha(audio),catalog_rttm_sha256=sha(ref),catalog_sad_sha256=sha(labels),
                published_eval_roster=sorted(scores),previous_model_reference_seconds=float(scores[uid][1]),
                previous_model_score_report_sha256=sha(scorefile),official_uem_available=False)
(BASE/'evidence/inputs/dihard-public-recording.json').write_text(json.dumps(protocol,indent=2)+'\n')
print(uid, info.frames, len(scores), speaker_time)
