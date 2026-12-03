"""Project the two annotation sources onto speaker/time before any inference."""
import gzip
import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import numpy as np
from lhotse import CutSet, MonoCut, SupervisionSegment

out = Path(__file__).resolve().parent
base = out.parents[2]
art = base / '.artifacts'
manifest = art/'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset.jsonl.gz'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def store(name, data):
    (out/name).write_text(json.dumps(data, indent=2)+'\n')

assert sha(manifest) == '402ff9728eb38260dbd4f17e0c0d38045ede50744a0d58b518eff9cc9a4e1226'
with gzip.open(manifest) as stream:
    cut = next(c for c in map(json.loads,stream) if c['id']=='sdm_MTG_32069_sc_plaza_0-61')
safe_keys = ('id','recording_id','channel','start','duration','speaker')
cut['supervisions'] = [dict({k:s[k] for k in safe_keys},text='') for s in cut['supervisions']]
cut.pop('type')
native = MonoCut.from_dict(cut).truncate(offset=6,duration=14,preserve_id=True, keep_excessive_supervisions=False)
assert len(native.supervisions)==7 and native.num_samples==224000
wav = Path(native.recording.sources[0].source)
roster = json.loads((base/'evidence/inputs/dixtral-eval-roster.json').read_bytes())
assert sha(wav)==roster['meetings']['MTG_32069']['sc_plaza_0']['audio_file_sha256']
gt = wav.parents[1]/'gt_transcription.json'
lo,hi = 96000,320000
turns = []
words = defaultdict(list)
fallback = 0
for turn in json.loads(gt.read_bytes()):
    s = turn['speaker_id']
    a,b = (round(16000*turn[k]) for k in ('start_time','end_time'))
    if a>=hi or b<=lo:
        continue
    assert lo<=a<b<=hi
    turns.append((s,a,b))
    intervals = [(round(16000*w[1]),round(16000*w[2])) for w in turn['word_timing']]
    fallback += int(not intervals)
    for x,y in intervals or [(a,b)]:
        x,y=max(x,lo),min(y,hi)
        if x<y:
            words[s].append((x,y))
union = []
for s, intervals in sorted(words.items()):
    merged=[]
    for x,y in sorted(intervals):
        if merged and x<=merged[-1][1]:
            merged[-1][1]=max(merged[-1][1],y)
        else:
            merged.append([x,y])
    union.extend((s,x,y) for x,y in merged)
def rebuild(rows):
    sups=[SupervisionSegment(id=f'interval-{i}',recording_id=native.recording_id,
                             channel=native.channel,text='',start=(a-lo)/16000,duration=(b-a)/16000,speaker=s)
          for i,(s,a,b) in enumerate(rows)]
    return replace(native,supervisions=sups)
assert len(turns)==7 and set(words)=={s.speaker for s in native.supervisions}
pcm=native.load_audio()
for name,item in [('native',native),('turn',rebuild(turns[::-1])),('word',rebuild(union))]:
    assert np.array_equal(pcm,item.load_audio())
    CutSet.from_cuts([item]).to_file(out/f'{name}.jsonl.gz')
store('input.json',dict(manifest=str(manifest),manifest_sha256=sha(manifest),wav=str(wav),wav_sha256=sha(wav),
                        gt_time_source=str(gt),gt_sha256=sha(gt),crop_pcm_float32_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
                        crop_samples=[lo,hi],turns=turns,union=union,empty_timing_fallback=fallback,
                        manifest_hashes={k:sha(out/f'{k}.jsonl.gz') for k in ('native','turn','word')}))
