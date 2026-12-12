import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import soundfile as sf

D = Path(__file__).resolve().parent
run = json.loads((D.parent / 'metrics.json').read_bytes())
work = Path(run['artifact_directory'])
episode = Path(run['episode'])
prog = json.loads((episode.parents[2] / 'programs/Bmr031/program.json').read_bytes())
assert prog['sha256'] == json.loads((episode/'episode.json').read_bytes())['program_sha256']
assert run['content_start_frame'] == json.loads((episode/'qc.json').read_bytes())['content_start_frame']
audio, rate = sf.read(work/'uma16-16s.wav')
assert rate == 16000 and audio.shape == (256000,16)
seg = [(a,b,p['id'],lex) for p in prog['participants'] for a,b,lex in p['segments_s'] if a < 16]
frames = []
for n in range(160):
    a,b = n/10,(n+1)/10
    touched = [(t,u,s,lex) for t,u,s,lex in seg if t<b and a<u]
    if all(lex and t<=a and b<=u for t,u,s,lex in touched):
        rms = float(np.sqrt(np.mean(audio[n*1600:(n+1)*1600,7]**2)))
        frames.append((n,{s for _,_,s,_ in touched},rms))
threshold = float(np.quantile([r for _,s,r in frames if len(s)==1],.25))
def score(path):
    turns = [line.split() for line in path.read_text().splitlines() if line.strip()]
    hyps = [{t[7] for t in turns if float(t[3]) <= (n+.5)/10 < float(t[3])+float(t[4])} for n,_,_ in frames]
    refs = [s for _,s,_ in frames]
    labels = sorted(set.union(set(),*refs))
    predicted = sorted(set.union(set(),*hyps))
    common = np.array([[sum(a in r and b in h for r,h in zip(refs,hyps)) for b in predicted] for a in labels])
    rows,cols = linear_sum_assignment(-common)
    mapping = {predicted[j]:labels[i] for i,j in zip(rows,cols)}
    result = {}
    for title,select in [('silence',lambda s,r:not s),('single',lambda s,r:len(s)==1),
                         ('quiet_single',lambda s,r:len(s)==1 and r<=threshold),('overlap',lambda s,r:len(s)>1)]:
        pairs = [(s,h) for (_,s,r),h in zip(frames,hyps) if select(s,r)]
        result[title] = dict(bins=len(pairs), empty_hyp=sum(not h for s,h in pairs),
                             false_speech_bins=sum(not s and bool(h) for s,h in pairs),
                             reference_speaker_bins=sum(len(s) for s,h in pairs),
                             undercount_speaker_bins=sum(max(0,len(s)-len(h)) for s,h in pairs),
                             correctly_attributed=sum(len(s & {mapping.get(k) for k in h}) for s,h in pairs))
    return dict(strata=result, rttm_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),mapping=mapping)
out = {}
for name in ('community','diarizen-v2','lseend','nemotron'):
    p = work/(name+'.rttm')
    assert hashlib.sha256(p.read_bytes()).hexdigest() == run['results'][name]['output_sha256']
    out[name] = {str(ch):score(folder/(name+'.rttm')) for ch,folder in ((7,work),(15,D))}
print(json.dumps(dict(eligible=len(frames), single_rms_quartile=threshold,models=out),indent=2))
