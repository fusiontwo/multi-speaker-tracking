"""Reconstruct every estimated-RTTM crop from indexed PCM, then run the organizer's scorer."""
import argparse
from collections import Counter
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import sys

import meeteval
import numpy as np
import pandas as pd
import soundfile as sf

from evaluation.io import read_jsonl, digest

sys.path.insert(0, str(Path('vendor/notsofar_challenge').resolve()))
from utils.scoring import df_to_seglst, get_txt_norm, normalize_segment


def check(session, recording):
    sid = session['session']
    base = Path('results/metrics/baseline_qualification/mca_spatial_repair') / sid
    root = base/'rttm_asr'
    streams = json.loads((base/'complete.json').read_text())['streams']
    rec = next(r for r in session['recordings'] if r['recording']==recording)
    tag = sid+'_'+recording
    ref = pd.DataFrame(json.loads(Path(session['utterances'][0]['annotation_source']).read_text()))
    ref['session_id'] = tag
    normalize = partial(normalize_segment, tn=get_txt_norm('chime8'))
    ref = df_to_seglst(ref).map(normalize)
    crops = []
    for line in (root/'estimated.rttm').read_text().splitlines():
        _, name, _, start, duration, _, _, slot, _, _ = line.split()
        assert name == sid
        if int(float(duration)*100)>=20:
            a=int(float(start)*16000)
            crops.append((int(slot), a, a+int(float(duration)*16000)))
    scores = {}
    for side in ('raw','separated'):
        folder=root/side
        files=[rec['audio_paths'][0]] if side=='raw' else [s['file'] for s in streams]
        waves=[sf.read(p,dtype='float32')[0] for p in files]
        for row,(k,a,b) in zip(read_jsonl(folder/'inputs.jsonl'),crops,strict=True):
            assert (row['slot'],row['start_sample'],row['end_sample'],row['speaker']) == (k,a,b,streams[k]['speaker'])
            samples=waves[0 if side=='raw' else k][a:b]
            normed=samples*.99/np.max(np.abs(samples))
            encoded=BytesIO()
            sf.write(encoded,normed,16000,format='WAV',subtype='PCM_16')
            encoded.seek(0)
            expected=sf.read(encoded,dtype='int16')[0]
            signal,sr=sf.read(row['file'],dtype='int16')
            assert sr==16000 and np.array_equal(signal,expected), row['file']
        words=read_jsonl(folder/'words.jsonl')
        result=meeteval.wer.tcpwer(reference=ref,hypothesis=meeteval.io.SegLST(words).map(normalize),collar=5)[tag]
        scores[side]=dict(words=result.length,errors=result.errors,I=result.insertions,D=result.deletions,S=result.substitutions)
    return dict(crops=len(crops),rttm_sha256=digest(root/'estimated.rttm'),**scores)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    ns=p.parse_args()
    cohort=json.loads(Path('results/metrics/paper_qualification/mca/cohort.json').read_text())
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar'}
    result={k:check(sessions[k],v) for k,v in cohort['meetings'].items()}
    earlier=cohort['earlier_test']
    sums={side:dict(sum((Counter(d[side]) for d in result.values()),Counter())) for side in ('raw','separated')}
    out=dict(four=result,pooled=sums,earlier_independent={earlier:check(sessions[earlier],'mc_plaza_0')})
    ns.output.write_text(json.dumps(out,indent=2)+'\n')
