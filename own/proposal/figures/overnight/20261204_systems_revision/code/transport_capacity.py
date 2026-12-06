"""One-ID-per-detected-interval capacity on independent, archived full-meeting diarization benchmarks."""
from collections import defaultdict
from pathlib import Path
import hashlib
import re
import subprocess

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from shared import ROOT, DATA, RES, HERE, readj
from statistics_revision import fold

BASE = ROOT.parent / 'baseline'
PACK = BASE / 'audit/reaudit-verdicts/mdeval'
CORPORA = {'AMI SDM': 'sdm', 'AliMeeting ch1': 'alimeeting-channel1', 'AISHELL-4': 'aishell4'}
SCORER = Path.home() / 'speech-official-XyMSS1/src/diarizen/dscore/scorelib/md-eval-22.pl'
NIST_FIELDS = ['SCORED SPEAKER TIME', 'MISSED SPEAKER TIME', 'FALARM SPEAKER TIME', 'SPEAKER ERROR TIME']


def read_tracks(path):
    meetings = defaultdict(list)
    for line in path.read_text().splitlines():
        kind, mid, ch, a, length, _, _, speaker, *_ = line.split()
        assert kind == 'SPEAKER' and ch == '1'
        start = round(float(a) * 1e6)
        stop = start + round(float(length) * 1e6)
        meetings[mid].append((start, stop, speaker))
    return meetings


def activity(edges, tracks):
    names = sorted({speaker for _, _, speaker in tracks})
    events = np.zeros((len(edges), len(names)), dtype=np.int32)
    columns = {s: i for i, s in enumerate(names)}
    for a, b, speaker in tracks:
        left, right = np.searchsorted(edges, np.clip([a, b], edges[0], edges[-1]))
        events[left, columns[speaker]] += 1
        events[right, columns[speaker]] -= 1
    return events.cumsum(axis=0)[:-1] > 0, names


def score(mid, start, stop, reference, detected):
    edges = np.unique(np.clip([start, stop, *[x for row in reference + detected for x in row[:2]]], start, stop))
    duration = np.diff(edges) / 1e6
    ref, labels = activity(edges, reference)
    hyp, _ = activity(edges, detected)
    ref_n, hyp_n = ref.sum(axis=1), hyp.sum(axis=1)
    weights = (ref * duration[:, None]).T @ hyp
    i, j = linear_sum_assignment(-weights)
    den = duration @ ref_n
    native_miss = duration @ np.maximum(ref_n - hyp_n, 0)
    native_fa = duration @ np.maximum(hyp_n - ref_n, 0)
    native_conf = duration @ np.minimum(ref_n, hyp_n) - weights[i, j].sum()
    # Only a change of the estimated activity set can create a new output decision.
    cuts = [0, *(np.where(np.any(hyp[1:] != hyp[:-1], axis=1))[0] + 1), len(duration)]
    projected = []
    credited = 0
    for left, right in zip(cuts[:-1], cuts[1:]):
        if not hyp[left].any():
            continue
        credits = duration[left:right] @ ref[left:right]
        k = int(credits.argmax())
        credited += credits[k]
        a, b = edges[left], edges[right]
        projected.append(f'SPEAKER {mid} 1 {a/1e6:.6f} {(b-a)/1e6:.6f} <NA> <NA> {labels[k]} <NA> <NA>\n')
    on = hyp_n > 0
    one_miss = duration @ np.maximum(ref_n - on.astype(int), 0)
    one_fa = duration @ (on & (ref_n == 0))
    one_conf = duration @ (on & (ref_n > 0)) - credited
    return dict(n=len(projected), uem_s=(stop-start)/1e6, den=den, ref_speakers=len(labels),
                native_miss=native_miss, native_fa=native_fa, native_conf=native_conf,
                native=native_miss+native_fa+native_conf,
                reference_overlap=duration @ np.maximum(ref_n-1, 0),
                one_miss=one_miss, one_fa=one_fa, one_conf=one_conf,
                one=one_miss+one_fa+one_conf), projected


def run():
    output = RES / 'transport_external_scoring'
    output.mkdir(exist_ok=True)
    rows, inputs, external = [], [], []
    settings = [(corpus, suffix, model) for corpus, suffix in CORPORA.items()
                for model in (['Community-1'] if corpus=='AISHELL-4' else ['Community-1','DiariZen v2'])]
    settings.extend([('AISHELL-4','aishell4','DiariZen v2 diagnostic '+variant) for variant in ['sox','soxr']])
    for corpus, suffix, model in settings:
        name = 'community-benchmark-' + suffix
        ref, sys, uem = [PACK / (name + ext) for ext in ['.ref.rttm', '.sys.rttm', '.uem']]
        protocol = BASE / '.artifacts/outputs' / name / 'protocol.json'
        original_inputs=[ref,uem,protocol]
        if model=='Community-1':
            original_inputs.append(sys)
        else:
            run_name=('diarizen-v2-aishell4-'+model.split()[-1] if suffix=='aishell4' else 'diarizen-v2-b32-'+('sdm' if suffix=='sdm' else 'alimeeting'))
            directory=BASE/'.artifacts/outputs'/run_name
            receipt=directory/'recordings.json'
            original_inputs.extend([receipt,directory/'command.json'])
            system_files=[]
            for record in readj(receipt):
                f=directory/(record['uri']+'.rttm')
                assert hashlib.sha256(f.read_bytes()).hexdigest()==record['output_sha256']
                system_files.append(f);original_inputs.append(f)
            name=run_name
            sys=output/(name+'.native_input.rttm')
            sys.write_text(''.join(f.read_text().rstrip()+'\n' for f in system_files))
        for file in original_inputs:
            inputs.append(dict(corpus=corpus,model=model,path=str(file.resolve()),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        if suffix == 'alimeeting-channel1' and model=='Community-1':
            for file in [ref,sys,uem]:
                duplicate=PACK/file.name.replace(name, 'community-benchmark-independent-alimeeting-channel1')
                assert file.read_bytes()==duplicate.read_bytes()
        r, h = read_tracks(ref), read_tracks(sys)
        clips = [line.split() for line in uem.read_text().splitlines()]
        assert len({mid for mid, *_ in clips}) == len(clips) == readj(protocol)['records']
        assert set(r) == set(h) == {c[0] for c in clips}
        lines = []
        for mid, channel, a, b in clips:
            assert channel == '1'
            result, oracle = score(mid, round(float(a)*1e6), round(float(b)*1e6), r[mid], h[mid])
            group = mid[:-1] if suffix=='sdm' else re.search(r'R[0-9]+',mid).group()
            rows.append(dict(corpus=corpus, model=model, meeting_id=mid, group=group, **result))
            lines.extend(oracle)
        one_file = output / (name + '.one_id_oracle.rttm')
        one_file.write_text(''.join(lines))
        g = pd.DataFrame([v for v in rows if v['corpus'] == corpus and v['model'] == model])
        for mode, track in [('native',sys),('one',one_file)]:
            q = subprocess.run(['perl',str(SCORER),'-c','0','-r',str(ref),'-s',str(track),'-u',str(uem)],
                               capture_output=True,text=True,check=True)
            (output / (name + '.' + mode + '.txt')).write_text(q.stdout + q.stderr)
            for term, desc in zip(['den',mode+'_miss',mode+'_fa',mode+'_conf'], NIST_FIELDS):
                independent = float(re.findall(desc+r'\s*=\s*([\d.]+)',q.stdout)[-1])
                delta = float(g[term].sum() - independent)
                external.append(dict(corpus=corpus,model=model,mode=mode,term=term,local_s=g[term].sum(),nist_s=independent,difference_s=delta))
                assert abs(delta) < .05, (corpus, mode, term, delta)
    z=pd.DataFrame(rows)
    z.to_csv(DATA/'transport_output_capacity_meetings.csv',index=False)
    pd.DataFrame(inputs).to_csv(RES/'transport_input_hashes.csv',index=False)
    pd.DataFrame(external).to_csv(RES/'transport_nist_check.csv',index=False)
    rates=[]
    for (corpus,model),g in z.groupby(['corpus','model'],sort=False):
        row=dict(corpus=corpus,model=model,scope='withdrawn preprocessing sensitivity' if 'diagnostic' in model else 'primary',meetings=len(g),groups=g.group.nunique(),detected_intervals=g.n.sum(),ref_speaker_s=g.den.sum())
        for field,val in [('native_der',g.native),('single_id_floor',g.one),('oracle_activity_floor',g.reference_overlap),('floor_minus_native',g.one-g.native)]:
            row[field],row[field+'_lo'],row[field+'_hi']=fold(g,val,g.den)
            _,row[field+'_group_lo'],row[field+'_group_hi']=fold(g,val,g.den,unit='group')
        rates.append(row)
    pd.DataFrame(rates).to_csv(RES/'transport_output_capacity.csv',index=False)


if __name__ == '__main__':
    run()
