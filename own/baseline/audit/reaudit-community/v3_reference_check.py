"""Score-independent reference/UEM check: the authors' own pyannote 3.1 benchmark hypotheses and per-file evaluation
(huggingface pyannote/speaker-diarization-3.1 reproducible_research, blob ids verified in v3_files_vs_hf.json) are
re-scored against the reference RTTMs and UEM used by the local Community-1 run A. If the local reference and UEM
equal the authors' <Corpus>.SpeakerDiarization.Benchmark protocol, every per-file component matches the .eval file
to its 2-decimal rounding.  This does not use any Community-1 output.

Run: CUDA_VISIBLE_DEVICES= nice -n 19 <env/community python> -I v3_reference_check.py <repo> <out.json>
"""
import json, sys
from collections import defaultdict
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

BASE = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2])
DOCS = (BASE / '.artifacts/docs').resolve(); OUTS = (BASE / '.artifacts/outputs').resolve()
RUNS = {'AMI-SDM': 'community-benchmark-sdm', 'AMI': 'community-benchmark-ihm', 'AISHELL': 'community-benchmark-aishell4',
        'AliMeeting': 'community-benchmark-alimeeting-channel1', 'VoxConverse': 'community-benchmark-voxconverse',
        'AVA': 'community-benchmark-ava-excerpts'}


def read_eval(p):
    rows = {}
    for line in p.read_text().splitlines()[3:]:
        f = line.split()
        if len(f) != 11: continue
        rows[f[0]] = dict(der=float(f[1]), total=float(f[2]), correct=float(f[3]), fa=float(f[5]), miss=float(f[7]), conf=float(f[9]))
    return rows


def read_hyp(p):
    by = defaultdict(lambda: None)
    out = {}
    for line in p.read_text().splitlines():
        f = line.split()
        if not f: continue
        uri, s, d, lab = f[1], float(f[3]), float(f[4]), f[7]
        a = out.setdefault(uri, Annotation(uri=uri))
        a[Segment(s, s + d), len(a)] = lab
    return out


res = {}
for corpus, run in RUNS.items():
    ev = read_eval(DOCS / f'pyannote-v3-{corpus}.eval')
    hyps = read_hyp(DOCS / f'pyannote-v3-{corpus}.rttm')
    prot = OUTS / run / 'protocol'
    lst = (prot / 'test.lst').read_text().split()
    uem = load_uem(str(prot / 'test.uem'))
    files = [u for u in ev if u != 'TOTAL']
    r = dict(run=run, eval_files=len(files), local_files=len(lst), same_file_set=set(files) == set(lst),
             only_eval=sorted(set(files) - set(lst)), only_local=sorted(set(lst) - set(files)), per_file={})
    m = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    worst = 0.0
    for u in files:
        if u not in lst: continue
        ref = load_rttm(str(prot / 'truth' / (u + '.rttm')))[u]
        hyp = hyps.get(u, Annotation(uri=u))
        c = m(ref, hyp, uem=uem[u], detailed=True)
        mine = dict(total=c['total'], fa=c['false alarm'], miss=c['missed detection'], conf=c['confusion'])
        diff = {k: round(mine[k] - ev[u][k], 4) for k in mine}
        worst = max(worst, max(abs(v) for v in diff.values()))
        r['per_file'][u] = dict(local=mine, authors=ev[u], diff=diff)
    tot = abs(m)
    comp = {k: sum(v['local'][k] for v in r['per_file'].values()) for k in ('total', 'fa', 'miss', 'conf')}
    r['local_total'] = comp; r['authors_total'] = ev.get('TOTAL')
    r['local_der_percent'] = 100 * tot; r['max_abs_component_diff_s'] = worst
    r['files_component_diff_gt_0.006s'] = sorted(u for u, v in r['per_file'].items() if max(abs(x) for x in v['diff'].values()) > 0.006)
    res[corpus] = r
    print(corpus, 'files', len(files), len(lst), r['same_file_set'], 'DER local %.3f authors %.2f' % (r['local_der_percent'], ev['TOTAL']['der']),
          'total local %.3f authors %.2f' % (comp['total'], ev['TOTAL']['total']), 'max diff %.4f' % worst,
          'files>6ms', len(r['files_component_diff_gt_0.006s']), flush=True)
OUT.write_text(json.dumps(res, indent=1) + '\n')
