"""Re-audit: independent re-score of the one AMI SDM oracle session whose 8-process hypothesis differs (TS3003d, speaker MTD012ME).

    CUDA_VISIBLE_DEVICES= <official env>/bin/python -B p2a_launcher_rescore.py RECORDS_CHECK.json WORKDIR OUT.json RUN (phase-2a copy)

For installations a and b: builds the 8-process hypothesis of the session myself (whole-condition tcp_wer_hyp.json with ONLY the
target speaker's segments replaced by the mini decode's), writes it into WORKDIR (never into .artifacts), and scores
(1) the unchanged whole-condition hypothesis and (2) the rebuilt one, each with the release's calc_wer (src/utils/wer.py, collar 5,
tcp_wer) and with meeteval.wer.tcpwer directly; then the condition tcpWER with that session replaced, summing the whole-condition
decode's all_session_wer.csv.
"""
import csv
import json
import shutil
import sys
from pathlib import Path

checks = json.loads(Path(sys.argv[1]).read_bytes())
RUN = sys.argv[4]  # phase 2b (copy of the p2a script, outputs to out/phase2b): the run as fourth argument
work = Path(sys.argv[2])
out = {}
for inst, tree in (('a', '/home/yereum/speech-official-XyMSS1/src/ts-asr-pristine-4f100c039dd1'),
                   ('b', '/home/yereum/speech-official-XyMSS1/src/ts-asr-pristine-4f100c039dd1-b')):
    c = checks[f'{RUN}:{inst}']
    full_dir, mini_dir, target = Path(c['full_dir']), Path(c['mini_dir']), c['target_speaker']
    sys.path[:0] = [tree+'/src', tree]
    for m in [m for m in sys.modules if m in ('utils', 'src', 'data') or m.startswith(('utils.', 'src.', 'data.'))]:
        del sys.modules[m]
    from utils.wer import calc_wer
    import meeteval
    import utils.wer as W
    assert W.__file__.startswith(tree), W.__file__
    fh = json.loads((full_dir/'tcp_wer_hyp.json').read_bytes())
    mh = json.loads((mini_dir/'tcp_wer_hyp.json').read_bytes())
    rebuilt = [s for s in fh if s['speaker'] != target] + [s for s in mh if s['speaker'] == target]
    res = {}
    for label, hyp in (('single_process', fh), ('eight_process', rebuilt)):
        d = work/inst/label
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        shutil.copy(full_dir/'ref.json', d/'ref.json')
        shutil.copy(full_dir/'tc_orc_wer_hyp.json', d/'tc_orc_wer_hyp.json')
        (d/'tcp_wer_hyp.json').write_text(json.dumps(hyp))
        df = calc_wer(d, d/'tcp_wer_hyp.json', d/'tc_orc_wer_hyp.json', d/'ref.json', collar=5, save_visualizations=False,
                      metrics_list=['tcp_wer'])
        row = df.to_dict(orient='records')[0]
        direct = meeteval.wer.tcpwer(reference=meeteval.io.load(d/'ref.json'), hypothesis=meeteval.io.load(d/'tcp_wer_hyp.json'), collar=5)
        (dr,) = direct.values()
        res[label] = dict(calc_wer=[int(row['tcp_errors']), int(row['tcp_length'])], meeteval_direct=[dr.errors, dr.length])
    table, = Path(c['full_dir']).parents[1].glob('all_session_wer.csv')
    rows = {r['session_id']: [int(float(r['tcp_errors'])), int(float(r['tcp_length']))] for r in csv.DictReader(table.open())}
    tot = [sum(v[0] for v in rows.values()), sum(v[1] for v in rows.values())]
    sess = c['session']
    rep = dict(rows); rep[sess] = res['eight_process']['calc_wer']
    tot8 = [sum(v[0] for v in rep.values()), sum(v[1] for v in rep.values())]
    res.update(session=sess, target=target, all_session_wer=str(table), sessions=len(rows), condition_single=tot,
               condition_single_percent=100*tot[0]/tot[1], condition_eight=tot8, condition_eight_percent=100*tot8[0]/tot8[1],
               session_in_table=rows[sess])
    out[inst] = res
    print(inst, json.dumps(res))
    sys.path[:2] = []
Path(sys.argv[3]).write_text(json.dumps(out, indent=1)+'\n')
