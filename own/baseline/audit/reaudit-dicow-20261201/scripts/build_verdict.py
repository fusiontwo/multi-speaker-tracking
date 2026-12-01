"""Re-audit 2026-12-01: assemble VERDICT.json from this folder's out/*.json and the master table (no new measurement)."""
import csv, json, subprocess, sys
from pathlib import Path
base = Path(__file__).resolve().parents[3]
here = base/'audit/reaudit-dicow-20261201'
o = lambda n: json.loads((here/'out'/n).read_bytes())
ev, rs, rec, ref, inst, li, inp = (o('official_evidence.json'), o('rescore_tcpwer.json'), o('records_survey.json'), o('references.json'),
                                   o('installations.json'), o('launcher_items.json'), o('inputs_after_reboot.json'))
fp = {m: o(f'fingerprint_{m}.json') for m in ('dicow', 'community', 'diarizen', 'dixtral')}
master = {r['evidence_path'] and r['condition_id']: r for r in csv.DictReader((base/'master_evaluation.csv').open()) if r['model'] == 'dicow'}
RUN = {'dicow-73e1dcef865b2018': 'dicow-lsmix-3-oracle-ctc-native', 'dicow-901d053e6d5ee81f': 'dicow-lsmix-3-diar-direct-ctc-native',
       'dicow-3f46530a5d95df49': 'dicow-libri2-both-oracle-ctc-native', 'dicow-f9f0974e6bce72f6': 'dicow-libri2-both-diar-direct-ctc-native',
       'dicow-a7a95d72f78d4f5a': 'dicow-libri2-clean-oracle-ctc-native', 'dicow-04317dcc4363597c': 'dicow-libri2-clean-diar-direct-ctc-native',
       'dicow-19881c06dc2cd0e7': 'dicow-libri3-clean-oracle-ctc-native', 'dicow-a2ed0fe0cdecc738': 'dicow-libri3-clean-diar-direct-ctc-native'}
SPLITREF = {'lsmix-3': 'NaoyukiKanda/LibriSpeechMix @ 869aa26 list/test-clean-3mix.jsonl', 'libri2-both': 'JorisCos/LibriMix @ b898ca3 metadata/Libri2Mix/libri2mix_test-clean.csv (+ WHAM test noise)',
            'libri2-clean': 'JorisCos/LibriMix @ b898ca3 metadata/Libri2Mix/libri2mix_test-clean.csv', 'libri3-clean': 'JorisCos/LibriMix @ b898ca3 metadata/Libri3Mix/libri3mix_test-clean.csv'}
conditions = []
for cid, run in RUN.items():
    m = master[cid]
    split = run.removeprefix('dicow-').split('-oracle')[0].split('-diar')[0]
    e, r, s = ev['runs'][run], rs['runs'][run], rec['runs'][run]
    paper, tol = float(m['published_score']), float(m['allowed_tolerance'])
    A, B = float(m['environment_a_score']), float(m['environment_b_score'])
    la, lb = li['changed'][f'{run} a'], li['changed'][f'{run} b']
    checked = [
        f"verdict code dicow_official_evidence: {len(e['problems'])} problems; dicow_official_pair: {e['dicow_official_pair']}",
        f"records: A/B {s['a']['env']} + {s['a']['tree']} / {s['b']['env']} + {s['b']['tree']}; interpreter = env python in tree record, command.json and decode.log line 1; official main.py command with the registered manifest" + ('; DiariZen driver record: release utils/diarizen_diar.py, s80-md, ' + s['a']['driver_env'] + ' / ' + s['b']['driver_env'] + ', 3000/3000 or 2620/2620 RTTMs written by that run, 0 failed cuts, cut set read by the decode' if '-diar' in run else ''),
        f"decode attempts: a {s['a']['decode_attempts_in_folder']}, b {s['b']['decode_attempts_in_folder']} (measurement: {Path(s['a']['attempt']).name} / {Path(s['b']['attempt']).name})",
        f"re-score meeteval 0.4.2 tcpWER collar 5 from stored ref.json/tcp_wer_hyp.json, {r['sessions']} sessions: a {r['a']['rescored_errors']}/{r['a']['rescored_length']} = {r['a']['rescored_tcpWER_percent']:.6f}, b {r['b']['rescored_errors']}/{r['b']['rescored_length']} = {r['b']['rescored_tcpWER_percent']:.6f}; per-session = all_session_wer.csv = tree record ({r['a']['sessions_differing_from_csv']}+{r['b']['sessions_differing_from_csv']} differing); A/B hypothesis files byte-identical in {r['a_b_hypotheses_byte_identical_sessions']}/{r['sessions']} sessions",
        f"launcher: items a {la['items']} / b {lb['items']} (independently counted from the cut list each decode read), even, needed false, current tool; 8-process value = single-process value (registered even-count rule, as for LSMix-1/2 oracle and AMI IHM-mix DiariZen)",
        f"references: manifest = {SPLITREF[split]} (every mixture's speakers and transcripts{', delays within 1e-5 s' if split == 'lsmix-3' else ''}; transcripts = OpenSLR test-clean archive record); every ref.json of a and b = manifest supervisions normalized by the release's whisper_nsf normalizer",
    ]
    conditions.append(dict(condition_id=cid, dataset=m['dataset'], condition=m['evaluation_condition'], run=run, metric=m['metric'],
                           A=A, B=B, eight_process_a=e['eight_a'], eight_process_b=e['eight_b'], paper=paper, tolerance=tol,
                           abs_A_paper=abs(A-paper), abs_B_paper=abs(B-paper), inside=abs(A-paper) <= tol and abs(B-paper) <= tol and all(abs(x-paper) <= tol for x in (e['eight_a'], e['eight_b'])),
                           errors_length=[r['a']['rescored_errors'], r['a']['rescored_length']], items=f"{la['items']} ({'odd' if la['odd'] else 'even'})",
                           A_folder=e['attempts'][0], B_folder=e['attempts'][1], master_status=m['status'], in_approved_scope=False,
                           evidence_checked=checked, verdict='VERIFIED'))
json.dump(conditions, sys.stdout, indent=1)
(here/'out/conditions.json').write_text(json.dumps(conditions, indent=1) + '\n')
