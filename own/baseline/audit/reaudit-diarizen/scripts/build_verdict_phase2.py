"""Write audit/reaudit-diarizen/VERDICT.json (phase 2, final) from this audit's own outputs: out/phase2/*.json and phase 1
(VERDICT_PHASE1.json, out/*.json), the master table and the approved scope. Usage: python3 -I build_verdict_phase2.py <baseline dir> <fingerprint json or ->"""
import csv, datetime, json, sys
from pathlib import Path

base = Path(sys.argv[1]); A = base / 'audit/reaudit-diarizen'; O = A / 'out'; O2 = O / 'phase2'
J = lambda p: json.loads(Path(p).read_text())
p1 = J(A / 'VERDICT_PHASE1.json')
folders = J(O2 / 'folders.json')
uem, extent, rounding = J(O2 / 'uem_check.json'), J(O2 / 'extent_check.json'), J(O2 / 'msdwild_rounding.json')
fresh = J(O2 / 'fresh_check.json')
reboot = J(O2 / 'reboot_rerun_check.json')
scope = J(O2 / 'scope_manifest_check.json')
master = {r['condition_id']: r for r in csv.DictReader((base / 'master_evaluation.csv').open()) if r['model'] == 'diarizen'}
F, PAIRS = folders['folders'], folders['pairs']
EV2 = lambda *n: [f'audit/reaudit-diarizen/out/phase2/{x}' for x in n]

conds = [('diarizen-8878afb709642b6b', 'diarizen', 'sdm'), ('diarizen-50eaf369e536ddcf', 'diarizen-v2', 'sdm'),
         ('diarizen-c974c47d6fab8530', 'diarizen', 'alimeeting'), ('diarizen-0f150b3490dce9dd', 'diarizen-v2', 'alimeeting'),
         ('diarizen-78a4ce8d8481d42e', 'diarizen', 'nsf'), ('diarizen-f882feabec301b59', 'diarizen-v2', 'nsf'),
         ('diarizen-da4e60704457a230', 'diarizen', 'msdwild'), ('diarizen-0e9bcda28c7eaad8', 'diarizen-v2', 'msdwild'),
         ('diarizen-bdc93d8fbbed3b9c', 'diarizen', 'voxconverse'), ('diarizen-f739a234ab8de457', 'diarizen-v2', 'voxconverse')]
CK = {'diarizen': 's80-md (BUT-FIT/diarizen-wavlm-large-s80-md @6285693d, 2-speaker overlap)',
      'diarizen-v2': 's80-md-v2 (BUT-FIT/diarizen-wavlm-large-s80-md-v2 @027b3e22, 4-speaker overlap)'}
p1c = {c['condition_id']: c for c in p1['conditions']}
rows = []
for cid, model, corpus in conds:
    m = master[cid]
    a, b = F[f'{model}-b32-{corpus}'], F[f'{model}-independent-b32-{corpus}']
    pair = PAIRS[f'{model}/{corpus}']
    paper = float(m['published_score']); tol = float(m['allowed_tolerance'])
    A_, B_ = a['dscore_rescored'], b['dscore_rescored']
    checks = dict(
        folders_clean=not a['problems'] or all(p.startswith('own DER') for p in a['problems']),
        folders_clean_b=not b['problems'] or all(p.startswith('own DER') for p in b['problems']),
        stored_equals_rescored=a['dscore_equal'] and b['dscore_equal'],
        master_equals_rescored=float(m['environment_a_score']) == A_ and float(m['environment_b_score']) == B_,
        master_evidence=json.loads(m['evidence_path'])[:2] == [f'.artifacts/outputs/{model}-b32-{corpus}', f'.artifacts/outputs/{model}-independent-b32-{corpus}'],
        master_status_pass=m['status'] == 'PASS',
        within_tolerance=abs(A_ - paper) <= tol and abs(B_ - paper) <= tol,
        ab_rttm_identical=pair['rttm_byte_identical'] == pair['rttm_total'] == a['recordings'],
        ab_shared_inodes=pair['shared_inodes'] == 0, ab_disjoint_in_time=pair['disjoint_in_time'],
        batch32=a['log']['batch_sizes'][-1:] == [32] and b['log']['batch_sizes'][-1:] == [32] and not a['batch_override'] and not b['batch_override'],
        reference_registered=a['reference_registered'] and b['reference_registered'],
        new_inference_check_model=not fresh['problems'])
    judgment = []
    if corpus == 'nsf':
        judgment += ['F-NSF-POSTHOC (reference; auditor: backed by score-independent official code and the authors\' released labels)', 'CF7 (scorer for this corpus not documented; immaterial here)']
    if corpus in ('msdwild', 'voxconverse'):
        judgment.append('CF7 (scorer for this corpus not documented' + ('; MATERIAL for this condition: a whole-recording UEM gives '
                        f"{uem[model + '/' + corpus]['whole_recording_uem']:.4f}, |diff| {abs(uem[model + '/' + corpus]['whole_recording_uem'] - paper):.4f} > {tol}" if
                        abs(uem[model + '/' + corpus]['whole_recording_uem'] - paper) > tol else '; immaterial: inside with either UEM') + ')')
    judgment.append('CF2 (torch 2.8.0/python 3.12 instead of the release 2.1.1/3.10; hardware-forced)')
    ok = all(checks.values())
    rows.append(dict(condition_id=cid, checkpoint=CK[model], dataset=m['dataset'], split=m['split'], paper=paper, A=A_, B=B_,
                     abs_A_paper=abs(A_ - paper), abs_B_paper=abs(B_ - paper), tolerance=tol,
                     A_folder=f'.artifacts/outputs/{model}-b32-{corpus}', B_folder=f'.artifacts/outputs/{model}-independent-b32-{corpus}',
                     recordings=a['recordings'], own_exact_der_A=a['own_exact']['DER'], master_A=float(m['environment_a_score']),
                     master_B=float(m['environment_b_score']), master_status=m['status'], master_post_hoc=json.loads(m['post_hoc_decisions'] or '[]'),
                     checks=checks, judgment_dependent=judgment,
                     verdict='VERIFIED' if ok else 'NOT_VERIFIED',
                     verdict_note=('VERIFIED; the PASS depends on judgment items listed (user confirmation), none of them a choice made after the '
                                   'score without score-independent evidence' if ok else 'failed checks: ' + ', '.join(k for k, v in checks.items() if not v))))
findings = [f for f in p1['common_findings']]
for c in p1['conditions']:
    for f in c['findings']:
        if f['id'] not in {x['id'] for x in findings}:
            findings.append(f)
status_update = {
    'CF4-PROVENANCE-TOOL': ('RESOLVED', "research_baseline/post_hoc_decisions.json decision diarizen-nsf-challenge-reference now carries reference_sha256 "
                            "070a2dc1..., so tools/acceptance_test.py provenance() (lines 557-568) matches the ADOPTED branch first and reports post_hoc=True."),
    'F-NSF-ATTRIBUTION': ('RESOLVED', 'post_hoc_decisions.json correction_2026_11_29 and research_baseline/BASELINE_CARDS.md:72 now name chime-utils.'),
    'F-VOX-REFTXT': ('RESOLVED', 'all four batch-32 VoxConverse folders hold reference.txt with the registered sha256 e0e817a7... (out/phase2/folders.json reference_sha256).'),
    'F-NSF-VOLATILE': ('OPEN (extended)', 'also MSDWild: data/diarization-benchmarks/msdwild/manifest.json points at /dev/shm/official-msdwild-7lhI45 (tmpfs, re-created '
                       '11:45:25 after the reboot). Every runner asserts each input sha256 (recipes/ami.py:117-125), and this audit re-hashed all 160 NSF and 490 '
                       'MSDWild inputs at 12:3x: equal to the manifests and to every folder\'s recordings.json (out/phase2/input_hashes.json).'),
    'CF7-SCORER-UNDOCUMENTED': ('OPEN (materiality measured)', None),
    'F-NSF-POSTHOC': ('OPEN (judgment; auditor assessment below)', None),
}
for f in findings:
    if f['id'] in status_update:
        f['phase2_status'], note = status_update[f['id']]
        if note:
            f['phase2_note'] = note
cf7 = next(f for f in findings if f['id'] == 'CF7-SCORER-UNDOCUMENTED')
cf7['phase2_note'] = (
    "Measured here (out/phase2/uem_check.json, extent_check.json): with a whole-recording UEM [0, frames/16000] instead of dscore's union extent, "
    + '; '.join(f"{k} {v['no_uem_stored']:.4f} -> {v['whole_recording_uem']:.4f}" for k, v in uem.items())
    + ". The change comes from DiariZen output that ends after the audio (MSDWild: 225/229 turns, ~21 s in ~215 recordings) and a few reference turns "
    "past the end. It is MATERIAL for s80-md-v2 MSDWild (15.6941 would be 0.106 from 15.8, outside 0.10) and immaterial elsewhere. Neither "
    "X-LANCE/MSDWILD nor joonson/voxconverse publishes a UEM (out/msdwild/tree.json, out/voxconverse/tree.json; README without scoring rules, "
    "out/phase2/msdwild_readme/README.md); the release's only scoring command (recipes/diar_ssl/run_stage.sh:88-91) passes no UEM; the runner "
    "used the same no-UEM dscore call for every DiariZen corpus before any MSDWild run existed (recipes/ami.py commit 07a09b42f, 2026-11-26 00:53, "
    "added the msdwild mode with this scoring; first MSDWild folder 2026-11-26 ~05:04). So the setting is not a post-hoc choice and is the "
    "release's own scoring; but the v2 MSDWild PASS depends on it. Kept judgment-dependent for the user.")
nsf = next(f for f in findings if f['id'] == 'F-NSF-POSTHOC')
nsf['phase2_note'] = (
    "Auditor assessment: the choice is post hoc (raw-annotation score 20.480 known first), but it is backed by score-independent official "
    "code and artifacts, checked here and in phase 1: (1) the official CHiME-8 data generation, chimechallenge/chime-utils @152882404 "
    "chime_utils/dgen/notsofar1.py, writes the scoring transcriptions of every split including 'eval' (= 240629.1_eval_small_with_GT, "
    "lines 65-67, 133-138, 206-214) with normalize_notsofar1_annotation, which drops exactly the entries whose normalized text is empty "
    "(lines 84-115) - the rule that produces the scored reference; (2) DiariZen's own released NSF train_sc labels equal that normalization "
    "on 526/526 sessions and the raw annotations on 0/526 (out/nsf_reference_check.json); (3) the paper follows the CHiME-8 single-channel "
    "track (footnote 3). Residual: chime-utils emits eval sessions only per multi-channel device (lines 256-283), so the per-SC-device "
    "copy of the meeting's normalized turns is the natural, not the published, SC eval reference. Both NOTSOFAR-1 conditions are "
    "VERIFIED on this evidence, with the item kept for the user's confirmation. Choosing the raw annotations instead would put both outside.")
new = [
    dict(severity='Info', id='P2-REBOOT-RERUN',
         text=("s80-md-v2 VoxConverse installation B: the first attempt (10:41) was cut by the 11:40 power loss; 6 RTTMs it had recorded are zero bytes "
               f"(hash != recordings.json). The queue's resume at 11:49:13 refused it (AssertionError recipes/ami.py:195; queue log 'FAILED 11:49:16'); "
               "the folder was renamed *.interrupted-reboot-20261129-1140 and the condition re-run from nothing at 11:51:58 (no --resume in the process "
               "argv; folder and command.json born 11:51:59; every RTTM born later; no inode shared with the damaged folder; no tool, recipe, evidence "
               "file, master row or manifest names the damaged folder). The re-run equals installation A byte for byte on all 232 recordings and the "
               "undamaged recordings of the first attempt. Its log is appended to the first attempt's; the log checks use the last attempt only."),
         evidence=EV2('reboot_rerun_check.json', 'folders.json') + ['.artifacts/logs/remediation-gpu-rest.log', '.artifacts/logs/diarizen-v2-independent-b32-voxconverse.log']),
    dict(severity='Minor', id='P2-FRESH-SAMPLE-NOT-BATCH-DISCRIMINATING',
         text=("The new-inference sample AMI SDM EN2002b gives byte-identical RTTMs at batch 4 and batch 32 for both checkpoints "
               "(diarizen-gpu-batch4-sdm = diarizen-b32-sdm, diarizen-v2-sdm = diarizen-v2-b32-sdm), so the fresh RTTM comparison alone cannot show which "
               "batch ran; that the fresh run used batch 32 rests on its command.json (no --diarizen-batch) and its log ('Loaded configuration' "
               "batch_size 32, no 'Overriding'), both checked. Batch 4 and 32 differ on AMI only for ES2004d (s80) and EN2002d, ES2004d, IS1009a (v2); "
               "a future check could add ES2004d. The detection itself was validated on the 2026-11-28 batch-4 record (negative control: batch_size 4 and "
               "an 'Overriding' line found)."),
         evidence=EV2('fresh_check.json', 'fresh_check_negative_control_20261128-1725.json')),
    dict(severity='Info', id='P2-DSCORE-TEXT',
         text=("Re-running dscore here (python 3.10, numpy 1.26.4, scipy 1.15.3) reproduces every OVERALL DER and every per-file DER column of all 20 "
               "dscore.txt files exactly; the files differ only in last digits of non-DER columns (JER, B3, GKT, which use scipy), as A and B already do."),
         evidence=EV2('folders.json')),
    dict(severity='Info', id='P2-OWN-DER',
         text=("Own continuous-time DER agrees with dscore to < 1e-9 pp on AMI, AliMeeting, NOTSOFAR-1 and VoxConverse; on MSDWild it is 5.4e-5 pp higher "
               "because dscore writes turns with 3 decimals before md-eval (scorelib/rttm.py:80-109) and only the MSDWild reference has 6-decimal times; "
               f"rounded the same way, the gap is {rounding['diarizen-b32-msdwild']['rounded_minus_dscore']:.1e} pp. Immaterial."),
         evidence=EV2('folders.json', 'msdwild_rounding.json')),
]
findings += new
sev = lambda s: sum(1 for f in findings if f['severity'] == s and not str(f.get('phase2_status', '')).startswith('RESOLVED'))
crit, major = sev('Critical'), sev('Major')
all_ok = all(r['verdict'] == 'VERIFIED' for r in rows)
fresh_ok = not fresh['problems']
scope_ok = scope['agree']
overall = 'VERIFIED' if crit == 0 and major == 0 and all_ok and fresh_ok and scope_ok else 'NOT_VERIFIED'
judgment_items = [
    dict(id='F-NSF-POSTHOC', conditions=['diarizen-78a4ce8d8481d42e', 'diarizen-f882feabec301b59'],
         assessment=nsf['phase2_note'], blocks_verified=False),
    dict(id='CF7-SCORER-UNDOCUMENTED', conditions=[r['condition_id'] for r in rows if r['dataset'].split()[0] in ('NOTSOFAR-1', 'MSDWild', 'VoxConverse')],
         assessment=cf7['phase2_note'], blocks_verified=False, material_for=['diarizen-0e9bcda28c7eaad8']),
    dict(id='CF2-ENV-VERSION', conditions=[r['condition_id'] for r in rows],
         assessment=("Hardware-forced (RTX 5080, sm_120: torch 2.1.1 has no kernels). Equivalence of the release environment with ours is shown on CPU "
                     "for sample inputs only (evidence/inputs/diarizen-official-environment-check.json; PROTOCOL.md:107,125-126), never on a whole condition, "
                     "and A and B share the same stack, so A = B cannot detect a stack effect. All 10 values are within 0.063 of the published ones. "
                     "Accept as a documented deviation (user)."), blocks_verified=False),
]
out = dict(
    auditor='independent re-audit (fresh context), phase 2 (CPU only; no GPU job started, no lease touched, no process signalled)',
    written=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), written_by='audit/reaudit-diarizen/scripts/build_verdict_phase2.py',
    model=p1['model'], scope=p1['scope'], official_setting=p1['official_setting'], phase1='audit/reaudit-diarizen/VERDICT_PHASE1.json',
    overall_verdict=overall,
    summary=dict(critical=crit, major=major, minor=sev('Minor'), info=sev('Info'), conditions_verified=sum(r['verdict'] == 'VERIFIED' for r in rows),
                 conditions=len(rows), new_inference_check='PASS' if fresh_ok else 'FAIL', scope_and_manifest_agree=scope_ok),
    conditions=rows, judgment_dependent=judgment_items, findings=findings,
    folders={k: dict(recordings=v['recordings'], rttm=v['rttm_count'], zero_byte=len(v['rttm_zero_byte']), command_exact=v['command_exact'],
                     batch_override=v['batch_override'], log_batch_sizes=v['log']['batch_sizes'], log_config_loads=v['log']['configuration_loads'],
                     log_tracebacks_last_attempt=v['log']['tracebacks_last_attempt'], other_env_in_log=v['log']['other_env_site_packages'],
                     dscore_stored=v['dscore_stored'], dscore_rescored=v['dscore_rescored'], reference_sha256=v['reference_sha256'],
                     reference_registered=v['reference_registered'], unexpected_files=v['unexpected_files'], problems=v['problems']) for k, v in sorted(F.items())},
    ab_pairs=PAIRS, new_inference=fresh, scope_vs_manifest=scope,
    binding=J(sys.argv[2]) if sys.argv[2] != '-' else None,
    outputs=['audit/reaudit-diarizen/out/phase2/'], scripts=['audit/reaudit-diarizen/scripts/phase2_folders.py', 'audit/reaudit-diarizen/scripts/phase2_uem_check.py',
             'audit/reaudit-diarizen/scripts/phase2_extent_check.py', 'audit/reaudit-diarizen/scripts/phase2_msdwild_rounding.py',
             'audit/reaudit-diarizen/scripts/phase2_fresh_check.py', 'audit/reaudit-diarizen/scripts/phase2_reboot_check.py',
             'audit/reaudit-diarizen/scripts/phase2_scope_manifest.py', 'audit/reaudit-diarizen/scripts/build_verdict_phase2.py'])
(A / 'VERDICT.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
print(overall, out['summary'])
for r in rows:
    print(r['condition_id'], r['dataset'], r['checkpoint'][:10], r['paper'], f"{r['A']:.6f}", f"{r['B']:.6f}", f"{r['abs_A_paper']:.6f}", r['verdict'],
          [k for k, v in r['checks'].items() if not v])

# short human summary
L = [f"# DiariZen independent re-audit, phase 2 (final): {overall}", '',
     f"Written {out['written']} by audit/reaudit-diarizen/scripts/build_verdict_phase2.py from the audit's own outputs (out/phase2/, phase 1 in "
     "VERDICT_PHASE1.json). CPU only; no GPU job, no lease, no process signal.", '',
     f"Critical {crit}, Major {major}, Minor {out['summary']['minor']}, Info {out['summary']['info']} (open items). "
     f"Conditions verified: {out['summary']['conditions_verified']}/{len(rows)}. New-inference check: {out['summary']['new_inference_check']}. "
     f"Scope, master table and manifest agree: {scope_ok}.", '',
     '| condition | checkpoint | dataset | paper | A | B | abs(A-paper) | abs(B-paper) | verdict |', '|---|---|---|---|---|---|---|---|---|']
for r in rows:
    L.append(f"| {r['condition_id']} | {r['checkpoint'].split(' (')[0]} | {r['dataset']} | {r['paper']} | {r['A']:.6f} | {r['B']:.6f} | "
             f"{r['abs_A_paper']:.6f} | {r['abs_B_paper']:.6f} | {r['verdict']} |")
L += ['', 'A = env/diarizen-gpu, outputs/<model>-b32-<corpus>; B = env/diarizen-independent, outputs/<model>-independent-b32-<corpus>; release '
      'config.toml batch 32, no --diarizen-batch. Every value is the release dscore re-run here on CPU from the stored RTTMs (equal to the stored '
      'dscore.txt and to master_evaluation.csv); A and B RTTMs are byte-identical in every condition.', '', '## Judgment-dependent items (user)', '']
for j in judgment_items:
    L.append(f"- **{j['id']}** ({len(j['conditions'])} conditions{'; material for ' + ', '.join(j['material_for']) if j.get('material_for') else ''}): {j['assessment']}")
L += ['', '## Findings', '']
for f in findings:
    st = f" [{f['phase2_status']}]" if f.get('phase2_status') else ''
    L.append(f"- {f['severity']} {f['id']}{st}{' (judgment-dependent)' if f.get('judgment_dependent') else ''}: {f['text']}"
             + (f" Phase 2: {f['phase2_note']}" if f.get('phase2_note') else '') + f" Evidence: {', '.join(f.get('evidence', []))}")
(A / 'FINDINGS.md').write_text('\n'.join(L) + '\n')
