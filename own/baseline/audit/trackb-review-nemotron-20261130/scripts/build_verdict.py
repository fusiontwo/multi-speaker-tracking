"""Assemble VERDICT.json from the review outputs in ../out (read-only on the package)."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / 'out'
BASE = HERE.parents[1]
PAPER = {  # card 52a4326 tables (README.md:580-614); DER also in arXiv 2611.12246v1 Table 1 except 0.64 s (card only)
    ('sdm', '30.4'): (11.14, 87.5, 0.125), ('sdm', '1.04'): (12.80, 87.5, 0.125),
    ('sdm', '0.64'): (13.06, 87.5, 0.125), ('sdm', '0.32'): (12.95, 87.5, 0.125),
    ('ali-far', '30.4'): (10.47, 100.0, 0.0), ('ali-far', '1.04'): (10.80, 95.0, 0.05),
    ('ali-far', '0.64'): (11.03, 85.0, 0.15), ('ali-far', '0.32'): (11.60, 85.0, 0.15)}
TOL = dict(DER_percent=0.1, SCA_percent=0.1, speaker_count_MAE=0.01)
NAME = {'sdm': 'AMI Test SDM', 'ali-far': 'AliMeeting Test Far'}

rec = {}
for f in OUT.glob('recompute_*.json'):
    rec.update(json.loads(f.read_text()))
pred = {}
for f in OUT.glob('predictions_*.json'):
    pred.update(json.loads(f.read_text()))
inputs = json.loads((OUT / 'check_inputs.json').read_text())
tree = json.loads((OUT / 'nemo_tree_compare.json').read_text())
envsep = json.loads((OUT / 'env_separation.json').read_text())
subset4 = json.loads((OUT / 'subset4_compare.json').read_text())
with (BASE / 'master_evaluation.csv').open() as s:
    master = [r for r in csv.DictReader(s) if r['model'] == 'nemotron' and r['dataset'] in NAME.values()]

recomputed, csv_check, pending = {}, [], []
for (ch, lat), (pd, ps, pm) in PAPER.items():
    cond = f'{NAME[ch]} {lat} s'
    row = {'paper': dict(DER_percent=pd, SCA_percent=ps, speaker_count_MAE=pm,
                         source='card 52a4326' + ('' if lat == '0.64' else ' = paper Table 1 (DER)'))}
    for side, stack in (('A', 'cu13'), ('B', 'cu12')):
        run = f'nemo-official-{stack}-{ch}-{lat}'
        if run not in rec:
            row[side] = None
            pending.append(run)
            continue
        o = rec[run]['official_recomputed']
        row[side] = {k: o[k] for k in ('DER_percent', 'confusion_percent', 'false_alarm_percent', 'miss_percent', 'SCA_percent', 'speaker_count_MAE')}
        row[side]['gap_DER'] = o['DER_percent'] - pd
        row[side]['gap_SCA'] = o['SCA_percent'] - ps
        row[side]['gap_MAE'] = o['speaker_count_MAE'] - pm
        row[side]['inside_tolerance'] = all(abs(o[k] - t) <= TOL[k] + 1e-12 for k, t in zip(TOL, (pd, ps, pm)))
        row[side]['independent_DER'] = rec[run]['independent']['DER_percent']
        row[side]['stored_score_json_equal'] = rec[run]['max_abs_diff_official_vs_stored'] == 0
        row[side]['rttm_regenerated_from_predictions'] = f"{pred[run]['rttm_regenerated_identical']}/{pred[run]['rttm_total']}"
        for m in master:
            if m['evaluation_condition'] == f'{lat} s' and m['dataset'] == NAME[ch]:
                col = 'environment_a_score' if side == 'A' else 'environment_b_score'
                v = m[col]
                csv_check.append(dict(condition=cond, side=side, metric=m['metric'], csv=v, recomputed=o[m['metric']],
                                      equal=(v != '' and float(v) == o[m['metric']])))
    both = row['A'] is not None and row['B'] is not None
    row['track_b_row'] = ('pending B' if not both else
                          'inside 0.10/0.1/0.01 in A and B' if row['A']['inside_tolerance'] and row['B']['inside_tolerance'] else 'MISMATCH')
    recomputed[cond] = row

checks = [
    dict(id='C1-official-code', result='PASS',
         detail=f"NeMo 9b3fd8024303 in both envs (nemo_toolkit-3.1.0+9b3fd80; installed from a copy of the clean checkout). "
                f"All {tree[list(tree)[0]]['equal']} installed nemo files equal the 9b3fd80 git blobs in each env (0 differ, only 5 README.md absent); "
                "e2e_diarize_speech.py in the checkout equals the commit blob; checkout has no tracked change and no skip-worktree flags. "
                "Logs show the cu13 runs imported env/nemotron-official-cu13/site-packages/nemo."),
    dict(id='C1-arguments', result='PASS with disclosed deviations',
         detail="Every stored command = card (README.md:192-205 / diarization_evaluation.md) arguments batch_size=32 collar=0 precision=bf16 "
                "compile_encoder=false spkcache_len=264 + the card latency table (30.4: fifo 40 chunk 340 right 40 update 300; 1.04: 264/9/4/222; "
                "0.64: 264/6/2/222; 0.32: 264/3/1/222), plus max_batch_dur=3000 (disclosed, memory-forced), chunk_left_context=0 (= checkpoint "
                "model_config.yaml value 0; needed because sortformer_utils.py:319 int(None) with out_preds_tensors), ignore_overlap=false (= script "
                "default and the subcard command), model_path=<local .nemo> instead of pretrained_name (subcard form; same file), out_rttm_dir and "
                "out_preds_tensors (outputs only). predictions.pt metadata confirms chunk/fifo/spkcache/update/precision/presort/async settings "
                "for all runs."),
    dict(id='C2-checkpoint', result='PASS',
         detail="Nemotron-3-Diarization.nemo sha256 867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d = LFS sha256 locked for "
                "52a432672732425e4c19765b9fec9b5810e6f4ba (official_protocol_manifest.json; nemo-weight-publication-history.json); local README.md "
                "git blob 56ca97a940 = the 52a4326 README blob; predictions.pt metadata model_size 198676480 in every run."),
    dict(id='C3-data', result='PASS (one judgment-dependent input: AliMeeting channel)',
         detail=f"AMI: 16/16 test meetings (EN2002a-d, ES2004a-d, IS1009a-d, TS3003a-d) = forced-alignment AMI/test; audio = "
                "<uid>.Array1-01.wav, sha256 = OpenSLR SLR16 Array1-01 archive members (evidence/inputs/ami-sdm-provider.json). AliMeeting: 20/20 "
                "Test_Ali_far meetings = forced-alignment AliMeeting/Test_Ali_far; audio = channel index 0 of the 8-channel Test_Ali_far wav, lossless "
                f"FLAC, sha256 = manifest. References: nttcslab-sp/diar-forced-alignment @ {inputs['forced_alignment_commit'][:9]} (clean), every RTTM "
                "equals its git blob; the card names this repository for both datasets. UEM = [0, duration] per recording (the official script's own "
                f"UEM). One input set per dataset across all runs; problems found: {inputs['problems']}."),
    dict(id='C4-scoring', result='PASS',
         detail="recipes/nemo_score.py calls the same pinned functions as e2e_diarize_speech.py (rttm_to_labels, labels_to_supervisions with "
                "audio_end, UEM [offset, offset+duration], score_labels collar=0.0 ignore_overlap=False, _count_speakers_in_manifest_region); the "
                "card states collar 0 s and overlap included for AMI/AliMeeting. Recomputed from stored RTTMs with the official scorer and an "
                "independent exact interval implementation (Hungarian mapping): equal to score.json to 0 (official) and <2e-13 (independent); the "
                "official script's own printed Cumulative Results in each inference log agree to 4 decimals; every stored RTTM is regenerated "
                "byte-identically from predictions.pt by the official converter; master_evaluation.csv A/B values equal score.json "
                f"({sum(c['equal'] for c in csv_check)}/{len(csv_check)} non-empty cells equal; empty cells only for pending B runs)."),
    dict(id='C5-AB', result='PASS (separately provisioned stacks; not file-independent)',
         detail=f"A = torch 2.12.0+cu132 / CUDA 13 libs, B = torch 2.11.0+cu129 / CUDA 12 libs; all 157 other pins equal and inside the "
                f"release uv.lock. Shared inodes between envs: {envsep['shared_inodes_between_envs']} files (uv hard links; onnx, transformers, "
                f"numpy, scipy, pandas, lhotse, ...), torch files shared {envsep['torch_files_shared']}, nemo files shared {envsep['nemo_files_shared']}; "
                "same base interpreter /home/yereum/miniconda3/bin/python3.13 (3.13.12). A != B expected on GPU (different torch/cuBLAS kernels; "
                "first divergence = bf16 GELU, evidence/inputs/nemotron-first-divergence-ops-*.json); observed: 0 bitwise-equal prediction tensors "
                "between A and B in every compared condition; within-stack repeats are bitwise identical (cu13 SDM 30.4 and 1.04 repeats, "
                "cu13/cu12 control-default SDM 30.4)."),
    dict(id='C6-max_batch_dur', result='PASS (deviation demonstrated output-neutral; disclosure understates it)',
         detail="In 9b3fd80 max_batch_dur is read only in SortformerEncLabelModel.process_signal -> oom_safe_feature_extraction (feature "
                "sub-batching; streaming batch, padding and caches unchanged). Subset-4 (cu13, SDM 30.4, 4 meetings, total 7147 s: 3000 splits, "
                f"36000 does not): predictions bitwise equal {sum(v['bitwise'] for v in subset4['per_session'].values())}/4 (re-checked here). Further "
                "existing evidence: cu12 full-condition features at the card value (unified memory; card sub-batches [0,12],[12,16] SDM and "
                "[0,17],[17,20] AliMeeting) bitwise equal to 3000 for 16/16 and 20/20 recordings; cu13 NOTSOFAR-1 SC card command (unsplit) vs "
                "stored 3000 runs bitwise equal for 160/160 recordings at all four latencies. No other memory-forced setting found (no "
                "--cuda-memory-fraction, no allocator change in scored runs, batch_size/batch_duration/presort as card; one lhotse batch per run)."),
    dict(id='C7-completeness-selection', result='PASS',
         detail="Each in-scope output has exactly one inference in its log (one model restore, 'No saved prediction tensors found', one batch); "
                "outputs/interrupted-nemotron holds only an out-of-scope NOTSOFAR-1 torch-2.8 attempt; repeats/controls of cu13 SDM 30.4/1.04 are "
                "bitwise identical to the scored runs (no choice possible); card-command runs for the scope were all skipped (none exist). "
                "Post-hoc choices, all disclosed: the switch to the release's pinned stacks was registered 13:25 after the cu13 SDM 30.4 result; "
                "the Track B framing (20:06) came after all 3000 scores were known and uses the runs as they are."),
    dict(id='C8-gap', result='reported', detail='see recomputed'),
]
if pending:
    checks.append(dict(id='pending', result='INCOMPLETE', detail=f'not reviewed (score.json absent at report time): {sorted(set(pending))}'))

json.dump(dict(recomputed=recomputed, csv_check=csv_check, checks=checks, pending=sorted(set(pending))),
          (OUT / 'verdict_parts.json').open('w'), indent=1)
print(json.dumps({k: {s: (None if v[s] is None else round(v[s]['DER_percent'], 4)) for s in ('A', 'B')} | {'paper': v['paper']['DER_percent'], 'row': v['track_b_row']}
                  for k, v in recomputed.items()}, indent=1))
print('csv cells equal', sum(c['equal'] for c in csv_check), 'of', len(csv_check), [c for c in csv_check if not c['equal']][:4])
