"""Assemble VERDICT.json from this re-audit's own outputs.  Run: /usr/bin/python3 -I build_verdict.py <repo>"""
import datetime, json, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); H = B / 'audit/reaudit-community'
J = lambda n: json.load(open(H / n))
rs = J('rescore.json')['conditions']; v3 = J('v3_reference_check.json'); post = J('posterior_check.json'); ami = J('ami_posterior_check.json')
vox = J('vox_reference_check.json')['summary']; spotA = J('inference_spotcheck_A.json')['items']; spotB = J('inference_spotcheck_B.json')['items']
checked = J('checked_files.json')
E = 'audit/reaudit-community/'


def score_text(cid):
    c = rs[cid]; a, b = c['A'], c['B']
    nat = lambda s: c[s]['der_from_native']['DER_percent'] if c[s]['der_from_native'] else None
    return (f"Score: in-memory A {a['score_json']:.6f} / B {b['score_json']:.6f} (= master {c['master_A']:.6f} / {c['master_B']:.6f}, = official CSV TOTAL); "
            f"re-scored from stored RTTMs with pyannote.metrics {J('rescore.json')['pyannote_metrics']} (python -I, CPU, collar 0, overlap scored, the run's own reference/UEM): "
            f"A {a['der_from_rttm']['DER_percent']:.6f} / B {b['der_from_rttm']['DER_percent']:.6f}"
            + (f"; from full-precision native traces A {nat('A'):.9f} / B {nat('B'):.9f} (exact benchmark value)" if nat('A') else '')
            + f"; card {c['published']}; max |measured-card| {max(c['A_checks']['abs_diff_published_rttm'], c['B_checks']['abs_diff_published_rttm'], c['A_checks']['abs_diff_published_score_json'], c['B_checks']['abs_diff_published_score_json']):.4f} <= 0.10. "
            f"Lists: {a['n_list']} unique IDs, RTTM/JSON/truth sets equal the list, no empty RTTM, URI fields correct, both sides. "
            f"A/B: separate folders and processes ({c['AB']['python_A'].split('/env/')[1]} vs {c['AB']['python_B'].split('/env/')[1]}), 0 shared RTTM inodes, "
            f"{c['AB']['identical_rttm_bytes']}/{a['n_list']} RTTMs byte-identical{(' (differ: ' + ', '.join(c['AB']['differing_rttm']) + ')') if c['AB']['differing_rttm'] else ''}, distinct processing times.")


common = [
    dict(id='CF1', severity='Minor', text='Spec UNKNOWN/CONFLICTING. The release card states only "no forgiveness collar, nor skipping overlapping speech" and the DER table; it names no file list, reference, UEM, channel or excerpt. Those facts come from the authors\' other artifacts: pyannote/speaker-diarization-3.1 reproducible_research (2023; blob ids verified) and aplaquet/IS2024-powerset-calibration@f16484d (posteriors and frame targets written 2024-02-02). "Channel 1" means index 0 for AISHELL-4 (IS2023 README) but index 1 for AliMeeting (posteriors). The card\'s own legacy (3.1) column differs from the authors\' 2023 3.1 results on AMI SDM (22.7 vs 22.44), AVA-AVD (49.7 vs 49.96), AliMeeting (24.5 vs 24.38), VoxConverse (11.2 vs 11.29); and the authors\' 2023 AVA reference labels differ from their 2024 frame targets on 7 files. So the benchmark changed at least once, and that the 2025-09 table used exactly the 2024 protocol state is inferred, not shown. Control that would close it: legacy 3.1 through these local protocols compared with the legacy column.',
         evidence=['.artifacts/models/community/README.md:80-95', '.artifacts/src/community/README.md:83-98', '.artifacts/docs/pyannote-classic-aishell-readme.md:113-128',
                   '.artifacts/docs/pyannote-powerset-readme.md:40-51', E + 'v3_reference_check.json', E + 'v3_files_vs_hf.json', E + 'hf_tree_calibration.json']),
    dict(id='CF2', severity='Minor', text='Installation B is a second venv, but 26,178 of 26,544 RECORD-listed files are the same inodes as in A (uv cache hard links); only the pyannote.audio wheel is built separately. Both installs equal their locks (114 dists), all 26,554 RECORD sha256 match in each, and every pyannote/audio file equals the a1ed3bb blob. Versions (torch 2.8.0, pyannote.core 6.1.0, pyannote.metrics 4.2.0, numpy 2.5.5) satisfy the release pyproject but not its uv.lock, which is stale (torch 2.6.0 against torch>=2.8.0). The authors\' benchmark environment is UNKNOWN.',
         evidence=[E + 'env_check.json', 'locks/environments/community.txt', '.artifacts/src/community/pyproject.toml', '.artifacts/src/community/uv.lock']),
    dict(id='CF3', severity='Minor', text='Code actually run: official pyannote.audio.__main__.benchmark at a1ed3bb (tag 4.0.0 upstream; module equality asserted at run time and re-verified), default pipeline config, num_speakers auto, optimize False, per_file True, plus local wrappers. The native-trace subclass of DiarizationErrorRate only records; the traces reproduce the benchmark value exactly. The resume wrapper was used only in VoxConverse B. The runner is not hashed into the run outputs. The AliMeeting runs (11-28 13:06) used an uncommitted intermediate recipes/community_benchmark.py (mtime 14:20:13, no commit between 2204909fc and eec25f943); the effective configuration survives in protocol/database.yml (channel: 1) and protocol.json. BASELINES_FROZEN.json still omits community_native_trace.py and community_recovery.py.',
         evidence=['recipes/community_benchmark.py:247-252,274-281', 'recipes/community_native_trace.py', E + 'gh_tag_object_4.0.0.json', E + 'rescore.json', 'research_baseline/BASELINES_FROZEN.json']),
    dict(id='CF4', severity='Minor', text='The scripts behind the posterior evidence and the AVA excerpt cut (ali_channels*.py, wave_check*.py, ava_shift*.py, cut_benchmark_excerpts.sh, build_evidence.py) exist only in a volatile session scratchpad (/tmp/claude-1000/.../e73bd070-.../scratchpad/community/scripts), not in the repository; the evidence JSON records only their sha256. The decisive results were re-derived here with this audit\'s own scripts.',
         evidence=['evidence/inputs/community-benchmark-protocol-first-divergence.json (scripts_sha256)', E + 'posterior_check.py', E + 'ami_posterior_check.py']),
    dict(id='CF5', severity='Minor', text='Register inconsistency: the same 2024 calibration repository counts as "yes" (score-independent official evidence) for the three adopted input decisions, but as "partial; link to the evaluated release inferred" for the RAMC reference, which is not adopted. Both have the provenance gap of CF1. This does not inflate the six (RAMC is excluded), but the stated standard is applied unevenly.',
         evidence=['research_baseline/post_hoc_decisions.json']),
]
package = [
    dict(id='PF1', severity='Major', text='Earlier finding D-M5 (circular "verified" columns) is only partly resolved. tools/publish_protocol_audit.py:246-247 and 623 still set dataset_verified="verified" and independent_inference_verified="verified_official_condition" exactly when status=="PASS". Only protocol_verified gained the post-hoc qualifier. Yet the code comment at line 242 ("Not circular any more") and REMEDIATION.md row M-M5 report it fixed. For these six rows this re-audit independently supports the values, so no condition verdict changes, but the master columns themselves are not evidence.',
         evidence=['tools/publish_protocol_audit.py:242-247,620-624', 'audit/REMEDIATION.md (row M-M5 (D))', 'master_evaluation.csv']),
    dict(id='PF2', severity='Minor', text='The package still has no fresh-sample run on the corpus-specific input paths (the card lists it as open). This audit\'s CPU spot check covers part of it: the locked pipeline re-run on CPU reproduced the stored A and B full-precision native traces bit for bit (DER 0) on VoxConverse dohag and AVA 7YpF6DntOYw_c_01 in both installs, VoxConverse fuzfh in B, and AliMeeting R8005_M8009_MS802 read through the official channel=1 path in A. AISHELL-4 and AMI were not re-run.',
         evidence=[E + 'inference_spotcheck_A.json', E + 'inference_spotcheck_B.json']),
    dict(id='PF3', severity='Minor', text='Remediation state is uncommitted: research_baseline/post_hoc_decisions.json is untracked and master_evaluation.csv is modified. Registration times cannot be checked in git; the verdict is bound to the sha256 values in checked_files.',
         evidence=['git status (session start)']),
]
C = {}
C['community-5cb795bbe83fe3d6'] = dict(dataset='AMI test', condition='SDM (Array1-01), only_words reference, official UEM, card 19.9', findings=[
    dict(severity='Info', text=score_text('community-5cb795bbe83fe3d6'), evidence=[E + 'rescore.json']),
    dict(severity='Info', text=f"Reference/UEM: pyannote/AMI-diarization-setup@67c2d53 (= upstream main HEAD) only_words test, 16/16 RTTM and UEM blob-equal, identical to BUTSpeechFIT setup; run test.uem = official UEMs. The authors' own 3.1 hypotheses re-scored on this protocol give {v3['AMI-SDM']['local_der_percent']:.3f} (authors 22.44; total 30713.924 vs 30713.92). Against the authors' 2024 AMI-SDM Benchmark frame targets: {ami['ami_sdm']['ref_frames_differing_total']} reference and {ami['ami_sdm']['uem_frames_differing_total']} UEM frames differ; posteriors of the authors' checkpoint on the local audio match theirs (max per-file mean |diff| {ami['ami_sdm']['out0_mean_abs_max']:.1e}), so the input audio is the benchmark's. Local WAV sha256 equal the package's Edinburgh/OpenSLR records (32/32). No post-hoc decision.",
         evidence=[E + 'reference_provenance.json', E + 'v3_reference_check.json', E + 'ami_posterior_check.json', E + 'input_hashes.json']),
    dict(severity='Minor', text='See common findings CF1-CF5. AMI runs predate the native-trace hook, so the in-memory components are available only via the official CSV; the RTTM re-score agrees within 0.001.', evidence=[E + 'rescore.json'])])
C['community-8e1bef951990a094'] = dict(dataset='AMI test', condition='IHM (Mix-Headset), only_words reference, official UEM, card 17.0', findings=[
    dict(severity='Info', text=score_text('community-8e1bef951990a094'), evidence=[E + 'rescore.json']),
    dict(severity='Info', text=f"Reference/UEM as for SDM (16/16 blob-equal). The authors' 3.1 hypotheses re-scored give {v3['AMI']['local_der_percent']:.3f} (authors 18.80). Against the 2024 AMI Benchmark frame targets: {ami['ami']['ref_frames_differing_total']} reference and {ami['ami']['uem_frames_differing_total']} UEM frames differ; posterior match max per-file mean |diff| {ami['ami']['out0_mean_abs_max']:.1e}. No post-hoc decision.",
         evidence=[E + 'reference_provenance.json', E + 'v3_reference_check.json', E + 'ami_posterior_check.json']),
    dict(severity='Minor', text='See CF1-CF5; no native traces (as SDM).', evidence=[E + 'rescore.json'])])
ps = post['aishell_summary']['posteriors']
C['community-c41aa5b7317d1f6c'] = dict(dataset='AISHELL-4 test', condition='channel index 0 of the 8-channel FLAC, TextGrid RTTM, whole-file UEM, card 11.7', findings=[
    dict(severity='Info', text=score_text('community-c41aa5b7317d1f6c'), evidence=[E + 'rescore.json']),
    dict(severity='Info', text=f"Input definition (post-hoc decision community-aishell4-channel0) verified independently. The posteriors of the authors' checkpoint (sha256 cf1c35fd = HF LFS oid) on local channel 0 match the published AISHELL.SpeakerDiarization.Benchmark posteriors on 20/20 files (median mean |diff| {ps['channel_0']['median_mean_abs']:.1e}); channel 1 ({ps['channel_1']['median_mean_abs']:.1e}) and the downmix ({ps['downmix_mean']['median_mean_abs']:.1e}) do not. Reference and UEM frame targets are identical on 20/20 files. The references are blob-equal to HF AISHELL/AISHELL-4@aada727 (20/20), and the FLAC sha256 equal the lock (= HF). The authors' 3.1 hypotheses re-scored give {v3['AISHELL']['local_der_percent']:.3f} (authors 12.22). The decision is disclosed (register, master post_hoc_decisions, card); the master metric_notes omit the earlier downmix value 11.211, which the card states.",
         evidence=[E + 'posterior_check.json', E + 'reference_provenance.json', E + 'input_hashes.json', E + 'v3_reference_check.json']),
    dict(severity='Minor', text="Run A's inputs were rerouted mid-run and this is not disclosed. At 21:27, while A (pid 515235, started 18:18 on 8-channel FLAC plus database.yml channel 0) was running, an external step re-pointed protocol/audio links for the 12 not-yet-processed recordings to decoded channel-0 WAVs (named .flac). A's protocol.json still says seekable_microphone1=false. B read staged mono WAVs for all 20. So the official multichannel read path ran on only 8/20 recordings. Shown output-neutral on the whole condition here: channel-0 int16 PCM of each FLAC equals A's routed WAV (12/12) and B's staged PCM (20/20), and the 8 FLAC-path RTTMs of A are byte-identical to B's.",
         evidence=['.artifacts/outputs/community-benchmark-aishell4/microphone1-transport.json', E + 'input_hashes.json', E + 'rescore.json']),
    dict(severity='Minor', text='See CF1-CF5.', evidence=[])])
pa = post['alimeeting_summary']['posteriors']
C['community-0b2c8acfb33d9a64'] = dict(dataset='AliMeeting test (Test_Ali far)', condition='channel index 1 of the 8-channel originals, DiariZen-converted RTTM, whole-file UEM, card 20.3', findings=[
    dict(severity='Info', text=score_text('community-0b2c8acfb33d9a64'), evidence=[E + 'rescore.json']),
    dict(severity='Info', text=f"Input definition (community-alimeeting-channel1) verified independently: channel index 1 reproduces the published AliMeeting.SpeakerDiarization.Benchmark posteriors on 20/20 meetings (median mean |diff| {pa['channel_1']['median_mean_abs']:.1e}); channel 0 ({pa['channel_0']['median_mean_abs']:.1e}) and the downmix ({pa['downmix_mean']['median_mean_abs']:.1e}) do not. Reference and UEM frame targets are identical 20/20. The authors' 3.1 hypotheses re-scored give {v3['AliMeeting']['local_der_percent']:.3f} (authors 24.38). Disclosed in the register, master and card.",
         evidence=[E + 'posterior_check.json', E + 'v3_reference_check.json']),
    dict(severity='Minor', text='The reference is a third-party conversion (DiariZen recipe RTTM, blob-equal at DiariZen 844f5555, split per meeting exactly), not an AliMeeting release file. It agrees with both the authors\' 2023 per-file evaluation and their 2024 frame targets. Its numeric speaker labels collide with unmapped hypothesis labels when the output is written to RTTM, so the RTTM re-score is +0.0011 above the official in-memory value; both are in tolerance. The official naming is CONFLICTING: "channel 1" is index 1 here but index 0 for AISHELL-4. The posteriors settle it. The runner version that ran is uncommitted (CF3).',
         evidence=[E + 'reference_provenance.json', E + 'rescore.json', '.artifacts/docs/pyannote-powerset-readme.md:40-41']),
    dict(severity='Minor', text='See CF1-CF5.', evidence=[])])
C['community-1d8d94a1a012022e'] = dict(dataset='VoxConverse v0.3 test', condition='publisher WAV, joonson/voxconverse test RTTM, whole-file UEM, card 11.2', findings=[
    dict(severity='Info', text=score_text('community-1d8d94a1a012022e'), evidence=[E + 'rescore.json']),
    dict(severity='Info', text=f"References: 232/232 blob-equal to joonson/voxconverse@24bf60be (= upstream master HEAD) test/. The authors' 3.1 hypotheses re-scored give {v3['VoxConverse']['local_der_percent']:.3f} (authors 11.29). No post-hoc decision.",
         evidence=[E + 'reference_provenance.json', E + 'gh_voxconverse_tree.json', E + 'v3_reference_check.json']),
    dict(severity='Minor', text=f"The protocol is not byte-identical to the authors' benchmark. Against the 2024 VoxConverse Benchmark frame targets, label counts agree 232/232, but the UEM differs by up to 4 frames (17 ms each) at file ends in {232 - vox['files_uem_identical']} files, reference frames differ in {232 - vox['files_ref_identical']} files ({vox['ref_diff']} frames, only where the UEM differs), and {vox['chunk_count_diff']} files differ in chunk count. Against the 2023 evaluation, total reference speech is 144790.61 s vs 144788.60 s. Cause: slightly different audio durations. Impact on DER is well below 0.01 pp against a 0.057 margin. The audio itself was not checked against the authors' posteriors or the publisher (not a GitHub/HF host). Its sha256 equal the package's publisher-zip record 232/232, and the files are links into /home/yereum/baseline-backup-20261125-zHoBz4/relocated-original/data_external/beyond_voxconverse/test/.",
         evidence=[E + 'vox_reference_check.json', E + 'v3_reference_check.json', E + 'input_hashes.json']),
    dict(severity='Minor', text='B is stitched: 99/232 recordings come from three interrupted env-B CPU attempts, rebuilt by the local resume wrapper, and 133 were inferred on GPU. Verified exact: all 99 final RTTMs and native traces equal the prior raw attempt files, and every prior attempt ran env B. A and B differ on 2 files (mxduo, wprog; both CPU-run in B). The master and card do not mention the stitching (only score.json does).',
         evidence=[E + 'vox_resume_check.json', '.artifacts/outputs/community-benchmark-independent-voxconverse/raw-resumption.json']),
    dict(severity='Minor', text='See CF1-CF5.', evidence=[])])
pv = post['ava_summary']['posteriors']
C['community-27fdb75882f746ef'] = dict(dataset='AVA-AVD test', condition='54 five-minute excerpts cut by container timestamp, AVA-AVD RTTM shifted by 900/1200/1500 s, UEM [0,300], card 44.6', findings=[
    dict(severity='Info', text=score_text('community-27fdb75882f746ef'), evidence=[E + 'rescore.json']),
    dict(severity='Info', text=f"Input definition (community-ava-excerpts) verified independently. The full published AVA-AVD Benchmark parquet was used (sha256 = HF LFS oid b6144176). The timestamp-cut excerpts reproduce the authors' posteriors on 54/54 files (median mean |diff| {pv['benchmark_excerpt_timestamp_cut']['median_mean_abs']:.1e}, max {pv['benchmark_excerpt_timestamp_cut']['max_mean_abs']:.1e}); the sample-index windows do not (median {pv['fixed_window_sample_index']['median_mean_abs']:.1e}, only {pv['fixed_window_sample_index']['files_below_1e_4']}/54 below 1e-4). Reference and UEM frame targets are identical on 54/54, including speaker columns. The reference equals the local *.original.rttm shifted by the excerpt offset (max 1e-13 s). Disclosed in the register, master and card.",
         evidence=[E + 'posterior_check.json', E + 'reference_provenance.json']),
    dict(severity='Minor', text=f"Against the authors' 2023 3.1 evaluation, per-file totals, false alarm and miss agree (<=8 ms), but confusion differs on 7 files (up to 30.2 s; the 3.1 hypotheses score {v3['AVA']['local_der_percent']:.2f} here vs 49.96). So the authors' AVA reference speaker labels changed between 2023 and 2024; which state the 2025-09 table used is UNKNOWN (CF1). The official AVA-AVD annotation archive (locks/ava-avd.json, sha256 7358c3b0) is no longer on disk (dangling link), so *.original.rttm could not be re-derived from it here. Provenance rests on the exact match to the authors' 2024 frame targets.",
         evidence=[E + 'v3_reference_check.json', 'locks/ava-avd.json', '.artifacts/data/ava-avd/annotations.tar.gz (dangling symlink)']),
    dict(severity='Minor', text='See CF1-CF5.', evidence=[])])

conds = []
for cid, c in C.items():
    sev = {f['severity'] for f in c['findings']}
    verdict = 'NOT VERIFIED' if sev & {'Critical', 'Major'} else 'VERIFIED'
    conds.append(dict(condition_id=cid, dataset=c['dataset'], condition=c['condition'], card=rs[cid]['published'],
                      measured_A=rs[cid]['A']['score_json'], measured_B=rs[cid]['B']['score_json'], verdict=verdict, findings=c['findings']))
model = 'VERIFIED' if all(c['verdict'] == 'VERIFIED' for c in conds) else 'NOT VERIFIED'
out = dict(auditor='independent re-audit (fresh context)', finished=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
           model='pyannote Community-1 (pyannote-audio a1ed3bb / 4.0.0, pyannote/speaker-diarization-community-1 @3533c8cf)',
           scope='the 6 claimed Strict PASS conditions; RAMC and MSDWild not claimed and not audited',
           conditions=conds, model_verdict=model,
           model_verdict_note=('All six conditions are VERIFIED with only Minor findings at condition level. Package-level PF1 (Major) concerns the '
                               'master table\'s derived "verified" columns, not the reproduction; it must be fixed before those columns are cited as evidence.'),
           common_findings=common, package_findings=package,
           checkpoint=dict(result='8/8 files equal locks/hub.json (sha256, bytes, git blob); 8/8 git blob ids equal the live HF tree at revision 3533c8cf (= current main); LFS pointer blobs pin the weight sha256',
                           evidence=[E + 'checkpoint_check.json', E + 'hf_tree_3533c8c.json']),
           earlier_findings=dict(
               resolved=['D-M2 / M-M1 (RAMC post-hoc reference): RAMC is PROTOCOL_UNVERIFIED and excluded from the six.',
                         'D-minor "inputs redefined after failing scores" (AISHELL-4, AliMeeting, AVA-AVD): the decisions are backed by the authors\' published posteriors and frame targets, verified here, and disclosed. Residual: CF1/CF5.',
                         'D-minor acceptance bound: not adopted; no PASS depends on it (RTTM re-scores within 0.0012 of the in-memory values; in-memory values reproduced exactly).',
                         'D-minor "CLI equals our call": the benchmark module and all 89 pyannote/audio files equal the a1ed3bb blobs in both installs.'],
               not_resolved=['D-M5 circular verified columns: partly (PF1, Major, package level).',
                             'D-minor B shares files with A (CF2), B mixes devices (VoxConverse B, Minor), fresh-sample coverage (PF2), freeze omits executed code (CF3).']),
           findings_md_note='FINDINGS.md was not written: the harness blocks report files for this re-auditor; the structured findings here are complete.',
           checked_files=checked)
(H / 'VERDICT.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
print(model, [(c['dataset'], c['verdict']) for c in conds])
