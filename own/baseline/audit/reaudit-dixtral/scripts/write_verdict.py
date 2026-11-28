"""Assemble VERDICT.json from the re-audit outputs in ../out (no package tool is run)."""
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE/'out'
R = '.artifacts/outputs'
J = lambda n: json.loads((OUT/n).read_text())
runs, dp, env, cfg = J('runs_recheck.json'), J('datapath_recheck.json'), J('env_check.json'), J('config_compare.json')
pad, part, fresh = J('padded_rows_errors.json'), J('partner_dependence.json'), J('fresh_sample_0201_recheck.json')
me = J('meeteval_rescore.json')
ids = {'lsmix-1': 'dixtral-d88eefd031f03b50', 'lsmix-2': 'dixtral-654eecffc1a50f62', 'lsmix-3': 'dixtral-dc142421de1c7f08'}
names = {'lsmix-1': 'LibriSpeechMix 1 speaker cpWER', 'lsmix-2': 'LibriSpeechMix 2 speakers cpWER', 'lsmix-3': 'LibriSpeechMix 3 speakers cpWER'}
pub = {'lsmix-1': 2.2, 'lsmix-2': 3.1, 'lsmix-3': 5.6}
A = 'audit/reaudit-dixtral/out/'


def F(sev, text, *ev):
    return dict(severity=sev, text=text, evidence=list(ev))


common = [
    F('Minor', 'Installation B is a second venv with its own torch/torchaudio/triton/CUDA wheels, but 17,581 other installed files '
               f"({env['A_B_shared_bytes']/1e9:.2f} of {env['A_bytes']/1e9:.2f} GB) are hard links shared with A, and both venvs run the same "
               '/usr/bin/python3.12. RECORD hashes verify for every file in both (0 mismatches), so the shared files are pristine and this '
               'cannot change a result. This is the Dixtral part of the earlier finding M3; it was not remediated (only DiCoW got inode-disjoint '
               'installations). Judgment: rated Minor because the content is verified.', A+'env_check.json'),
    F('Minor', 'Load path differs from the README: the scored runs pass the merged Dixtral_QA folder as model.dixtral_base_model with '
               'dixtral_load_fddt_from=null and +model.skip_reinit=true. The README/qa_ft path instead builds on Voxtral-Mini-3B, adds the DiCoW '
               'FDDT and then calls reinit_from BUT-FIT/Dixtral_QA. Rebuilt on CPU, the two configs differ only in keys with no effect: '
               'architectures, auto_map, forced_decoder_ids (container.py sets it to None), text_config.torch_dtype, and the top-level '
               'tie_word_embeddings. The tie flag that transformers 4.55 actually reads (text_config) is False in both. tekken.json, the '
               'preprocessor config and the generation token IDs are byte-identical. The README path logs "<All keys matched successfully>", so '
               'every weight comes from Dixtral_QA. On 96 recordings (64 LibriSpeechMix-2, 2 NOTSOFAR) the README command gives byte-identical '
               'files. The load path does not change outputs.',
      A+'config_compare.json', 'evidence/inputs/dixtral-readme-command-check.json', 'evidence/inputs/dixtral-readme-command-check-fresh-sample-20261129-0201.json'),
    F('Minor', 'UNKNOWN provenance: which code version produced the paper numbers is not stated. The release\'s get_stno_mask differs from the '
               'code at weight-upload time (861d565... -> 088c3fa...), and the pinned release 5f5a57f is what was evaluated. Context outside the '
               'scope: the same Table 3 row does not reproduce on NOTSOFAR-1 (25.677 vs 24.3) or AMI SDM (19.685 vs 19.4) with this '
               'code, checkpoint and runtime.', 'evidence/inputs/dixtral-lsmix-1-mask-history-full.json', 'master_evaluation.csv'),
    F('Minor', 'CONFLICTING documentation, no effect on the protocol. README.md:203-204 calls `+decode=qa_ft` "QA decode with GT diarization", '
               'but configs/decode/qa_ft.yaml:2-8 inherits /decode/w_lora (ASR eval cutsets, including librispeechmix test-clean-1/2/3mix at '
               'w_lora.yaml:19-21) and only sets reinit_from BUT-FIT/Dixtral_QA. The QA evaluator is configs/decode_qa/qa_ft.yaml. The '
               'README.md:97-98 run modes `+train=dec_gt` and `dec_gt_qa` do not exist. The match "Table 3 QA+Summ ft = BUT-FIT/Dixtral_QA" '
               'is an inference, not a statement: README.md:24 says "Q/A finetunned variant", the paper caption says "further fine-tuned for '
               'summarization and question answering", and configs/train_qa/dixtral_ft.yaml fine-tunes BUT-FIT/Dixtral. The inference is '
               'consistent with the near-exact numbers.',
      '.artifacts/src/dixtral/README.md', '.artifacts/src/dixtral/configs/decode/qa_ft.yaml'),
    F('Minor', 'Each of A and B ran 82 separate main.py processes per condition, one per 32-cut group, and each group ends at an even '
               'speaker-input count. The protocol rule "one process per whole condition" was registered for DiCoW only. The launcher control '
               'reproduces every file with 8 shard processes of 326-328 cuts each, so grouping has no effect.',
      'tools/run_dixtral_asr.py', 'tools/native_speaker_batches.py', A+'runs_recheck.json'),
    F('Minor', 'These launcher-equivalence steps were checked by reading code only, not measured: (i) each rank\'s model on cuda:LOCAL_RANK '
               'with the bf16 cast (trainer evaluation_loop; the stub only shows the bf16 cast, on CPU); (ii) the NCCL all_gather_into_tensor '
               'gather (gloo all_gather was measured; both concatenate in rank order); (iii) broadcast_object_list over NCCL; (iv) cross-process '
               '-100 padding of real-length generations (stub lengths only; process_session maps -100 to pad, evaluation.py:191, as the '
               'single-process nested_concat padding already needs); (v) agreement between 8 distinct GPUs of one type. None is specific to '
               'these splits, and none can be measured on one 16 GB GPU.', '.artifacts/src/dixtral/src/utils/evaluation.py', A+'datapath_recheck.json'),
]


def cond(k):
    a, b, ab, ctl, d = runs[k]['A'], runs[k]['B'], runs[k]['A_vs_B'], runs[k]['control'], dp[k]
    ok_ctl_ref = all(x['reference_equals_cpu_datapath_shard'] and x['shard_rule_ok'] for r in ctl['ranks'] for x in r['attempts'])
    fs = [
        F('Info', f"Score recomputed from the stored per-session ref.json/tcp_wer_hyp.json: A {a['my_cp_errors']}/{a['my_cp_length']} = "
                  f"{a['my_cpwer']!r}, B {b['my_cp_errors']}/{b['my_cp_length']} = {b['my_cpwer']!r}, with an own Levenshtein + "
                  f"speaker-permutation cpWER, and identically with meeteval {me.get('meeteval')}. Both equal master and score.json. "
                  f"|diff| = {abs(a['my_cpwer']-pub[k]):.5f} <= 0.10. {a['sessions']} of 2620 sessions, every manifest recording once.",
          A+'runs_recheck.json', A+'meeteval_rescore.json'),
        F('Info', f"A and B are separate runs. Interpreters: {a['pythons'][0]} and {b['pythons'][0]}. A decoded "
                  f"{time.strftime('%m-%d %H:%M', time.localtime(a['decode_window'][0]))}-{time.strftime('%H:%M', time.localtime(a['decode_window'][1]))}, "
                  f"B {time.strftime('%m-%d %H:%M', time.localtime(b['decode_window'][0]))}-{time.strftime('%H:%M', time.localtime(b['decode_window'][1]))}. "
                  f"Each side has 82 distinct logs (none identical), and the two sides share 0 output inodes. B is byte-identical to A on "
                  f"{ab['files_identical_sessions']}/{ab['sessions']} sessions (all 3 files per session, plus the CSV rows). "
                  f"source_modified=False in all 82+82 groups. Each group's Hydra config differs from the official base+w_lora+qa_ft only in "
                  f"cutset/output paths, base model path, fddt null, skip_reinit, save_visualizations=false and report_to=[].",
          A+'ab_separation.json', A+'hydra_compose_check.json'),
        F('Info', f"Data path (a), re-run from the raw records: 8 distinct torchrun ranks (WORLD_SIZE 8, gloo, BatchSamplerShard even_batches, "
                  f"SequentialSampler). Each rank r at step s gets global pair s*8+r of consecutive speaker inputs, {d['steps_per_rank']} steps "
                  f"per rank. The {len(d['padding_batches'])} even_batches padding batches are copies of the first pairs. All "
                  f"{d['real_batches_total']} real batches have byte-identical collated and generate() input tensors in exactly one control "
                  f"shard, and the control decodes no other batch. Gathered rows are ordered step/rank/slot, and first-occurrence dedupe "
                  f"gives dataset order with 0 rows from padding. All 2620 final per-session files of the real 8-process run equal the "
                  f"union of the 8 control shards.", A+'datapath_recheck.json'),
        F('Info', f"GPU control (b): the 8 shard decodes are official code with the pinned runtime, source_modified=False and fresh folders. "
                  f"Every shard reference.jsonl.gz decompresses to the bytes of the CPU check's shard: {ok_ctl_ref}. "
                  f"{ctl['sessions_completed_once']} sessions, each exactly once. All files of every completed shard are byte-identical "
                  f"to A's (recomputed SHA-256): {ctl['all_completed_files_identical_to_A']}.", A+'runs_recheck.json'),
    ]
    if k == 'lsmix-1':
        fs += [
            F('Minor', 'UNKNOWN input order. The official preparation (mt-asr-data-prep -> lhotse prepare_librispeechmix --num-jobs 4) writes '
                       'cuts in worker-completion order. Two regenerations agree on content but not on order (package evidence: 1196/2620 same '
                       'positions; frozen manifest vs regenerations 0). LSMix-1 pairs two different cuts per batch, so the authors\' '
                       f"pairing cannot be known. {part[k]['batches_unequal_prompt_length']}/1310 batches pair a >30 s utterance with a "
                       f"shorter one, which gets a right-padded prompt. Those {pad[k]['sessions_with_a_right_padded_input']} sessions hold "
                       f"{pad[k]['their_errors']} errors in {pad[k]['their_words']} words, against a margin of {pad[k]['margin_errors_to_tolerance']} "
                       'errors to the tolerance. Partner effects in equal-shape batches were not measured. This is disclosed in REPORT.md:283 in '
                       'the DiCoW context but not in the Dixtral row. Judgment: rated Minor.',
              'evidence/inputs/dicow-librispeechmix-preparation-order.json', A+'partner_dependence.json', A+'padded_rows_errors.json'),
            F('Minor', 'Control rank-0 attempt-001 has no completed.json: it was stopped by the interpreter-path check (PROTOCOL.md:314-316) '
                       'and re-run as attempt-002. Its 328 sessions are also byte-identical to A, so nothing was selected. B group-01984 '
                       'attempt-001 failed with CUDA OOM (the GPU was shared) and attempt-002 completed. No partial output is used.',
              f'{R}/dixtral-launcher-control-dixtral-asr-torch210-lsmix-1-primary/rank-0', f'{R}/dixtral-asr-torch210-lsmix-1-independent/group-01984'),
            F('Minor', 'No fresh sample covers LSMix-1: fresh-sample-check-20261129-0201 covers LSMix-2 only. The launcher control is itself a '
                       'new full-split decode, from new folders at 11-28 23:33-23:47, byte-identical to A. B started before A, which is '
                       'harmless and was noted in the earlier audit.', 'evidence/inputs/fresh-sample-check-20261129-0201.json'),
        ]
    if k == 'lsmix-2':
        fs += [
            F('Info', 'Input order cannot matter here: every batch is the two speakers of one cut (0 cross-cut batches, 0 unequal prompt lengths).',
              A+'partner_dependence.json'),
            F('Minor', 'For LSMix-2 and LSMix-3 the control\'s "rank p" shards (pairs of CUTS dealt round-robin) are not the real ranks\' '
                       'assignments (pairs of speaker INPUTS): per_rank_assignment_identical is False. The control decodes a different '
                       'partition with identical batch compositions, so the claim "decodes each of the 8 rank shards" is inexact. Equivalence '
                       'still follows, because outputs are shown to depend only on batch composition. The tool docstring is wrong on this point.',
              'tools/dixtral_launcher_control.py', 'evidence/inputs/dixtral-torchrun-datapath-lsmix-2.json'),
            F('Minor', f"Fresh sample 02:01 (newest file containing dixtral): a real new decode through the official README command, in a new "
                       f"folder, 32/32 steps, model loads logged. {fresh['identical']}/{fresh['stored_files']} files are byte-identical to "
                       f"stored A group-00032, and the bound completed.json SHA-256 (182cf134...) matches. Coverage is 32 recordings (1.2%), in "
                       f"installation A only, and it is the same group as the 11-28 17:47 sample, not a newly drawn one.",
              'evidence/inputs/fresh-sample-check-20261129-0201.json', A+'fresh_sample_0201_recheck.json'),
        ]
    if k == 'lsmix-3':
        fs += [
            F('Minor', f"UNKNOWN input order (as for LSMix-1). {part[k]['cross_cut_batches']} batches cross cut boundaries, and "
                       f"{part[k]['batches_unequal_prompt_length']} have a right-padded prompt. The affected sessions hold "
                       f"{pad[k]['their_errors']} errors in {pad[k]['their_words']} words, against a margin of "
                       f"{pad[k]['margin_errors_to_tolerance']} errors. Judgment: rated Minor.",
              'evidence/inputs/dicow-librispeechmix-preparation-order.json', A+'partner_dependence.json', A+'padded_rows_errors.json'),
            F('Minor', 'Control shards are not the real rank assignment (see LSMix-2). The batch compositions are identical.',
              'evidence/inputs/dixtral-torchrun-datapath-lsmix-3.json'),
            F('Minor', 'master_evaluation.csv (written 01:36:55) still lists this condition as PROVISIONAL, with audit_verdict PROVISIONAL and '
                       'dataset_verified/protocol_verified "unverified", because the LSMix-3 control finished at 01:59. The table is stale '
                       'against the evidence. It was not regenerated here.', 'master_evaluation.csv',
              'evidence/inputs/dixtral-launcher-control-dixtral-asr-torch210-lsmix-3-primary.json'),
            F('Minor', 'No fresh sample covers LSMix-3. The launcher control is a new full-split decode, from new folders at 11-29 00:23-01:59, '
                       'byte-identical to A.', 'evidence/inputs/fresh-sample-check-20261129-0201.json'),
        ]
    return dict(condition_id=ids[k], dataset=names[k].replace(' cpWER', '') + ' (test-clean, 2620 recordings)',
                condition='Table 3, row "QA+Summ ft", oracle diarization, ' + names[k], published=pub[k],
                measured_A=a['my_cpwer'], measured_B=b['my_cpwer'], verdict='VERIFIED', findings=common + fs)


conds = [cond(k) for k in ['lsmix-1', 'lsmix-2', 'lsmix-3']]
assert all(f['severity'] not in ('Critical', 'Major') for c in conds for f in c['findings'])
package = [
    F('Minor', 'master_evaluation.csv is stale for LSMix-3: it still says PROVISIONAL while its evidence now passes. The claim of 3 Strict '
               'PASS does not match the current master table (2 PASS + 1 PROVISIONAL) until the tables are regenerated.', 'master_evaluation.csv'),
    F('Minor', 'tools/dixtral_torchrun_record.py binds the CPU data-path record to the scored run, but not to the GPU control\'s shard files. '
               'check.py could bind only LSMix-1 (and LSMix-2 shard 0), because the LSMix-2/3 GPU controls ran after it. This re-audit closed the '
               'gap: every control rank of all three splits decodes exactly the shard bytes the CPU check validated.', A+'runs_recheck.json'),
    F('Info', 'Earlier audit (audit/asr/FINDINGS.md), status of its Dixtral findings: M6 (torchrun x8 unsupported) is RESOLVED by (a)+(b)+(c), '
              're-verified here, with the code-reading residue listed. M3 (B shares A\'s files) is NOT RESOLVED for Dixtral (17,581 shared inodes); '
              'it is downgraded to Minor because every file is RECORD-verified. Minor "fresh-sample evidence lacks identical verdict": resolved '
              'for the 02:01 sample (identical=true, stored SHA-256 bound), which covers LSMix-2 only. Minor "README load path on 66 '
              'recordings": 96 recordings plus the static equivalence here, resolved in substance. Minor "STNO mask history": unchanged, UNKNOWN. '
              'Minor "B before A": unchanged, harmless. Minor "runtime.json weights copied from lock": run_dixtral_asr.py hashes the weights at '
              'launch, and the weights re-hashed here equal HF at 83d1ee5.', 'audit/asr/FINDINGS.md'),
    F('Info', 'Verified sources. The paper (arXiv PDF 439f2f35 and ISCA PDF e0df7d3d) has Table 3 "QA+Summ ft" = 24.3 19.4 2.2 3.1 5.6 26.1 '
              '(cpWER %, oracle diarization). The Dixtral checkout equals GitHub 5f5a57f (upstream HEAD) on 62/62 blobs, with no untracked files '
              'and 31/31 cached .pyc compiled from the current sources. Checkpoint: 11/11 files match HF BUT-FIT/Dixtral_QA @ 83d1ee5 (main) by '
              'size/blob/LFS sha256. Both runtimes: versions = requirements.txt, torch/torchaudio 2.10.0+cu128 = the lock, 0 RECORD mismatches. '
              'Manifests: SHA-256 = protocol, and 2620/2620 match the official LibriSpeechMix lists @ 869aa26 (= GitHub) on IDs, offsets, '
              'speakers, texts and durations. 2712 LibriSpeech files match their hashes from an archive whose md5 equals OpenSLR\'s live value.',
      A+'checkpoint_vs_hf.json', A+'source_vs_github.json', A+'pyc_check.json', A+'env_check.json', A+'manifest_vs_list.json', A+'librispeech_audio_check.json'),
]
checked = J('checked_files.json')
for line in (OUT/'checkpoint_sha256.txt').read_text().splitlines():
    h, f = line.split()
    checked['.artifacts/models/dixtral/'+f] = h
for f in sorted(OUT.iterdir()):
    checked[A+f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
for f in sorted((HERE/'scripts').iterdir()):
    if f.suffix == '.py':
        checked['audit/reaudit-dixtral/scripts/'+f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
verdict = dict(
    auditor='independent re-audit (fresh context)',
    finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    model='dixtral',
    scope='Dixtral (BUTSpeechFIT/Dixtral @ 5f5a57f, BUT-FIT/Dixtral_QA @ 83d1ee5), paper Table 3 row "QA+Summ ft", oracle diarization, '
          'LibriSpeechMix test-clean 1/2/3 speakers, cpWER. Installations A (dixtral-torch210-1000) and B (-independent), the launcher '
          'equivalence (a) CPU 8-process torchrun data path, (b) GPU rank-shard control, (c) B = A, and the newest fresh sample. '
          'Read-only, CPU only, nice 19. No GPU, lock, systemd or table tool was used.',
    conditions=conds,
    model_verdict='VERIFIED',
    model_verdict_reason='All 3 conditions VERIFIED with no Critical or Major finding. The launcher deviation is covered by measurement '
                         'except the GPU/NCCL-specific steps listed, which rest on code reading.',
    package_findings=package,
    fresh_sample=dict(newest_with_dixtral='evidence/inputs/fresh-sample-check-20261129-0201.json', written='2026-11-29 02:01:48 KST',
                      covers='LibriSpeechMix 2 speakers group-00032 (32 recordings), installation A, README command',
                      lsmix_1='not covered', lsmix_3='not covered', newer_file_seen_at_finish=False),
    findings_md='not written: the harness refuses report files, so every finding is in this JSON',
    summary=dict(
        spec='Table 3 QA+Summ ft = 24.3/19.4/2.2/3.1/5.6/26.1 in both PDFs. +decode=qa_ft = w_lora ASR eval sets + reinit_from Dixtral_QA. '
             'Batch 2, whisper_nsf, meeteval cpwer summed errors/length. Full 2620 per split. The input order of the official manifest '
             'preparation is UNKNOWN and non-deterministic (it matters for LSMix-1/3, not LSMix-2).',
        code_checkpoint_runtime='GitHub 5f5a57f 62/62 blobs; 31/31 .pyc consistent; HF Dixtral_QA@83d1ee5 11/11 files; both venvs match '
             'requirements + lock, 0 RECORD mismatches; B shares 17,581 hard-linked files with A.',
        launcher='(a) re-verified from raw records: round robin of input pairs, padding = first pairs, identical tensors, first-occurrence '
             'dedupe, identical files. (b) every GPU shard = the CPU-validated shard bytes, all 2620 decoded once, byte-identical to A. (c) B = A '
             '2620/2620. Code reading only: cuda:LOCAL_RANK placement, NCCL gather/broadcast, real-length cross-process padding, 8-GPU agreement. '
             'Judgment: sufficient.',
        scores='Own cpWER and meeteval 0.4.2 reproduce master exactly (1144/53116, 3296/106232, 8930/159348) for A and B.',
        fresh_sample='fresh-sample-check-20261129-0201: LSMix-2 group-00032, 96/96 identical, real decode; LSMix-1/3 not covered '
             '(the full-split launcher controls are new decodes, identical).',
        earlier_audit='M6 resolved; M3 (Dixtral) not resolved, rated Minor; the other Dixtral minors resolved or unchanged as listed.'),
    checked_files=checked,
)
(HERE/'VERDICT.json').write_text(json.dumps(verdict, indent=1, ensure_ascii=False)+'\n')
print('written', len(checked), 'files hashed')
