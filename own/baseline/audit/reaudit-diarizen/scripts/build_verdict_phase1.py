"""Write audit/reaudit-diarizen/VERDICT_PHASE1.json from this audit's own outputs (out/*.json). Phase 1 = everything that does not
depend on the unfinished batch-32 runs. Usage: python3 -I build_verdict_phase1.py <baseline dir>"""
import csv, datetime, json, sys
from pathlib import Path
base = Path(sys.argv[1]); A = base / 'audit/reaudit-diarizen'; O = A / 'out'
J = lambda name: json.loads((O / name).read_text())
env, ckpt, refs, nsf = J('env_check.json'), J('checkpoint_check.json'), J('reference_check.json'), J('nsf_reference_check.json')
rescore, withdrawn, table1 = J('rescore_b32_finished.json'), J('rescore_withdrawn.json'), J('table1_check.json')
ami_in, ali_in, msd_in = J('ami_edinburgh_check.json'), J('alimeeting_input_check.json'), J('msdwild_input_check.json')
vox_in = J('voxconverse_input_check.json') if (O / 'voxconverse_input_check.json').is_file() else None
tree_dz, tree_ds, tree_cu = J('git_tree_diarizen.json'), J('git_tree_dscore.json'), J('git_tree_chime_utils.json')
registry = json.loads((A / 'reference_registry.json').read_text())
master = {r['condition_id']: r for r in csv.DictReader((base / 'master_evaluation.csv').open()) if r['model'] == 'diarizen'}
R = '.artifacts'
EV = lambda *names: [f'audit/reaudit-diarizen/out/{n}' for n in names]

SCORER = ("release dscore (nryant/dscore @e02f949, the DiariZen 844f5555 submodule; tree verified) score.py with --collar 0 "
          "(recipes/diar_ssl/run_stage.sh:40,88-91; README.md:61 'DER is evaluated without applying a collar'; paper arXiv 2506.18623v3 "
          "Sec. III-B 'DER without collar on all datasets except CHiME-6' (audit/machinery/papers/diarizen.txt:320) and Table VIII caption (:591)); overlap "
          "scored (no --ignore_overlaps; dscore score.py:44-49); no UEM file (run_stage.sh:88-91 passes none, so score.py:283 gen_uem = per-file "
          "union of reference and system extents; the release's all.uem files are not used). Runner: recipes/ami.py:259-266, the same "
          "command plus --n_digits 15 (print precision only, score.py:244,307).")
SCORER_INFERRED = (" The release has no scoring command for this corpus (run_stage.sh:71 covers AMI, AliMeeting, AISHELL-4 only); applying the same "
                   "dscore call without UEM rests on the paper's 'DER without collar on all datasets' (judgment, see CF7).")

def pub_cite(ckpt_key, row_s80, row_v2, card_line_s80, card_line_v2):
    return (f"README.md:{row_s80} (DiariZen-Large-s80 / -s80-v2 columns), hub card {'diarizen' if ckpt_key == 's80' else 'diarizen-v2'}/README.md:"
            f"{card_line_s80 if ckpt_key == 's80' else card_line_v2}, paper Table VIII row "
            f"{'WavLM Large 80% 16s/16s (audit/machinery/papers/diarizen.txt:606)' if ckpt_key == 's80' else 'w/ 4spk overlap powerset (audit/machinery/papers/diarizen.txt:607)'}")

cond_defs = [
    # (id, ckpt, dataset key, rescore folder A, readme line, card lines s80/v2)
    ('diarizen-8878afb709642b6b', 's80', 'AMI', 67, 50, 49),
    ('diarizen-50eaf369e536ddcf', 'v2', 'AMI', 67, 50, 49),
    ('diarizen-c974c47d6fab8530', 's80', 'AliMeeting', 69, 52, 51),
    ('diarizen-0f150b3490dce9dd', 'v2', 'AliMeeting', 69, 52, 51),
    ('diarizen-78a4ce8d8481d42e', 's80', 'NSF', 70, 53, 52),
    ('diarizen-f882feabec301b59', 'v2', 'NSF', 70, 53, 52),
    ('diarizen-da4e60704457a230', 's80', 'MSDWild', 71, 54, 53),
    ('diarizen-0e9bcda28c7eaad8', 'v2', 'MSDWild', 71, 54, 53),
    ('diarizen-bdc93d8fbbed3b9c', 's80', 'VoxConverse', 74, 57, 56),
    ('diarizen-f739a234ab8de457', 'v2', 'VoxConverse', 74, 57, 56),
]
corpus_mode = dict(AMI='sdm', AliMeeting='alimeeting', NSF='nsf', MSDWild='msdwild', VoxConverse='voxconverse')
reg_by_corpus = {}
for sha, e in registry['references'].items():
    for c, key in (('AMI', '/AMI/rttm'), ('AliMeeting', '/AliMeeting/rttm'), ('MSDWild', 'MSDWILD'), ('VoxConverse', 'joonson/voxconverse'), ('NSF', 'NOTSOFAR')):
        if key in e['source']:
            reg_by_corpus[c] = sha

def spec(c, ck):
    t = table1
    if c == 'AMI':
        return dict(input="Array1-01 (SDM): paper 'for AMI and AliMeeting, we consistently use the first channel from the first far-field microphone "
                          "array' (audit/machinery/papers/diarizen.txt:274-275); README.md:67 'AMI-SDM'; the release's wav.scp names no channel (test/AMI/wav.scp). "
                          "The pipeline also keeps channel 0 only (diarizen/pipelines/inference.py:128).",
                    recordings="16 meetings = DiariZen test/AMI/wav.scp = pyannote AMI-diarization-setup lists/test.meetings.txt; Table I 16 / 3-4 spk / 9.1 h "
                               f"(measured {t['AMI']['recs']} / {t['AMI']['spk']} / {t['AMI']['hours']} h)",
                    reference="DiariZen recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AMI/rttm @844f5555 (= pyannote only_words test turns)",
                    uem='none (dscore gen_uem)', collar='0', scorer=SCORER, status='VERIFIED')
    if c == 'AliMeeting':
        return dict(input="Test_Ali_far, first channel of the 8-channel far-field array: paper (audit/machinery/papers/diarizen.txt:274-275); README.md:69 'AliMeeting far' "
                          "(no conversion is documented, unlike AISHELL-4 README.md:59); inference.py:128 keeps channel 0 of any multi-channel input.",
                    recordings=f"20 meetings = DiariZen test/AliMeeting/wav.scp; Table I 20 / 2-4 / 10.8 h (measured {t['AliMeeting']['recs']} / "
                               f"{t['AliMeeting']['spk']} / {t['AliMeeting']['hours']} h)",
                    reference="DiariZen recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/rttm @844f5555",
                    uem='none (dscore gen_uem)', collar='0', scorer=SCORER, status='VERIFIED')
    if c == 'NSF':
        return dict(input="single-channel devices only: README.md:60 ('only single-channel recordings, e.g. sc_plaza_0, sc_rockfall_0'); paper 'we follow the "
                          "official single-channel track condition' (audit/machinery/papers/diarizen.txt:238-239, footnote 3 = CHiME-8 task 2 data page); ch0.wav of each "
                          "sc_<device> folder (the SC devices are single-channel).",
                    recordings=("160 = both SC devices of the 80 meetings of microsoft/NOTSOFAR eval_set/240629.1_eval_small_with_GT (every meeting has exactly "
                                f"2 SC devices); Table I 160 / 3-7 / 16.7 h (measured {t['NOTSOFAR-1 SC']['recs']} / {t['NOTSOFAR-1 SC']['spk']} / "
                                f"{t['NOTSOFAR-1 SC']['hours']} h). The release does not name the eval version; eval_small (= chime-utils 'eval', "
                                "chime_utils/dgen/notsofar1.py:65-67) is inferred from the count: 240825.1_eval_full_with_GT has 129 meetings."),
                    reference=("UNKNOWN in the release: DiariZen publishes no NOTSOFAR-1 test RTTM (recipes/diar_ssl/data/NSF has train_sc and dev_sc only). "
                               "Scored reference = CHiME-8 normalization of the official annotations (post-hoc decision diarizen-nsf-challenge-reference)."),
                    uem='none (dscore gen_uem)', collar='0', scorer=SCORER + SCORER_INFERRED, status='UNKNOWN reference (reconstructed; judgment-dependent)')
    if c == 'MSDWild':
        return dict(input="the official few.val WAVs (single channel, 16 kHz)",
                    recordings=(f"490 = the recordings of the official rttms/few.val.rttm; paper 'official partition few.train/many.val/few.val as train/dev/test' "
                                f"(audit/machinery/papers/diarizen.txt:239-241); README.md:71 names no split. Table I 490 / 2-4 / 9.9 h (measured {t['MSDWild few.val']['recs']} / "
                                f"{t['MSDWild few.val']['spk']} / {t['MSDWild few.val']['hours']} h)"),
                    reference="X-LANCE/MSDWILD @b9f97946 (master HEAD) rttms/few.val.rttm, regrouped by recording (same lines)",
                    uem='none (dscore gen_uem)', collar='0', scorer=SCORER + SCORER_INFERRED, status='VERIFIED (split from the paper; scorer inferred)')
    if c == 'VoxConverse':
        return dict(input="the publisher's test WAVs (voxconverse_test_wav.zip), single channel",
                    recordings=(f"232 test files; paper 'we use the latest annotations from Version 0.3' with footnote 4 = github.com/joonson/voxconverse/tree/master "
                                f"(audit/machinery/papers/diarizen.txt:243-244); upstream README: master = v0.3. Table I 232 / 1-21 / 43.5 h (measured "
                                f"{t['VoxConverse test']['recs']} / {t['VoxConverse test']['spk']} / {t['VoxConverse test']['hours']} h)"),
                    reference="joonson/voxconverse @24bf60be (master HEAD = v0.3) test/*.rttm (232), concatenated",
                    uem='none (dscore gen_uem)', collar='0', scorer=SCORER + SCORER_INFERRED, status='VERIFIED (scorer inferred)')

conditions = []
for cid, ck, c, rl, cl80, clv2 in cond_defs:
    m = master[cid]
    mode = corpus_mode[c]
    model = 'diarizen' if ck == 's80' else 'diarizen-v2'
    fa, fb = f'{model}-b32-{mode}', f'{model}-independent-b32-{mode}'
    reg_sha = reg_by_corpus[c]
    verified = [
        f"published {m['published_score']} = {pub_cite(ck, rl, rl, cl80, clv2)}; master published_score agrees",
        f"checkpoint {'BUT-FIT/diarizen-wavlm-large-s80-md @6285693d' if ck == 's80' else 'BUT-FIT/diarizen-wavlm-large-s80-md-v2 @027b3e22'}: every file "
        f"(weights, config.toml, PLDA) equals locks/hub.json and the HF tree at the locked revision (= current hub head); embedding "
        f"pyannote/wespeaker-voxceleb-resnet34-LM @837717dd likewise",
        f"config.toml [inference.args] batch_size = 32 (blob-equal to HF); with no --diarizen-batch, recipes/ami.py:84-95 passes config_parse=None, so "
        f"DiariZenPipeline (inference.py:34-56) uses 32 for segmentation and embedding",
        f"reference: sha256 {reg_sha[:16]}... registered in audit/reaudit-diarizen/reference_registry.json "
        f"({registry['references'][reg_sha]['derivation'][:60]}...)",
    ]
    findings, pending = [], []
    evidence = EV('checkpoint_check.json', 'reference_check.json', 'table1_check.json')
    if c == 'AMI':
        verified.append(f"inputs: the 16 local Array1-01 WAVs are byte-identical (sha256) to the official Edinburgh AMI mirror files "
                        f"({len(ami_in['manifest_equal'])}/16 streamed) and to data/ami/manifest.json")
        evidence += EV('ami_edinburgh_check.json')
    if c == 'AliMeeting':
        ok = sum(bool(v['equals_archive_channel0']) for v in ali_in['files'].values())
        verified.append(f"inputs: data/alimeeting/far/*.flac are mono and equal channel 0 of the official Test_Ali.tar.gz far WAVs sample for sample "
                        f"({ok}/20, archive streamed from {ali_in['archive_url']}; archive member sha256 = manifest original_wav_sha256 20/20). The pipeline "
                        f"would keep exactly this channel from the 8-channel file (inference.py:128), so the input is equivalent by construction.")
        findings.append(dict(severity='Minor', id='F-ALI-MANIFEST',
            text="data/alimeeting/manifest.json describes far/*.flac as 8-channel files with the 8-channel PCM hash, but the scored files are mono "
                 "channel-0 FLACs (symlinks into /home/yereum/baseline-backup-20261125-zHoBz4/snapshot/data_external/alimeeting_test/far, a snapshot "
                 "no package record derives). recipes/ami.py:132-135 only checks that the manifest exists and never hashes the AliMeeting input, so "
                 "recordings.json input_sha256 is self-recorded. Content verified independently here (channel 0 of the official archive, 20/20); "
                 "the package's own channel-0 hashes (evidence/inputs/diarizen-alimeeting-pair.json microphone1_pcm_sha256) agree.",
            evidence=EV('alimeeting_input_check.json', 'alimeeting_archive_hashes.json')))
        evidence += EV('alimeeting_input_check.json')
    if c == 'NSF':
        verified.append(f"inputs: the 160 local sc_*/ch0.wav equal the LFS sha256 of microsoft/NOTSOFAR @ba8fd0f (paths-info, 160/160) and the manifest; the 80 "
                        f"local gt_transcription.json equal the files downloaded from the same revision (80/80)")
        verified.append(f"reference re-derived byte for byte from the official JSON + chime-utils @152882404 CHiME-8 normalization (sha256 "
                        f"{nsf['derived_sha256'][:16]}..., {nsf['turns_kept']}/{nsf['turns_raw']} turns, {nsf['speech_kept_s']}/{nsf['speech_raw_s']} s); "
                        f"DiariZen's released NSF/train_sc/rttm equals the same normalization on "
                        f"{nsf['diarizen_train_sc_vs_official_240501_train']['normalized_time_equal']}/526 sessions (speaker partitions "
                        f"{nsf['diarizen_train_sc_vs_official_240501_train']['normalized_partition_equal']}/526) and the raw annotations on "
                        f"{nsf['diarizen_train_sc_vs_official_240501_train']['raw_time_equal']}/526")
        findings.append(dict(severity='Minor', id='F-NSF-POSTHOC', judgment_dependent=True,
            text="Score-independence judgment of decision diarizen-nsf-challenge-reference: the reference was adopted after the raw-annotation score "
                 "(20.480, outside) was known, so it is post hoc. Its score-independent support is real and was reproduced here from official files: "
                 "DiariZen's own released NOTSOFAR training labels are exactly this CHiME-8 normalization (526/526, raw 0/526), its data lists use "
                 "CHiME-8 session ids and chime8/notsofar1_v2 paths, and the paper follows the CHiME-8 single-channel track. That meets the rule "
                 "(official artifact and code), but the test reference itself is inferred: chime-utils builds single-channel data only for train "
                 "(chime_utils/dgen/notsofar1.py:306-362), so the authors' own SC eval conversion is not public, and DiariZen's dev_sc meetings "
                 "(MTG_30500-30774) are absent from microsoft/NOTSOFAR @ba8fd0f, so the normalization could not be checked on a second released split. "
                 "Keep both NOTSOFAR-1 conditions flagged judgment-dependent (user confirmation), as the card and the master row already do.",
            evidence=EV('nsf_reference_check.json')))
        findings.append(dict(severity='Minor', id='F-NSF-ATTRIBUTION',
            text="The decision record and the card call the converter 'the official microsoft/NOTSOFAR converter'. microsoft/NOTSOFAR @ba8fd0f is the "
                 "Hugging Face dataset holding the annotations and audio; the converter (sha256 1db1b608...) is chimechallenge/chime-utils @152882404 "
                 "chime_utils/dgen/notsofar1.py normalize_notsofar1_annotation, applied by tools/diarizen_nsf_reference.py:94-105 as 'drop entries whose "
                 "chime8-normalized text is empty'. The decision text also lacks the reference's sha256, which is why tools/acceptance_test.py "
                 "provenance() does not match it (it searches the digest in the decision JSON).",
            evidence=['research_baseline/post_hoc_decisions.json', 'research_baseline/BASELINE_CARDS.md'] + EV('nsf_reference_check.json')))
        findings.append(dict(severity='Minor', id='F-NSF-VOLATILE',
            text="The 160 NOTSOFAR input WAVs are symlinks into /run/user/1000/speech-official-audio-cache (tmpfs, cleared on reboot or logout); the "
                 "machine has rebooted on OOM before. The runner asserts every input sha256 (recipes/ami.py:117-125), so loss would stop the run, "
                 "not change it. The NSF batch-32 runs have not started.",
            evidence=EV('nsf_reference_check.json')))
        evidence += EV('nsf_reference_check.json')
    if c == 'MSDWild':
        verified.append(f"inputs: the 490 local WAVs match CRC-32 and size of wav/<uid>.wav in the central directory of the official archive "
                        f"(locks/msdwild-official.json URL; tail fetched by HTTP range, archive size {msd_in['archive_bytes']} = lock) "
                        f"({490 - len(msd_in['local_not_equal_official_crc_size'])}/490); CRC-32 is an integrity check, not a cryptographic one")
        evidence += EV('msdwild_input_check.json')
    if c == 'VoxConverse':
        if vox_in:
            s = vox_in['summary']
            verified.append(f"inputs: the 232 local FLACs decode to the same int16 PCM as the WAV members of the publisher's voxconverse_test_wav.zip "
                            f"(mm.kaist.ac.kr, the publisher's current page; archive MD5 {vox_in['archive_md5']} = the MD5 listed there; the robots.ox.ac.uk URL of the upstream README now redirects to a host that answers 401) ({s['pcm_equal_archive']}/232); "
                            f"FLAC sha256 = manifest lossless_sha256 {s['flac_hash_equal_manifest']}/232")
            evidence += EV('voxconverse_input_check.json')
        else:
            pending.append('inputs against the publisher archive (stream not finished)')
        findings.append(dict(severity='Info', id='F-VOX-REFTXT',
            text="Each VoxConverse folder writes its own reference.txt at scoring time (recipes/ami.py:244-247). The registered sha256 "
                 f"{reg_sha[:16]}... is the exact derivation; the earlier batch-4 folders hold the same bytes. The batch-32 folders' copies must be "
                 "compared with it in phase 2.", evidence=EV('reference_check.json')))
    # finished runs
    for side, folder in (('A', fa), ('B', fb)):
        r = rescore.get(folder)
        if r:
            log = (base / '.artifacts/logs' / (folder + '.log')).read_text(errors='replace')
            batches = sorted(set(__import__('re').findall(r"'batch_size': (\d+)", log)))
            log_ok = batches == ['32'] and 'Overriding' not in log and r['command'][0].split('/bin/')[0] in log
            assert log_ok, (folder, batches)
            inputs = ('input sha256 = data/ami/manifest.json = file' if c == 'AMI' else
                      'input sha256 = file (the manifest records no hash of the mono FLAC; content checked against the archive above)')
            verified.append(
                f"{side} {folder}: finished; command.json {r['command'][0].split('/env/')[1]} recipes/ami.py {' '.join(r['command'][2:4])} with no "
                f"--diarizen-batch; log .artifacts/logs/{folder}.log: 'Loaded configuration' with batch_size {batches}, no 'Overriding', its own "
                f"environment's site-packages; {r['recordings']} recordings once each = roster, "
                f"{inputs}, output sha256 = recordings.json, URI fields correct, devices {r['devices']}, torch {r['torch'][0]}; "
                f"dscore re-run here {r['dscore_rescored']!r} = stored {r['dscore_stored']!r}; own exact DER {r['own_exact']['DER']:.12f} "
                f"(diff {r['own_minus_dscore']:.1e}); |{r['dscore_rescored']:.6f} - {m['published_score']}| = "
                f"{abs(r['dscore_rescored'] - float(m['published_score'])):.6f} <= 0.10")
        else:
            pending.append(f'{side} run {folder}: not finished (coverage, inputs, re-score, A/B separation)')
    if c == 'AMI' and ck == 's80':
        verified.append("A/B separation (finished pair): distinct folders, no shared output inode, A 01:10:44-01:25:12 and B 01:31:00-01:45:15, each log "
                        "shows its own environment's site-packages; 16/16 RTTMs byte-identical (GPU, same kernels)")
    pending.append('the new-inference check and the binding (phase 2)')
    verdict = 'VERIFIED_SO_FAR' if not [f for f in findings if f['severity'] in ('Critical', 'Major')] else 'FINDINGS'
    conditions.append(dict(condition_id=cid, checkpoint='s80-md (2-speaker overlap)' if ck == 's80' else 's80-md-v2 (4-speaker overlap)',
                           dataset=m['dataset'], published=float(m['published_score']), master_status=m['status'],
                           official_spec=spec(c, ck), verified=verified, pending_phase2=pending, findings=findings,
                           phase1_verdict=verdict if c != 'NSF' else 'VERIFIED_SO_FAR (judgment-dependent reference)', evidence=evidence))

common = [
    dict(severity='Minor', id='CF1-AB-HARDLINKS',
         text=f"Installations A (env/diarizen-gpu) and B (env/diarizen-independent) share {env['shared_inodes']['same_inode']} of "
              f"{env['shared_inodes']['common_paths']} common site-packages files as the same inode (uv-cache hard links), including every installed "
              f"diarizen and pyannote.audio file and {env['shared_inodes']['same_inode_torch']} torch files; the interpreter is /usr/bin/python3.12 for both. "
              "So A = B shows run-to-run repeatability through two venvs, not two independent installations; an in-place edit would hit both. "
              "Mitigation verified here: every RECORD-listed file of both environments matches its recorded sha256 "
              f"({env['diarizen-gpu']['record_files']} and {env['diarizen-independent']['record_files']} files, 0 mismatches), the installed diarizen and "
              "pyannote.audio files equal the pinned checkout (0 differing), and each environment equals its lock (121/121, 122/122; B adds cython).",
         evidence=EV('env_check.json')),
    dict(severity='Minor', id='CF2-ENV-VERSION', judgment_dependent=True,
         text="The release installs python 3.10 with torch 2.1.1/torchaudio 2.1.1 cu121 (README.md:8-13, constraints.txt); both installations run "
              "python 3.12.3, torch 2.8.0+cu128. Hardware-forced for the GPU (no sm_120 kernels in 2.1.1), and the package shows the release "
              "environment byte-identical on CPU for sample inputs (PROTOCOL.md:107,125-126), but never on a whole condition. Because the measured "
              "values are compared directly with the published ones, this cannot create a PASS the official code would not produce on this stack; "
              "it is a deviation from the documented environment to be accepted by the user.",
         evidence=['.artifacts/src/diarizen/README.md', 'PROTOCOL.md'] + EV('env_check.json')),
    dict(severity='Info', id='CF3-RUNNER',
         text="recipes/ami.py builds DiariZenPipeline(<hub dir>, <embedding .bin>, config_parse=None) directly instead of from_pretrained, which only "
              "resolves the same two paths (inference.py:96-119); the local embedding path contains no 'pyannote'/'wespeaker' token and falls back to "
              "the same PyannoteAudioPretrainedSpeakerEmbedding class the hub path selects (speaker_verification.py:744-768); "
              "torch.serialization.safe_globals only allow-lists classes for unpickling under torch>=2.6; annotation.write_rttm writes the same lines "
              "as to_rttm (pyannote.core _iter_rttm); PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True changes only the allocator. "
              f"Official trees: DiariZen 844f5555 ({tree_dz['files']} tracked files, {len(tree_dz['mismatches'])} differ; only untracked example/resampled.wav), "
              f"dscore e02f949 ({tree_ds['files']} files, 0 differ), chime-utils 152882404 ({tree_cu['files']} files, 0 differ); each commit equals "
              "GitHub (DiariZen = main HEAD). ami.py is unchanged since commit eec25f943 and older than every batch-32 run.",
         evidence=EV('git_tree_diarizen.json', 'git_tree_dscore.json', 'git_tree_chime_utils.json', 'gh/diarizen_commit.json', 'gh/diarizen_main.json')),
    dict(severity='Minor', id='CF4-PROVENANCE-TOOL',
         text="tools/acceptance_test.py provenance() (lines 557-568) turns every audit-registry entry into post_hoc=False, so with "
              "reference_registry.json present the NOTSOFAR-1 reference would pass 'reference provenance' without its post-hoc flag. The registry entry "
              "carries post_hoc=true and the decision id; adding the reference sha256 (070a2dc1...) to decision diarizen-nsf-challenge-reference "
              "makes provenance() take the ADOPTED branch (checked before the registry) and report post_hoc=True.",
         evidence=['tools/acceptance_test.py', 'audit/reaudit-diarizen/reference_registry.json']),
    dict(severity='Minor', id='CF5-SCOPE',
         text="The approved scope keeps 10 of the 16 README/Table VIII cells. Withdrawn, with non-PASS verdicts I re-scored from the stored outputs: "
              f"RAMC s80 {withdrawn['diarizen-ramc']['rescored']:.4f} / v2 {withdrawn['diarizen-v2-ramc']['rescored']:.4f} against 11.0 (publisher RTTM, A = B); "
              f"AISHELL-4 s80 B {withdrawn['diarizen-independent-aishell4']['rescored']:.4f} against 9.8, v2 A {withdrawn['diarizen-v2-aishell4-sox']['rescored']:.4f} "
              f"/ B {withdrawn['diarizen-v2-independent-aishell4']['rescored']:.4f} against 10.1 (clock-seeded SoX dither straddles the tolerance; the fixed-seed "
              "and two-participant alternatives were registered after the scores and are not adopted). These verdicts are right and the withdrawal "
              "does not hide them (master rows, card and status-levels keep 16 conditions). DIHARD3 (BLOCKED_ACCESS, LDC licence) is out of the scope "
              "but not listed under 'withdrawn' in approved_scope.json; list it. Report DiariZen as reproduced on 10 of 16 cells, never as 'all "
              "datasets'. The withdrawn verdicts rest on batch-4 runs (immaterial: margins 0.47-0.52 for RAMC; AISHELL-4 fails on A/B dither).",
         evidence=['research_baseline/approved_scope.json', 'master_evaluation.csv'] + EV('rescore_withdrawn.json')),
    dict(severity='Info', id='CF6-PAPER',
         text="docs/diarizen.pdf is byte-identical to arXiv 2506.18623v3 (sha256 61915d86...); its Table VIII rows equal README.md:65-74 and both hub cards "
              "for all 10 in-scope cells; its Table I test statistics match every in-scope test set (recordings, speaker range, hours).",
         evidence=EV('table1_check.json', 'paper/abs.html')),
    dict(severity='Minor', id='CF7-SCORER-UNDOCUMENTED', judgment_dependent=True,
         text="For NOTSOFAR-1, MSDWild and VoxConverse the release has no scoring command; the scored setting (same dscore, collar 0, overlap, no UEM) "
              "follows the paper's 'DER without collar on all datasets' and the AMI/AliMeeting recipe. It was not chosen after a result (the same "
              "command is used everywhere), so it is consistent, but it is not documented by the authors.",
         evidence=['.artifacts/src/diarizen/recipes/diar_ssl/run_stage.sh']),
]
done = sorted(rescore)
out = dict(
    auditor='independent re-audit (fresh context), phase 1 (CPU only, read-only)',
    written=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(timespec='seconds'),
    written_by='audit/reaudit-diarizen/scripts/build_verdict_phase1.py',
    model='DiariZen 844f5555; BUT-FIT/diarizen-wavlm-large-s80-md @6285693d and -s80-md-v2 @027b3e22; embedding pyannote/wespeaker-voxceleb-resnet34-LM @837717dd',
    scope='research_baseline/approved_scope.json entry diarizen: AMI SDM, AliMeeting test, NOTSOFAR-1 SC, MSDWild few.val, VoxConverse v0.3 test, both checkpoints (10 conditions)',
    official_setting="config.toml batch 32 (no override), recipes/ami.py via recipes/remediation_diarizen_batch32.sh, A = env/diarizen-gpu -> outputs/<model>-b32-<corpus>, B = env/diarizen-independent -> outputs/<model>-independent-b32-<corpus>",
    batch32_runs_finished_at_phase1=done,
    batch32_runs_pending=[f'{m}-{s}b32-{c}' for m in ('diarizen', 'diarizen-v2') for c in ('sdm', 'alimeeting', 'nsf', 'msdwild', 'voxconverse')
                          for s in ('', 'independent-') if f'{m}-{s}b32-{c}' not in done],
    phase1_summary=dict(critical=0, major=0,
                        note='No Critical or Major finding in phase 1. Judgment-dependent items for the user: NOTSOFAR-1 reference (F-NSF-POSTHOC), '
                             'environment version (CF2), undocumented scorer for three corpora (CF7). No condition is VERIFIED yet: scores, A/B, '
                             'coverage of all 20 folders, the new-inference check and the binding are phase 2.'),
    conditions=conditions,
    common_findings=common,
    checkpoint=dict((k, dict(id=v['id'], revision=v['locked_revision'], head_equals_lock=v['head_equals_lock'], all_files_equal=v['all_equal'])) for k, v in ckpt.items()),
    environments=dict((k, dict(python=env[k]['python_resolved'], lock_equal=not env[k]['only_lock'] and not env[k]['only_installed'], record_files=env[k]['record_files'],
                               record_mismatches=len(env[k]['record_mismatches']), installed_code_equals_checkout=all(not c['differing'] for c in env[k]['installed_vs_checkout'])))
                      for k in ('diarizen-gpu', 'diarizen-independent')),
    reference_registry='audit/reaudit-diarizen/reference_registry.json',
    reference_provenance_note=('Registered (5 files): AMI and AliMeeting = DiariZen blobs (already accepted by acceptance_test BLOBS); MSDWild = exact regrouping '
                               'of the official few.val.rttm; VoxConverse = exact concatenation of the 232 upstream v0.3 test RTTMs; NOTSOFAR-1 = exact '
                               'CHiME-8 normalization of the official annotations (post hoc, inferred to be DiariZen\'s; see F-NSF-POSTHOC). Could not '
                               'verify: that DiariZen\'s unreleased NOTSOFAR-1 test RTTM equals this file; the batch-32 VoxConverse reference.txt copies (not yet written).'),
    scripts='audit/reaudit-diarizen/scripts/', outputs='audit/reaudit-diarizen/out/',
)
(A / 'VERDICT_PHASE1.json').write_text(json.dumps(out, indent=1) + '\n')
print('conditions', len(conditions), 'findings', sum(len(c['findings']) for c in conditions) + len(common))
for c in conditions:
    print(c['condition_id'], c['dataset'], c['checkpoint'][:6], c['phase1_verdict'], len(c['verified']), c['pending_phase2'][:1])
