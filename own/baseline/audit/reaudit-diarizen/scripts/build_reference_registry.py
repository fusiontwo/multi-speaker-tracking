"""Write audit/reaudit-diarizen/reference_registry.json from this audit's own checks (out/reference_check.json,
out/nsf_reference_check.json). Only references whose bytes this audit re-derived or matched to an official upstream file are
listed. Usage: python3 -I build_reference_registry.py <baseline dir>"""
import hashlib, json, sys
from pathlib import Path
base = Path(sys.argv[1]); a = base / 'audit/reaudit-diarizen'; R = (base / '.artifacts').resolve()
ref = json.loads((a / 'out/reference_check.json').read_text()); nsf = json.loads((a / 'out/nsf_reference_check.json').read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rel = lambda p: '.artifacts/' + str(Path(p).resolve().relative_to(R)) if str(Path(p).resolve()).startswith(str(R)) else str(p)
def folders(corpus):
    return [f'.artifacts/outputs/{m}-{side}b32-{corpus}' for m in ('diarizen', 'diarizen-v2') for side in ('', 'independent-')]
DZ = 'https://github.com/BUTSpeechFIT/DiariZen@844f5555b0a98acd0931511fc641a8c5b8ba92c7'
regs = {}
for corpus, key, mode in (('AMI', 'AMI', 'sdm'), ('AliMeeting', 'AliMeeting', 'alimeeting')):
    r = ref[key]; assert r['identical_to_commit_blob'] and sha(r['path']) == r['sha256']
    extra = ('; the same 7,493 turns as pyannote/AMI-diarization-setup@67c2d539 only_words/rttms/test (16 files of lists/test.meetings.txt)'
             if key == 'AMI' else '')
    regs[r['sha256']] = dict(source=f'{DZ}:recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/{corpus}/rttm', derivation='identical',
                             files=[rel(r['path'])], git_blob=r['git_blob'], used_by=folders(mode),
                             checks=f"blob {r['git_blob']} at the pinned commit; {r['recordings']} recordings = the release wav.scp; "
                                    f"{r['speaker_lines']} SPEAKER lines, {r['speech_seconds']} s of reference speech{extra}")
m = ref['MSDWild']; assert m['used_equals_rederivation'] and m['official_equals_tree_blob'] and m['same_line_multiset']
regs[m['used_sha256']] = dict(
    source='https://github.com/X-LANCE/MSDWILD@b9f97946f7001e86f643d893811fbded918407bc:rttms/few.val.rttm',
    derivation=(f"the {m['official_lines']} lines of the official few.val.rttm (sha256 {m['official_sha256']}, blob {m['official_git_blob']}, "
                f"master HEAD) regrouped by recording id (field 2), recordings in sorted order, lines unchanged and in their original order "
                f"within a recording, LF line ends (tools/prepare_diarization_sets.py:63-72); same line multiset as the official file"),
    files=[rel(m['used_path'])], used_by=folders('msdwild'),
    checks=f"re-derived byte-identically by this audit; {m['recordings']} recordings = data/diarization-benchmarks/msdwild/manifest.json")
v = ref['VoxConverse']; assert v['manifest_equals_upstream_test'] and not v['per_file_mismatch']
vox_manifest = R / 'data/voxconverse/manifest.json'
regs[v['derived_sha256']] = dict(
    source='https://github.com/joonson/voxconverse@24bf60be297701cd7e4ef18550c6d390c1b87365:test/*.rttm (232 files, v0.3 = master HEAD)',
    derivation=(f"concatenation of the 232 upstream test RTTMs (each blob-equal to the upstream tree) in the order of "
                f".artifacts/data/voxconverse/manifest.json (sha256 {sha(vox_manifest)}), blank lines dropped, LF-joined with a final LF "
                f"(recipes/diarizen_vox_score.py:11-25, called by recipes/ami.py:244-247); {v['derived_lines']} lines"),
    files=sorted(rel(p) for p, x in v['existing_reference_txt'].items() if x['equals_derivation']),
    used_by=folders('voxconverse'),
    checks='re-derived byte-identically by this audit; each batch-32 folder writes its own reference.txt when it is scored, which phase 2 '
           'must compare with this sha256 (the files listed are the earlier batch-4 folders, which hold the same bytes)')
assert nsf['used_equals_derivation'] and not nsf['per_file_mismatch'] and not nsf['official_function_turns_differ']
nsf_manifest = R / 'data/diarization-benchmarks/nsf/manifest.json'
regs[nsf['used_sha256']] = dict(
    source=('https://huggingface.co/datasets/microsoft/NOTSOFAR@ba8fd0f034ce185fe4d24f47e53b4b8194795f07:'
            'benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG/<80 meetings>/gt_transcription.json, with the CHiME-8 text '
            'normalization of https://github.com/chimechallenge/chime-utils@152882404f572d40769ef02bf91c5a9a9cfc9c78 '
            '(chime_utils/dgen/notsofar1.py normalize_notsofar1_annotation, sha256 1db1b608...; text_norm get_txt_norm("chime8"))'),
    derivation=(f"for each of the 160 single-channel recordings, in the order of .artifacts/data/diarization-benchmarks/nsf/manifest.json "
                f"(sha256 {sha(nsf_manifest)}): the entries of its meeting's gt_transcription.json whose chime8-normalized text is non-empty "
                f"(the selection normalize_notsofar1_annotation makes; same turns as its output for 160/160 recordings), in file order, "
                f"written as 'SPEAKER <uid> 1 <start_time> <end_time-start_time> <NA> <NA> <speaker_id> <NA> <NA>' with decimal arithmetic "
                f"(tools/diarizen_nsf_reference.py:94-105); {nsf['turns_kept']} of {nsf['turns_raw']} turns, {nsf['speech_kept_s']} of "
                f"{nsf['speech_raw_s']} s"),
    files=[rel(R / 'data/diarizen-nsf-reference/rttm')], used_by=folders('nsf'),
    post_hoc=True, post_hoc_decision='diarizen-nsf-challenge-reference',
    limits=('POST-HOC and INFERRED: DiariZen releases no NOTSOFAR-1 test reference. This file is the exact CHiME-8 normalization of the '
            'official annotations (verified byte for byte); that DiariZen scored against this normalization is inferred from its released '
            'NSF/train_sc/rttm, which equals the same normalization on 526/526 sessions and the raw annotations on 0/526, and from its '
            'CHiME-8 session ids and chime8/notsofar1_v2 paths. chime-utils generates single-channel data only for train, so the '
            'authors\' single-channel eval conversion itself is not public. The decision was adopted after the raw-annotation score '
            '(20.480) was known. tools/acceptance_test.py provenance() reports registry entries as post_hoc=False; this entry is not.'))
out = dict(auditor='independent re-audit (fresh context)', written_by='audit/reaudit-diarizen/scripts/build_reference_registry.py',
           scope='reference files scored by the DiariZen batch-32 folders (s80-md and s80-md-v2; installations A and B): AMI SDM, AliMeeting, '
                 'NOTSOFAR-1 SC, MSDWild few.val, VoxConverse v0.3 test',
           references=regs,
           rejected=[],
           not_registered=dict(note='out of the approved scope, not audited here: AISHELL-4 (withdrawn), RAMC (withdrawn), DIHARD3 (licence-blocked)'))
(a / 'reference_registry.json').write_text(json.dumps(out, indent=1, sort_keys=False) + '\n')
for k, e in regs.items():
    print(k, e['source'][:90], '|', e['derivation'][:60])
