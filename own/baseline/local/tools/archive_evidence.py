"""Snapshot locally generated records and input manifests, keeping large waveforms and tensors in place."""
import fcntl
import hashlib
import json
from pathlib import Path
import re
from cache_lseend_audio import cached_outputs
from evidence_layers import append_changes, write_json

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
dest=base/'evidence'
dest.mkdir(exist_ok=True)
snapshot_lock=(root/'evidence-snapshot.lock').open('a')
fcntl.flock(snapshot_lock,fcntl.LOCK_EX)
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def redact(data):
    data=re.sub(rb'(https?://[^\s"\x27?]+)\?[^\s"\x27]+',rb'\1?[parameters omitted]', data)
    return re.sub(rb'(?i)(bearer\s+|hf_)[a-z0-9_.=-]{15,}',b'[credential omitted]',data)
def temporary_trial(path):
    if any(part.startswith('.trial') for part in path.parts):
        return True
    # The full-split SoX control publishes its logits and receipts at the split root.
    # The per-meeting temporary directory holds disposable WAVs and scorer inputs.
    return any(parent.parent.name in ('lseend-upstream-sox-dev','lseend-upstream-sox-test','lseend-development-dither')
               for parent in path.parents if parent.name not in ('','outputs'))
members=[('logs/'+p.name,p,True) for p in (root/'logs').iterdir() if p.is_file()]
for p in (root/'docs/m2met-ali-sot/asr/local').glob('*'):
    if p.name in ('alimeeting_process_textgrid.py','aishell4_process_textgrid.py','alimeeting_data_prep_test.sh'):
        members.append((str(p.relative_to(root)),p,False))
group_size_control=root/'outputs/dixtral-pinned-lsmix1-group-size'
for p in [group_size_control/'plan.json', *group_size_control.glob('attempt-*/elapsed.json')]:
    if p.is_file():
        members.append((str(p.relative_to(root)),p,False))
attention_trace=root/'outputs/dixtral-native-summary-attention-control/attention-trace.json'
if attention_trace.is_file():
    members.append((str(attention_trace.relative_to(root)),attention_trace,False))
torch_input=root/'outputs/dixtral-torch210-control/first-natural-batch.jsonl.gz'
if torch_input.is_file():
    members.append((str(torch_input.relative_to(root)),torch_input,False))
for trace in (root/'outputs/dixtral-torch210-control').glob('*/attempt-*/asr-*'):
    if trace.name in ('asr-token-keys.json','asr-raw-tokens.npz'):
        members.append((str(trace.relative_to(root)),trace,False))
for record in (root/'outputs/dixtral-asr-reference-control').glob('batch-*.json'):
    members.append((str(record.relative_to(root)),record,False))
for rel in ('outputs/dixtral-pinned-handoff/handoff.py','outputs/dixtral-qa-torch210-placement/switch_qa_supervisors.py',
            'staging/dixtral-rapidfuzz-cp312/upstream-build.log','staging/dixtral-rapidfuzz-cp312/regenerated-build.log',
            'staging/dixtral-rapidfuzz-cp312/exact-cp312-historical-replay.log','staging/mova-cpcer-versions.json'):
    record=root/rel
    if record.is_file():
        members.append((rel,record,False))
vllm_sources=json.loads((base/'locks/moss-vllm-sources.json').read_text())['files']
for name, entry in vllm_sources.items():
    p=root/'docs/moss-vllm-pinned'/name
    assert sha(p)==entry['sha256']
    members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs').glob('dixtral-asr-*/gpu-lease.jsonl'):
    members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs').glob('diarizen*-vbx-render-control/*-dscore.txt'):
    members.append((str(p.relative_to(root)),p,False))
for name in ('diarizen-msdwild-device-handoff.py','diarizen-alimeeting-ava-continuation.py',
             'diarizen-aishell4-nsf-continuation.py'):
    handoff = root/'staging'/name
    if handoff.is_file():
        members.append((str(handoff.relative_to(root)),handoff,False))
for pattern in ('*/recordings-cpu-prefix.json','community-benchmark-aishell4/microphone1-*.json'):
    for p in (root/'outputs').glob(pattern):
        members.append((str(p.relative_to(root)),p,False))
for pattern in ['*.log','score*.json','completed.json','failed.json','cutsets.json','recordings.json','*.rttm','command.json','audio.jsonl','dscore*.txt','preprocessing.sha256','preprocessing.jsonl','interrupted.json','single-active-diagnostic.json','all-frames-diagnostic.json','layout.json','preload-parity.json','*_results.json','answer.json','predictions.jsonl','rouge.json','*.sha256.json','all_session_wer.csv','ref.json','*wer_hyp.json','.hydra/*.yaml','meeting.jsonl.gz','diarization.jsonl.gz']:
    for p in (root/'outputs').rglob(pattern):
        if p.is_file() and not p.is_symlink() and not temporary_trial(p):
            members.append((str(p.relative_to(root)),p,p.suffix=='.log'))
for pattern in ('audio-block-placement.json','cpu-prefix.json','shards.json','reference.jsonl.gz','webrtc-diagnostic.json','configuration.json','array-geometry.json','geometry-interrupted.json','calibration-*.json','runtime.json','cuda-memory.json','ctc-recurrence.json','decoder-placement.json','placement-implementation.py','*.decode.json','*.completed.json','pilot-command.json','single-active-centroid*-diagnostic.json','resampling-control.json'):
    for p in (root/'outputs').rglob(pattern):
        if p.is_file() and not p.is_symlink():
            members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs').glob('*.json'):
    members.append((str(p.relative_to(root)),p,False))
for folder in (root/'outputs').glob('lseend-native-*'):
    for name in ('evaluation.yaml','wav.scp','utt2spk','segments','reco2dur'):
        p=folder/name
        if p.is_file():
            members.append((str(p.relative_to(root)),p,False))
for folder in (root/'outputs').glob('community-*'):
    if not (folder/'protocol.json').is_file():
        continue
    for pattern in ('protocol.json','raw-resumption.json','*.Benchmark.test*.csv','*.Benchmark.test*.yml','*.Benchmark.test.txt',
                    '*.Benchmark.test/json/*.json','protocol/*.yml','protocol/*.lst','protocol/*.uem',
                    'protocol/truth/*.rttm','native-details/*.json'):
        for p in folder.glob(pattern):
            members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs').glob('spatex-gpu-regenerated/metrics/*.txt'):
    members.append((str(p.relative_to(root)),p,False))
for pattern in ('spatex-cpu-repeat/*/metrics/*.txt','spatex-cpu-repeat/*/per_scene/*/*/*/per_sample.csv',
                'spatex-gpu-regenerated/per_scene/*/*/*/per_sample.csv','lseend-streaming-*/*/recording.json',
                'lseend-streaming-*/pilot.json'):
    for p in (root/'outputs').glob(pattern):
        members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs').glob('spatex-doa/*/*/*'):
    if p.is_file() and p.suffix in ('.csv','.json'):
        members.append((str(p.relative_to(root)),p,False))
for pattern in ('*-inputs.json','data/seg_2s/*/meta/*.json','data/seg_2s/*/meta.json','table-*/*/*/batches/*.json',
                'table-*/*/*/reused-pilot.json','**/per_sample.csv',
                '**/metrics/*.txt','table-*/*/*/recovery-check/comparison.json','spatial-cpu/*/*/labels.*','spatial-cpu/*/*/comparison.json',
                'spatial-cpu/*/*/spatex_variable/*/summary.csv','spatial-cpu/*/*/spatex_variable/*/manifest.json'):
    for p in (root/'outputs/spatex-recovered-seed').glob(pattern):
        members.append((str(p.relative_to(root)),p,False))
for folder in [*(root/'outputs').glob('spatex-figure2-*'), *(root/'outputs').glob('spatex-matched-doa-*'),
               *(root/'outputs').glob('spatex-recovered-doa-*')]:
    for name in ('labels.csv','labels.json','per_sample.csv','summary.csv','manifest.json',
                 'raw-origin.json','raw-resume-pilot.json','raw-resumption.json'):
        for p in folder.rglob(name):
            members.append((str(p.relative_to(root)),p,False))
for name in ('reused-group.json','batch-order-superseded.json','batch-origins.jsonl','mask-origin.json','recordings.jsonl'):
    for p in (root/'outputs').glob('dicow-*/**/'+name):
        members.append((str(p.relative_to(root)),p,False))
for p in (root/'docs/rsl2019-archive-members').rglob('*'):
    if p.is_file() and not p.is_symlink() and p.suffix.lower() in ('.m','.mat','.txt'):
        members.append((str(p.relative_to(root)),p,False))
for p in (root/'docs/dixtral-mask-source-history').glob('*.json'):
    members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs/dixtral-mask-history-control').glob('*/service-result.txt'):
    members.append((str(p.relative_to(root)),p,False))
for folder in (root/'outputs').glob('dicow-*/group-*/speaker-batches'):
    for p in folder.glob('*.json'):
        members.append((str(p.relative_to(root)),p,False))
for pattern in ('dicow-batch-checkpoint-ami-control*/steps/*.json','dicow-cuda-ctc-*-control/steps/*.json',
                'arraydps-*-first-*-*/prefix-runtime.json','arraydps-sms-demo-renders/*/iva/*.json',
                'arraydps-sms-demo-renders/*/projected-author-trials/*.json',
                'arraydps-sms-rooms/test/author-demo-rooms/generation.json','phase-rsl-target-delay-test/*.json',
                'arraydps-sms-native-release-room*/attempt-*/**/config.json',
                'arraydps-sms-native-release-room*/attempt-*/**/sdr_mix_snr.csv',
                'arraydps-sms-native-release-room*/attempt-*/trial-scores/*.json'):
    for p in (root/'outputs').glob(pattern):
        members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs').glob('phase-rsl-dev-local-independent*/raw-members.json'):
    members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs/moss-native-serving-prefill-build').glob('*'):
    if p.is_file() and p.suffix not in ('.so','.pending'):
        members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs').glob('lseend-upstream-sox-*/*.json'):
    members.append((str(p.relative_to(root)),p,False))
for name in ('prepare_magicdata_180h.py','test.tsv','dev.tsv','train.tsv','rttm_gt_test','wav.scp_test'):
    p = root/'outputs/ramc-publisher-converter'/name
    if p.is_file():
        members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs').glob('moss-*/*.json'):
    members.append((str(p.relative_to(root)),p,False))
for folder in (root/'outputs').glob('moss-native-serving-podcast11*'):
    for path in folder.glob('observations/*.json'):
        members.append((str(path.relative_to(root)),path,False))
    log=folder/'server.log'
    if log.is_file():
        members.append((str(log.relative_to(root)),log,True))
for p in (root/'outputs').glob('moss-*/*.prediction.sha256'):
    members.append((str(p.relative_to(root)),p,False))
for folder in (root/'outputs').glob('dixtral-*'):
    for pattern in ('subset.json','group-*/subset.json','group-*/execution.json','native-summary.json',
                    'qa-acoustic-cache.json','group-*/qa-acoustic-cache.json','full-roster-completed.json'):
        for p in folder.glob(pattern):
            members.append((str(p.relative_to(root)),p,False))
for pattern in ('arraydps-table*-scores/[0-9][0-9][0-9][0-9].json','arraydps-table*/protocol.json',
                'arraydps-table*/[0-9][0-9][0-9][0-9]/trial[0-4]/step-profile.json',
                'arraydps-[23]mix-mixture/[0-9][0-9][0-9][0-9].json','arraydps-[23]mix-mixture/summary.json',
                'arraydps-table*-scores/summary.json'):
    for p in (root/'outputs').glob(pattern):
        members.append((str(p.relative_to(root)),p,False))
inputs=[p for p in (root/'data').glob('*/manifest.json')]
inputs.extend((root/'staging/lseend-audio').glob('*/*.wav.json'))
inputs.extend((root/'data/phase-locata-task3').glob('*-recording*.json'))
for p in (root/'staging/raw-inputs').glob('*.json'):
    members.append((str(p.relative_to(root)),p,False))
for p in (root/'staging/ami-provider').glob('*/*/*.json'):
    members.append((str(p.relative_to(root)),p,False))
control_receipt = root/'staging/aishell-ffmpeg-control.json'
if control_receipt.is_file():
    members.append((str(control_receipt.relative_to(root)),control_receipt,False))
sox_receipts = list((root/'staging/sox-residuals').glob('*/manifest.json'))
for p in sox_receipts:
    members.append((str(p.relative_to(root)),p,False))
inputs.extend((root/'data/ava-avd/fixed-window').glob('*.json'))
inputs.extend((root/'data/diarization-benchmarks').glob('*/*.json'))
inputs.extend((root/'data').glob('*/origin.json'))
inputs.extend((root/'data/nemotron-eval').glob('*.json'))
inputs.extend((root/'data/diarizen-nsf-reference').glob('*.rttm'))
inputs.extend((root/'data/arraydps').rglob('*manifest.json'))
inputs.extend((root/'data/arraydps').glob('merl-originals.json'))
for speakers in (2,3):
    inputs.extend((root/f'data/arraydps/merl-{speakers}mix-test').glob('manifest.json'))
inputs.extend((root/'data/alimeeting').glob('annotations.json'))
inputs.extend((root/'data/alimeeting').glob('moss-far-mean.jsonl'))
inputs.extend((root/'data/manifests').rglob('*.jsonl.gz'))
inputs.extend((root/'data/manifests-diar').rglob('*.jsonl.gz'))
inputs.extend((root/'data/manifests-diar').rglob('*.receipt.json'))
for p in set(inputs):
    if not p.is_file():continue
    members.append((str(p.relative_to(root)),p,False))
for name in ('arraydps-web-probe','wsj0-2mix-zip','sms-wsj-hub-search','arraydps-octave-debs','moss-issue-26','moss-issue-26-comments'):
    p=root/'docs'/(name+'.json')
    if p.is_file():members.append((str(p.relative_to(root)),p,False))
for name in ('pyannote-powerset-readme.md','pyannote-powerset-AISHELLMix.eval','pyannote-classic-aishell-readme.md',
             'rsr2015-authors-larcher2014.pdf','lseend-v1-sources.tar.gz','lseend-v2-sources.tar.gz'):
    p=root/'docs'/name
    if p.is_file():
        members.append((str(p.relative_to(root)),p,False))
for p in (root/'outputs').glob('nemo-dihard3-sample-*/canonical-score.json'):
    members.append((str(p.relative_to(root)),p,False))
ci_cache = root/'docs/sglang-moss-ci'
ci_lock = json.loads((base/'locks/moss-serving-comparison.json').read_text())
ci_names = [Path(name).name for name in ci_lock['reports']]
ci_names.extend(('actions-jobs-120041188734.json', 'actions-runs-39838669448.json'))
for name in ci_names:
    p = ci_cache/name
    if p.is_file():
        members.append((str(p.relative_to(root)),p,False))
for lockfile in ('execution-base.json','execution-overlay-base.json'):
    lock=json.loads((dest/lockfile).read_bytes())
    assert sha(dest/lock['archive'])==lock['sha256']
previous=json.loads((dest/'execution-members.json').read_bytes())
checks,changed=append_changes(dest,previous,{m for m in members if m[1].is_file()},redact)
paper=[dict(file=p.name,sha256=sha(p)) for p in sorted((root/'docs').glob('*.pdf'))]
write_json(dest/'paper-files.json',paper)
# Do not traverse symlinks to input audio. Include every generated binary and keep its recovery path.
files=[]
lseend_cache=cached_outputs()
cached_renders = {}
for receipt in sox_receipts:
    for row in json.loads(receipt.read_text()).values():
        cached_renders[root / row['output']] = row
controls = {}
if control_receipt.is_file():
    for uid, row in json.loads(control_receipt.read_text())['records'].items():
        controls[root/'outputs/diarizen-aishell4'/(uid+'.flac')] = row
for p in sorted((root/'outputs').rglob('*')):
    if temporary_trial(p):
        continue
    relative=str(p.relative_to(root))
    if p.is_symlink() and relative in lseend_cache:
        row,live=lseend_cache[relative]
        assert p.resolve()==live and p.stat().st_size==row['bytes'] and sha(p)==row['sha256']
        assert sha(root/row['flac'])==row['flac_sha256']
        files.append(dict(file=relative,bytes=row['bytes'],sha256=row['sha256']))
        continue
    if p.is_symlink() and p in controls:
        row = controls[p]
        assert sha(p) == row['control_sha256'] and p.stat().st_size == row['bytes']
        files.append(dict(file=str(p.relative_to(root)),bytes=row['bytes'],sha256=row['control_sha256']))
        continue
    if p.is_symlink() and p in cached_renders:
        row = cached_renders[p]
        assert sha(p) == row['sha256'] and sha(root / row['packed']) == row['packed_sha256']
        files.append(dict(file=row['output'], bytes=row['bytes'], sha256=row['sha256']))
        continue
    if p.is_symlink() or not p.is_file():
        continue
    completed_database = p.suffix=='.sqlite3' and any((p.parent/name).is_file() for name in ('recordings.json','geometry-interrupted.json'))
    if completed_database or p.suffix in ('.h5','.npz','.npy','.pt','.wav','.flac','.zst') or 'per_scene' in p.parts:
        binary=dict(file=relative,bytes=p.stat().st_size,sha256=sha(p))
        if p.suffix=='.zst' and p.with_suffix('.sha256.json').is_file():
            source=p.with_suffix('')
            receipt=json.loads(p.with_suffix('.sha256.json').read_bytes())
            assert receipt['original']==source.name and receipt['compressed_sha256']==binary['sha256']
            assert receipt['compressed_bytes']==binary['bytes']
            if not source.exists():
                files.append(dict(file=str(source.relative_to(root)),bytes=receipt['original_bytes'],sha256=receipt['original_sha256']))
        files.append(binary)
write_json(dest/'output-files.json',files)
write_json(dest/'execution-members.json',checks)
print(len(checks),'archive members;',changed,'new or changed members;',len(files),'external generated files;')
