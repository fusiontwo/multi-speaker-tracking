"""DiCoW estimated-diarization conditions: speaker segments from the OFFICIAL segment driver of the untouched DiCoW tree.

    python3 tools/dicow_official_diar.py RUN --installation a|b

RUN is a scored DiariZen-segment folder (e.g. dicow-ami-sdm-diar-direct-ctc-native); it only names the condition. Steps, exactly as
the release's scripts/diarize.sh does them (model BUT-FIT/diarizen-wavlm-large-s80-md, the hub checkpoint's own config, batch 32):
1. utils/diarizen_diar.py of the installation's official tree, run by that installation's DiariZen environment
   (a: env/diarizen-gpu, b: env/diarizen-independent) with lhotse added the way the DiCoW README §6 asks ("pip install lhotse" in
   the DiariZen environment): a separate --target overlay env/dicow-diarizen-driver-overlay-<a|b> (lhotse 1.28.0 and its missing
   dependencies at the DiCoW lock's versions), so the locked DiariZen environments stay byte-unchanged. `DiariZen.diarizen` is
   importable from src/dicow-diarizen-root-<a|b> (README §6: DiariZen cloned alongside). Offline hub cache; both GPU leases.
2. Every cut of the condition manifest must have an RTTM written by this run (the driver logs a failing cut and skips it), and
   the driver log must contain no "Failed to process cut". Each attempt starts in a new, empty folder (no resume).
3. utils/prepare_diar_cutset_from_rttm_dir.py turns the RTTMs into the cut set the official _diar decode config reads.
Writes evidence/inputs/dicow-official-diarizen-driver[-b]-RUN.json (fields read by tools/results.audit_resolved). The decode is
tools/dicow_official_full.py RUN --installation <a|b>, which passes this cut set to the official main.py (--diar-manifest).
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dicow_runs import conditions as registered, reference_path  # noqa: E402

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
SIDE = dict(a=('diarizen-gpu', root/'src/ts-asr-pristine-4f100c039dd1'), b=('diarizen-independent', root/'src/ts-asr-pristine-4f100c039dd1-b'))
MODEL = 'BUT-FIT/diarizen-wavlm-large-s80-md'  # scripts/diarize.sh MODEL_ID
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('run')
parser.add_argument('--installation', choices=SIDE, default='a')
args = parser.parse_args()
env_name, tree = SIDE[args.installation]
split = args.run.removeprefix('dicow-').split('-diar')[0]
spec, = [c for c in registered if c[1] == split]
manifest = reference_path(spec[5])
cuts = [json.loads(line) for line in gzip.open(manifest, 'rt')]
assert len(cuts) == spec[2], f'{len(cuts)} cuts, the condition has {spec[2]}'
expected = [c['id'] if c['type'] == 'MixedCut' else c['recording']['id'] for c in cuts]  # utils/diarizen_diar.py process_cut naming
assert len(set(expected)) == len(expected)
out = root/'outputs'/f'dicow-official-diarizen-{args.installation}-{split}'
attempt = out/f"attempt-{len(list(out.glob('attempt-*')))+1:03d}"
(attempt/'rttm').mkdir(parents=True)
started = time.time()
env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(root/'hub'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           PYTHONPATH=f"{root}/env/dicow-diarizen-driver-overlay-{args.installation}:{root}/src/dicow-diarizen-root-{args.installation}")
python = str(root/'env'/env_name/'bin/python')
driver = [python, str(tree/'utils/diarizen_diar.py'), f'--model={MODEL}', f'--input_cutset={manifest}', f"--output_dir={attempt/'rttm'}"]
(attempt/'command.json').write_text(json.dumps(driver, indent=1)+'\n')
with (attempt/'driver.log').open('w') as log:
    code = subprocess.run(['flock', str(root/'large-gpu.lock'), 'flock', str(root/'dicow-second-gpu.lock'), *driver], env=env, cwd=tree,
                          stdout=log, stderr=subprocess.STDOUT).returncode
text = (attempt/'driver.log').read_text(errors='replace')
written = {p.stem: p for p in (attempt/'rttm').glob('*.rttm') if p.stat().st_mtime >= started}
missing = [u for u in expected if u not in written]
failed_cuts = text.count('Failed to process cut')
diar = attempt/f"{Path(spec[5]).name}.jsonl.gz"
prepare = [python, str(tree/'utils/prepare_diar_cutset_from_rttm_dir.py'), f"--rttm_dir={attempt/'rttm'}", f'--lhotse_manifest_path={manifest}',
           f'--out_manifest_path={diar}']
prep_code = None
if code == 0 and not missing and not failed_cuts:
    with (attempt/'prepare.log').open('w') as log:
        prep_code = subprocess.run(prepare, env=env, cwd=tree, stdout=log, stderr=subprocess.STDOUT).returncode
diar_ids = [json.loads(line)['id'] for line in gzip.open(diar, 'rt')] if diar.is_file() else []
whole = code == 0 and prep_code == 0 and not missing and not failed_cuts and diar_ids == [c['id'] for c in cuts]
record = dict(run=args.run, installation=args.installation, split=split, model=MODEL, official_tree=str(tree.relative_to(root)),
              diarizen_env=env_name, manifest=str(manifest), manifest_sha256=sha(manifest), attempt=str(attempt), driver_command=driver,
              prepare_command=prepare, driver_returncode=code, prepare_returncode=prep_code, failed_cut_lines=failed_cuts,
              rttm_written=len(written), missing_rttm=missing[:20], n_missing=len(missing), recordings=len(written) if whole else 0,
              condition_recordings=len(cuts), whole_condition=whole, passed=whole, n_differing=0 if whole else None,
              diar_manifest=str(diar) if whole else None, evidence_sha256={}, started_unix=started, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
              tool_sha256=sha(__file__))
if whole:  # bind the cut set the decode will read (paths relative to the package root, as audit_resolved re-hashes them)
    record['diar_manifest_sha256'] = sha(diar)
    record['evidence_sha256'] = {'.artifacts/'+str(diar.relative_to(root)): sha(diar)}
label = 'dicow-official-diarizen-driver' + ('-b' if args.installation == 'b' else '')
(base/'evidence/inputs'/f'{label}-{args.run}.json').write_text(json.dumps(record, indent=1)+'\n')
print(args.run, args.installation, 'rttm', len(written), '/', len(cuts), 'missing', len(missing), 'failed lines', failed_cuts,
      'prepare', prep_code, 'passed', whole, flush=True)
sys.exit(0 if whole else 1)
