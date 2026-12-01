"""Re-audit phase 2b (copy of the p2a script, outputs to out/phase2b) (copy of q2_driver.py, RUN:INST arguments; also flags OOM text):
Re-audit question 2: the DiariZen-segment cut sets of LSMix-1/2 in installations a and b (read-only).

For each driver record: the attempt folder is the only one, command.json equals the record, the driver used the installation's
DiariZen environment, its own official tree and the release model id; every cut of the condition has exactly one RTTM written
inside the driver's run window; the driver log has no failure/traceback and its completion line; the prepared cut set is
recomputed from the RTTMs here (segments start/duration/speaker per recording) and compared with the stored cut set; the cut
set's SHA-256 equals the record and the whole-condition decode's record.  Writes audit/reaudit-dicow/out/q2_driver.json.
"""
import gzip
import sys
import hashlib
import json
from pathlib import Path

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = (base/'.artifacts').resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: [json.loads(l) for l in gzip.open(p, 'rt')]
SIDE = {'a': ('diarizen-gpu', root/'src/ts-asr-pristine-4f100c039dd1'), 'b': ('diarizen-independent', root/'src/ts-asr-pristine-4f100c039dd1-b')}
res = {}
for spec in sys.argv[1:]:  # phase 2b (copy of the p2a script, outputs to out/phase2b): RUN:INST arguments
    run, inst = spec.split(':')
    if True:
        problems = []
        env, tree = SIDE[inst]
        rp = base/'evidence/inputs'/f"dicow-official-diarizen-driver{'-b' if inst == 'b' else ''}-{run}.json"
        rec = json.loads(rp.read_bytes())
        att = Path(rec['attempt'])
        attempts = sorted(p.name for p in att.parent.glob('attempt-*'))
        if attempts != [att.name]:
            problems.append(f'attempts in folder: {attempts}')
        cmd = json.loads((att/'command.json').read_bytes())
        if cmd != rec['driver_command']:
            problems.append('command.json != record')
        want = [str(root/'env'/env/'bin/python'), str(tree/'utils/diarizen_diar.py'), '--model=BUT-FIT/diarizen-wavlm-large-s80-md',
                f"--input_cutset={rec['manifest']}", f"--output_dir={att/'rttm'}"]
        if cmd != want:
            problems.append(f'driver command differs: {cmd}')
        if rec['prepare_command'][:2] != [str(root/'env'/env/'bin/python'), str(tree/'utils/prepare_diar_cutset_from_rttm_dir.py')]:
            problems.append('prepare command differs')
        manifest = load(rec['manifest'])
        if sha(rec['manifest']) != rec['manifest_sha256']:
            problems.append('manifest sha')
        ids = [c['id'] if c['type'] == 'MixedCut' else c['recording']['id'] for c in manifest]
        rttms = {p.stem: p for p in (att/'rttm').glob('*.rttm')}
        if sorted(rttms) != sorted(ids):
            problems.append(f'rttm names != cut ids ({len(rttms)} vs {len(ids)})')
        log = (att/'driver.log').read_text(errors='replace')
        mt = [p.stat().st_mtime for p in rttms.values()]
        window = (rec['started_unix'], (att/'driver.log').stat().st_mtime)
        outside = sum(not (window[0] <= t <= window[1] + 1) for t in mt)
        if outside:
            problems.append(f'{outside} RTTMs written outside the driver run window')
        for bad in ('Failed to process cut', 'Traceback', '| ERROR |'):
            if bad in log:
                problems.append(f'driver log contains {bad!r}')
        if '| INFO | Finished. Output written to' not in log or f'Starting diarization of {len(ids)} cuts' not in log:
            problems.append('driver log lacks start/finish lines')
        # recompute the prepared supervisions from the RTTMs (prepare_diar_cutset_from_rttm_dir.py semantics)
        seg = {}
        for rid, p in rttms.items():
            for line in p.read_text().splitlines():
                f = line.split()
                if not f or f[0] != 'SPEAKER':
                    continue
                seg.setdefault(rid, []).append((round(float(f[3]), 3), round(float(f[4]), 3), f[7]))
        diar_p = Path(rec['diar_manifest'])
        if sha(diar_p) != rec['diar_manifest_sha256']:
            problems.append('stored cut set sha != record')
        dcuts = load(diar_p)
        if [c['id'] for c in dcuts] != [c['id'] for c in manifest]:
            problems.append('cut set ids/order != manifest')
        mismatch = 0
        empty_cuts = 0
        for c, rid in zip(dcuts, ids):
            sups = c.get('supervisions', []) if c['type'] != 'MixedCut' else [s for t in c['tracks'] for s in t['cut'].get('supervisions', [])]
            got = sorted((round(s['start'], 3), round(s['duration'], 3), s['speaker']) for s in sups)
            if not got:
                empty_cuts += 1
            if got != sorted(seg.get(rid, [])):
                mismatch += 1
        if mismatch:
            problems.append(f'{mismatch} cuts whose supervisions differ from their RTTM')
        dec_p = base/'evidence/inputs'/f'dicow-official-tree-condition-{inst}-{run}.json'
        dec = json.loads(dec_p.read_bytes()) if dec_p.is_file() else None
        if dec is None:
            problems.append('NOTE: no decode record yet (decode running or not started)')
            dec = dict(started_unix=None)
        else:
            if dec.get('diarization_manifest_sha256') != rec['diar_manifest_sha256'] or dec.get('diarization_manifest') != rec['diar_manifest']:
                problems.append('decode read another cut set')
            if dec['started_unix'] < window[1]:
                problems.append('decode started before the driver finished')
        for bad in ('out of memory', 'probably too large', 'CUDA error'):
            if bad in log:
                problems.append(f'driver log contains {bad!r}')
        res[f'{run}:{inst}'] = dict(problems=problems, rttm=len(rttms), cuts=len(ids), cuts_with_no_speaker=empty_cuts,
                                    speakers_total=sum(len({s[2] for s in v}) for v in seg.values()),
                                    driver_window=window, decode_started=dec['started_unix'], record_sha256=sha(rp))
(base/'audit/reaudit-dicow/out/phase2b2/p2b2_driver.json').write_text(json.dumps(res, indent=1)+'\n')
for k, v in res.items():
    print(k, v['rttm'], v['cuts'], 'no-speaker cuts', v['cuts_with_no_speaker'], 'speakers', v['speakers_total'], 'problems', v['problems'])
