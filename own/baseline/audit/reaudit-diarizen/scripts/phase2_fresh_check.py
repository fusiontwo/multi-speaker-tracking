"""Phase 2: the DiariZen part of the new-inference check (tools/fresh_sample_check.py community dixtral diarizen, chain
recipes/priority_chain_20261129.sh). Checks that the run started from nothing (folder births after the chain's start line, no
inode shared with any stored folder), took the batch-32 path (command.json without --diarizen-batch, environment diarizen-gpu,
log 'Loaded configuration' batch_size 32, no override), and that the fresh EN2002b RTTMs are byte-identical to the stored b32 ones.
Usage: python3 -I phase2_fresh_check.py <artifacts> <baseline> <evidence json> <out.json>"""
import hashlib, json, re, subprocess, sys, time
from pathlib import Path

root, base, ev_path, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), Path(sys.argv[4])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def birth(p):
    r = subprocess.run(['stat', '-c', '%W', str(p)], capture_output=True, text=True).stdout.strip()
    return float(r) if r and r != '0' else None


ev = json.loads(ev_path.read_text())
top = Path(ev['folder'])
P = []
res = dict(evidence=str(ev_path), evidence_sha256=sha(ev_path), folder=str(top), created=ev['created'], problems=P)
res['tool_sha256_recorded'] = ev.get('tool_sha256')
res['tool_sha256_current'] = sha(base / 'tools/fresh_sample_check.py')
if res['tool_sha256_recorded'] != res['tool_sha256_current']: P.append('tool changed since the run')
res['identical_flags'] = ev.get('identical')
chain = (root / 'logs/priority-chain-20261129.log').read_text()
m = re.search(r'== (\S+ \S+) start: fresh-sample check community dixtral diarizen', chain)
e = re.search(r'== (\S+ \S+) end: fresh-sample check community dixtral diarizen exit (\d+)', chain)
res['chain_start'] = m[1] if m else None
res['chain_end'] = e[1] if e else None
res['chain_exit'] = int(e[2]) if e else None
t0 = time.mktime(time.strptime(m[1], '%Y-%m-%d %H:%M:%S')) if m else None
res['top_birth'] = birth(top)
if t0 is None or res['top_birth'] is None or res['top_birth'] < t0: P.append('fresh folder not born after the chain step started')
dz = ev['models'].get('diarizen')
if not dz:
    P.append('no diarizen section')
else:
    res['sample'] = dz.get('sample')
    wav = top / 'inputs/EN2002b.wav'
    manifest = {r['session']: r for r in json.loads((root / 'data/ami/manifest.json').read_text()) if r['channel'] == 'sdm'}
    res['input'] = dict(link=str(wav), target=str(wav.resolve()), sha256=sha(wav), manifest_sha256=manifest['EN2002b']['sha256'],
                        recorded=dz.get('input_sha256'))
    if not (res['input']['sha256'] == res['input']['manifest_sha256'] == res['input']['recorded']): P.append('input hash')
    if wav.resolve() != (root / 'data/ami' / manifest['EN2002b']['file']).resolve(): P.append('input is not the scored Array1-01 file')
    stored_inodes = set()
    for model, stored_name in (('diarizen', 'diarizen-b32-sdm'), ('diarizen-v2', 'diarizen-v2-b32-sdm')):
        r = dz.get(model, {})
        dest = top / f'{model}-sdm-EN2002b'
        stored = root / 'outputs' / stored_name / 'EN2002b.rttm'
        fresh = dest / 'EN2002b.rttm'
        entry = dict(returncode=r.get('returncode'), byte_identical_recorded=r.get('byte_identical'), recorded_stored=r.get('stored'),
                     recorded_fresh=r.get('fresh'), dest=str(dest), dest_birth=birth(dest), files=sorted(p.name for p in dest.iterdir()))
        entry['fresh_sha256'], entry['stored_sha256'] = sha(fresh), sha(stored)
        entry['byte_identical_here'] = fresh.read_bytes() == stored.read_bytes()
        recs_b32 = {x['uri']: x for x in json.loads((root / 'outputs' / stored_name / 'recordings.json').read_text())}
        entry['stored_equals_b32_record'] = entry['stored_sha256'] == recs_b32['EN2002b']['output_sha256']
        entry['stored_sha256_in_evidence'] = (ev.get('stored_sha256', {}).get('diarizen', {}) or {}).get(str(stored))
        if entry['stored_sha256_in_evidence'] != entry['stored_sha256']: P.append(f'{model}: stored file changed since the evidence')
        if Path(r.get('stored', '')).resolve() != stored.resolve() or Path(r.get('fresh', '')).resolve() != fresh.resolve(): P.append(f'{model}: compared paths')
        if r.get('returncode') != 0 or r.get('byte_identical') is not True or not entry['byte_identical_here'] or not entry['stored_equals_b32_record']:
            P.append(f'{model}: not byte-identical / failed')
        argv = json.loads((dest / 'command.json').read_text())
        entry['command'] = argv
        expected = [str(root / 'env/diarizen-gpu/bin/python'), 'recipes/ami.py', model, 'smoke', str(dest), '--smoke-file', str(wav)]
        entry['command_exact'] = argv == expected
        if not entry['command_exact'] or any('diarizen-batch' in a for a in argv): P.append(f'{model}: command {argv}')
        recs = json.loads((dest / 'recordings.json').read_text())
        entry['records'] = recs
        if [x['uri'] for x in recs] != ['EN2002b'] or recs[0]['device'] != 'cuda' or recs[0]['input_sha256'] != res['input']['sha256'] \
                or recs[0]['output_sha256'] != entry['fresh_sha256']: P.append(f'{model}: recordings.json')
        entry['fresh_rttm_mtime'] = fresh.stat().st_mtime
        entry['fresh_rttm_birth'] = birth(fresh)
        entry['fresh_nlink'] = fresh.stat().st_nlink
        if entry['dest_birth'] is None or entry['dest_birth'] < res['top_birth'] or (entry['fresh_rttm_birth'] or 0) < entry['dest_birth']: P.append(f'{model}: times')
        if entry['fresh_nlink'] != 1: P.append(f'{model}: fresh RTTM hard-linked')
        stored_inodes |= {(p.stat().st_dev, p.stat().st_ino) for p in (root / 'outputs' / stored_name).iterdir()}
        if (fresh.stat().st_dev, fresh.stat().st_ino) in stored_inodes: P.append(f'{model}: fresh RTTM is a stored inode')
        log = top / f'{model}.log'
        text = log.read_text(errors='replace')
        lines = text.splitlines()
        conf = [l for l in lines if l.startswith('Loaded configuration:')]
        batch = [re.search(r"'inference': \{'args': \{[^}]*'batch_size': (\d+)", l) for l in conf]
        entry['log'] = dict(path=str(log), configuration_loads=len(conf), batch_sizes=[int(b[1]) if b else None for b in batch],
                            overriding=sum('Overriding' in l for l in lines), inference_lines=[l for l in lines if l.startswith('inference ')],
                            gpu_env_site_packages=sum('env/diarizen-gpu/lib/' in l for l in lines),
                            other_env_site_packages=sum(('env/diarizen-independent/lib/' in l) or ('env/diarizen/lib/' in l) for l in lines),
                            tracebacks=sum('Traceback' in l for l in lines))
        L = entry['log']
        if L['batch_sizes'] != [32] or L['overriding'] or L['tracebacks'] or not L['gpu_env_site_packages'] or L['other_env_site_packages'] \
                or len(L['inference_lines']) != 1: P.append(f'{model}: log {L}')
        res[model] = entry
    # the check's discriminating power: is EN2002b's batch-4 RTTM different from the batch-32 one?
    res['batch4_vs_b32_EN2002b_identical'] = {
        'diarizen': sha(root / 'outputs/diarizen-gpu-batch4-sdm/EN2002b.rttm') == sha(root / 'outputs/diarizen-b32-sdm/EN2002b.rttm'),
        'diarizen-v2': sha(root / 'outputs/diarizen-v2-sdm/EN2002b.rttm') == sha(root / 'outputs/diarizen-v2-b32-sdm/EN2002b.rttm')}
res['other_models_identical'] = {k: v for k, v in (ev.get('identical') or {}).items() if k != 'diarizen'}
print(json.dumps(res, indent=1)[:4000])
out.write_text(json.dumps(res, indent=1))
