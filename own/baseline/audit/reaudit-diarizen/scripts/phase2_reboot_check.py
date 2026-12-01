"""Phase 2: the s80-md-v2 VoxConverse installation-B condition after the 11:40 power loss. The damaged first attempt
(*.interrupted-reboot-20261129-1140) must not be used; the scored folder must be a run from nothing.
Usage: python3 -I phase2_reboot_check.py <artifacts> <baseline> <out.json>"""
import hashlib, json, re, subprocess, sys
from pathlib import Path

root, base, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
O = root / 'outputs'
N = O / 'diarizen-v2-independent-b32-voxconverse'
I = O / 'diarizen-v2-independent-b32-voxconverse.interrupted-reboot-20261129-1140'
A = O / 'diarizen-v2-b32-voxconverse'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def birth(p):
    r = subprocess.run(['stat', '-c', '%W', str(p)], capture_output=True, text=True).stdout.strip()
    return float(r) if r and r != '0' else None


ri = {r['uri']: r for r in json.loads((I / 'recordings.json').read_text())}
damaged = sorted(u for u, r in ri.items() if sha(I / (u + '.rttm')) != r['output_sha256'])
res = dict(interrupted=dict(folder=str(I), birth=birth(I), records=len(ri), rttm_files=len(list(I.glob('*.rttm'))),
                            zero_byte=sorted(p.stem for p in I.glob('*.rttm') if p.stat().st_size == 0), hash_mismatch=damaged,
                            has_dscore=(I / 'dscore.txt').exists()))
rn = json.loads((N / 'recordings.json').read_text())
rttms = sorted(N.glob('*.rttm'))
nb = birth(N)
ino_i = {(p.stat().st_dev, p.stat().st_ino) for p in I.iterdir()}
res['rerun'] = dict(folder=str(N), birth=nb, command_birth=birth(N / 'command.json'), command=json.loads((N / 'command.json').read_text()),
                    records=len(rn), rttm_files=len(rttms), earliest_rttm_birth=min(birth(p) for p in rttms),
                    rttm_born_before_folder=sum(birth(p) < nb for p in rttms), shared_inodes_with_interrupted=len({(p.stat().st_dev, p.stat().st_ino) for p in N.iterdir()} & ino_i),
                    nlink_gt1=sum(p.stat().st_nlink > 1 for p in rttms), dscore_overall=[l for l in (N / 'dscore.txt').read_text().splitlines() if 'OVERALL' in l][:1],
                    reference_txt_sha256=sha(N / 'reference.txt'))
res['rerun']['equal_to_A'] = sum((N / p.name).read_bytes() == (A / p.name).read_bytes() for p in rttms)
undamaged = [u for u in ri if u not in damaged]
res['rerun']['equal_to_undamaged_first_attempt'] = [sum((N / (u + '.rttm')).read_bytes() == (I / (u + '.rttm')).read_bytes() for u in undamaged), len(undamaged)]
log = (root / 'logs/diarizen-v2-independent-b32-voxconverse.log').read_bytes()
text = log.replace(b'\x00', b'').decode(errors='replace').splitlines()
res['log'] = dict(nul_bytes=log.count(b'\x00'), configuration_loads=[i + 1 for i, l in enumerate(text) if l.startswith('Loaded configuration:')],
                  assertion_lines=[i + 1 for i, l in enumerate(text) if l.startswith('AssertionError')],
                  inference_lines_after_last_load=sum(1 for l in text[[i for i, l in enumerate(text) if l.startswith('Loaded configuration:')][-1]:] if l.startswith('inference ')))
q = (root / 'logs/remediation-gpu-rest.log').read_text().splitlines()
res['queue_log'] = [l for l in q if 'diarizen-v2-independent-b32-voxconverse' in l or 'rebooted' in l or ('OVERALL' in l and q.index(l) > len(q) - 40)][-12:]
hits = []
for sub in ('tools', 'recipes', 'evidence', 'research_baseline'):
    r = subprocess.run(['grep', '-rl', 'interrupted-reboot', str(base / sub)], capture_output=True, text=True).stdout.split()
    hits += [str(Path(h).relative_to(base)) for h in r]
for f in ('master_evaluation.csv', 'official_protocol_manifest.json'):
    if 'interrupted-reboot' in (base / f).read_text():
        hits.append(f)
res['files_naming_interrupted_folder'] = hits
res['process_argv_observed'] = (base / 'audit/reaudit-diarizen/out/phase2/process_argv_17856.txt').read_text()
print(json.dumps(res, indent=1))
out.write_text(json.dumps(res, indent=1))
