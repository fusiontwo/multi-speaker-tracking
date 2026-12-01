"""A/B separation check: inodes, hard-link counts, mtime ranges and the interpreter recorded in each scored folder.
Usage: python ab_separation.py OUT.json
"""
import json, os, sys
from pathlib import Path

O = Path('/home/yereum/speech-official-XyMSS1/outputs')
PAIRS = {
    'community sdm': ('community-benchmark-sdm', 'community-benchmark-independent-sdm'),
    'community ihm': ('community-benchmark-ihm', 'community-benchmark-independent-ihm'),
    'community aishell4': ('community-benchmark-aishell4', 'community-benchmark-independent-aishell4'),
    'community alimeeting ch1': ('community-benchmark-alimeeting-channel1', 'community-benchmark-independent-alimeeting-channel1'),
    'community voxconverse': ('community-benchmark-voxconverse', 'community-benchmark-independent-voxconverse'),
    'community ramc': ('community-benchmark-ramc', 'community-benchmark-independent-ramc'),
    'community ava excerpts': ('community-benchmark-ava-excerpts', 'community-benchmark-independent-ava-excerpts'),
    'diarizen s80 sdm': ('diarizen-gpu-batch4-sdm', 'diarizen-independent-sdm-3'),
    'diarizen v2 sdm': ('diarizen-v2-sdm', 'diarizen-v2-independent-sdm'),
    'diarizen s80 alimeeting': ('diarizen-alimeeting', 'diarizen-independent-alimeeting'),
    'diarizen v2 alimeeting': ('diarizen-v2-alimeeting', 'diarizen-v2-independent-alimeeting'),
    'diarizen v2 aishell4 soxr': ('diarizen-v2-aishell4-soxr', 'diarizen-v2-independent-aishell4-soxr'),
    'diarizen s80 nsf': ('diarizen-nsf', 'diarizen-independent-nsf'),
    'diarizen v2 nsf': ('diarizen-v2-nsf', 'diarizen-v2-independent-nsf'),
    'diarizen s80 msdwild': ('diarizen-msdwild', 'diarizen-independent-msdwild'),
    'diarizen v2 msdwild': ('diarizen-v2-msdwild', 'diarizen-v2-independent-msdwild'),
    'diarizen s80 ramc': ('diarizen-ramc', 'diarizen-independent-ramc'),
    'diarizen v2 ramc': ('diarizen-v2-ramc', 'diarizen-v2-independent-ramc'),
    'diarizen s80 voxconverse': ('diarizen-voxconverse', 'diarizen-independent-voxconverse'),
    'diarizen v2 voxconverse': ('diarizen-v2-voxconverse', 'diarizen-v2-independent-voxconverse'),
    'lseend test': ('lseend-native-test', 'lseend-native-independent-test'),
    'lseend dev': ('lseend-native-dev', 'lseend-native-independent-dev'),
    'lseend test oracle sad': ('lseend-native-test-oracle-sad', 'lseend-native-independent-test-oracle-sad'),
}


def files(d):
    out = {}
    for p in d.rglob('*'):
        if p.is_file() and not p.is_symlink():
            st = p.stat()
            out[str(p.relative_to(d))] = (st.st_ino, st.st_nlink, st.st_mtime, st.st_size)
    return out


def main(outp):
    res = {}
    for name, (a, b) in PAIRS.items():
        A, B = files(O / a), files(O / b)
        ia = {v[0] for v in A.values()}
        shared = sorted(k for k, v in B.items() if v[0] in ia)
        multi_a = sorted(k for k, v in A.items() if v[1] > 1)
        multi_b = sorted(k for k, v in B.items() if v[1] > 1)
        def rng(F, suffix):
            ts = [v[2] for k, v in F.items() if k.endswith(suffix)]
            return (min(ts), max(ts), len(ts)) if ts else None
        ext = '.rttm' if 'lseend' not in name else '.h5'
        cmd = {}
        for side, d in (('A', a), ('B', b)):
            c = O / d / 'command.json'
            cmd[side] = json.loads(c.read_text())[0] if c.is_file() else None
        ra, rb = rng(A, ext), rng(B, ext)
        import time
        fmt = lambda r: None if r is None else (time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r[0])),
                                                time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r[1])), r[2])
        res[name] = dict(A=a, B=b, n_files_A=len(A), n_files_B=len(B), shared_inodes_B_with_A=shared,
                         hardlinked_A=multi_a, hardlinked_B=multi_b, mtime_A=fmt(ra), mtime_B=fmt(rb),
                         python_A=cmd['A'], python_B=cmd['B'],
                         overlap_in_time=(ra and rb and not (ra[1] < rb[0] or rb[1] < ra[0])))
        print(f"{name:28s} sharedInodes={len(shared):3d} hlA={len(multi_a):3d} hlB={len(multi_b):3d} "
              f"A{fmt(ra)} B{fmt(rb)} pyA={cmd['A'] and Path(cmd['A']).parts[-3]} pyB={cmd['B'] and Path(cmd['B']).parts[-3]}")
    Path(outp).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
