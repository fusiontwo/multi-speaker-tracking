"""Re-score Community-1 benchmark RTTMs (written by the official benchmark) with the audit's own DER implementation.

For each scored A/B folder: hypothesis = <folder>/<protocol>.test/rttm/<uri>.rttm; reference = protocol/truth/<uri>.rttm
(resolved), or for AMI the pyannote AMI-diarization-setup only_words RTTM read directly from src/pyami; UEM =
protocol/test.uem, and for AMI additionally the pyami uems/test/<uri>.uem. RAMC is scored against the two-participant
reference the repository adopted (data/ramc-speaker-reference) and against the publisher reference.
Usage: python rescore_community.py OUT.json
"""
import csv, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from der import load_rttm, load_uem, score_corpus

ROOT = Path('/home/yereum/speech-official-XyMSS1')
O = ROOT / 'outputs'
BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
PYAMI = ROOT / 'src/pyami'

master = {}
for r in csv.DictReader(open(BASE / 'master_evaluation.csv')):
    if r['model'] == 'community' and r['environment_a_score']:
        master[r['dataset']] = (float(r['environment_a_score']), float(r['environment_b_score']), r['status'])

C = {
    'AMI test sdm': ('sdm', 'community-benchmark-sdm', 'community-benchmark-independent-sdm'),
    'AMI test ihm': ('ihm', 'community-benchmark-ihm', 'community-benchmark-independent-ihm'),
    'AISHELL-4 test': ('aishell4', 'community-benchmark-aishell4', 'community-benchmark-independent-aishell4'),
    'AliMeeting test channel 1': ('alimeeting', 'community-benchmark-alimeeting-channel1', 'community-benchmark-independent-alimeeting-channel1'),
    'VoxConverse v0.3 test': ('voxconverse', 'community-benchmark-voxconverse', 'community-benchmark-independent-voxconverse'),
    'RAMC test': ('ramc', 'community-benchmark-ramc', 'community-benchmark-independent-ramc'),
    'AVA-AVD test': ('ava', 'community-benchmark-ava-excerpts', 'community-benchmark-independent-ava-excerpts'),
    'MSDWild few.val': ('msdwild', 'community-benchmark-msdwild', 'community-benchmark-independent-msdwild'),
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main(out):
    res = {}
    for name, (mode, a, b) in C.items():
        entry = {}
        for side, folder in (('A', a), ('B', b)):
            f = O / folder
            proto = f'Eval{mode}.SpeakerDiarization.Benchmark.test'
            hyps = sorted((f / proto / 'rttm').glob('*.rttm'))
            uris = [l.strip() for l in (f / 'protocol/test.lst').read_text().splitlines() if l.strip()]
            hyp = {}
            for h in hyps:
                d = load_rttm(h)
                assert set(d) <= {h.stem}, (h, set(d))
                hyp[h.stem] = d.get(h.stem, {})
            uem = load_uem(f / 'protocol/test.uem')
            variants = {}
            # reference as used by the run (resolved symlink or written file)
            ref = {}
            for u in uris:
                p = (f / 'protocol/truth' / (u + '.rttm')).resolve()
                ref.update(load_rttm(p, keep_uris={u}))
            variants['run_reference'] = ref
            if mode in ('sdm', 'ihm'):
                ref2 = {}
                uem2 = {}
                for u in uris:
                    ref2.update(load_rttm(PYAMI / 'only_words/rttms/test' / (u + '.rttm'), keep_uris={u}))
                    uem2.update(load_uem(PYAMI / 'uems/test' / (u + '.uem')))
                variants['pyami_only_words'] = ref2
                entry.setdefault('uem_equal_pyami', {})[side] = all(sorted(uem[u]) == sorted(uem2[u]) for u in uris)
            if mode == 'ramc':
                ref3 = {}
                for u in uris:
                    ref3.update(load_rttm(ROOT / 'data/ramc-speaker-reference' / (u + '.rttm'), keep_uris={u}))
                variants['two_participant'] = ref3
            sres = dict(folder=str(f), n_list=len(uris), n_hyp=len(hyps), hyp_minus_list=sorted(set(hyp) - set(uris)),
                        list_minus_hyp=sorted(set(uris) - set(hyp)), hyp_sha256={h.name: sha(h) for h in hyps})
            for vname, r in variants.items():
                der, tot, per = score_corpus(r, hyp, uem, uris)
                sres[vname] = dict(DER=der, total=tot['total'], miss=tot['miss'], fa=tot['fa'], conf=tot['conf'],
                                   per_file={u: per[u] for u in uris})
                print(f"{name:26s} {side} list={len(uris):4d} hyp={len(hyps):4d} ref[{vname}] DER={der:.6f} total={tot['total']:.3f}",
                      flush=True)
            mv = master.get(name)
            if mv:
                sres['master_value'] = mv[0] if side == 'A' else mv[1]
                sres['master_status'] = mv[2]
            entry[side] = sres
        same = entry['A']['hyp_sha256'] == entry['B']['hyp_sha256']
        nd = sum(1 for k in entry['A']['hyp_sha256'] if entry['A']['hyp_sha256'].get(k) != entry['B']['hyp_sha256'].get(k))
        entry['A_B_identical_rttms'] = same
        entry['A_B_differing_rttms'] = nd
        print(f"{'':26s} master A/B = {master.get(name)}  A/B identical RTTMs: {same} (differing {nd})", flush=True)
        for side in 'AB':
            for k in list(entry[side]):
                if isinstance(entry[side][k], dict) and 'per_file' in entry[side][k]:
                    pass
        res[name] = entry
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
