"""Re-score DiariZen A/B system RTTMs with the audit's own DER implementation (dscore-equivalent: no UEM ->
per-file [min onset, max offset] of ref+sys turns, collar 0, overlap scored).

Usage: python rescore_diarizen.py OUT.json
"""
import hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from der import load_rttm, score_corpus, dscore_uem

ROOT = Path('/home/yereum/speech-official-XyMSS1')
O = ROOT / 'outputs'
DZ = ROOT / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def overall(path):
    for line in open(path):
        if line.startswith('*** OVERALL ***'):
            return float(line.split()[3])


# condition -> (reference RTTM path(s), A folder, B folder, stored-score file name, master value A, master value B)
C = {
    's80 AMI SDM': ([DZ / 'AMI/rttm'], 'diarizen-gpu-batch4-sdm', 'diarizen-independent-sdm-3', 'dscore.txt'),
    'v2 AMI SDM': ([DZ / 'AMI/rttm'], 'diarizen-v2-sdm', 'diarizen-v2-independent-sdm', 'dscore.txt'),
    's80 AliMeeting': ([DZ / 'AliMeeting/rttm'], 'diarizen-alimeeting', 'diarizen-independent-alimeeting', 'dscore.txt'),
    'v2 AliMeeting': ([DZ / 'AliMeeting/rttm'], 'diarizen-v2-alimeeting', 'diarizen-v2-independent-alimeeting', 'dscore.txt'),
    'v2 AISHELL-4 sox-R': ([DZ / 'AISHELL4/rttm'], 'diarizen-v2-aishell4-soxr', 'diarizen-v2-independent-aishell4-soxr', 'dscore.txt'),
    's80 AISHELL-4 clock A/B': ([DZ / 'AISHELL4/rttm'], 'diarizen-aishell4-sox', 'diarizen-independent-aishell4', 'dscore.txt'),
    's80 AISHELL-4 sox-R A': ([DZ / 'AISHELL4/rttm'], 'diarizen-aishell4-soxr', None, 'dscore.txt'),
    's80 NSF (chime ref)': ([ROOT / 'data/diarizen-nsf-reference/rttm'], 'diarizen-nsf', 'diarizen-independent-nsf', None),
    'v2 NSF (chime ref)': ([ROOT / 'data/diarizen-nsf-reference/rttm'], 'diarizen-v2-nsf', 'diarizen-v2-independent-nsf', 'dscore.txt'),
    's80 MSDWild': ([ROOT / 'data/diarization-benchmarks/msdwild/rttm'], 'diarizen-msdwild', 'diarizen-independent-msdwild', 'dscore.txt'),
    'v2 MSDWild': ([ROOT / 'data/diarization-benchmarks/msdwild/rttm'], 'diarizen-v2-msdwild', 'diarizen-v2-independent-msdwild', 'dscore.txt'),
    's80 RAMC (publisher ref)': ([ROOT / 'data/diarization-benchmarks/ramc/rttm'], 'diarizen-ramc', 'diarizen-independent-ramc', 'dscore.txt'),
    'v2 RAMC (publisher ref)': ([ROOT / 'data/diarization-benchmarks/ramc/rttm'], 'diarizen-v2-ramc', 'diarizen-v2-independent-ramc', 'dscore.txt'),
    's80 RAMC (two-participant ref)': (['RAMC2'], 'diarizen-ramc', 'diarizen-independent-ramc', 'dscore-two-participants.txt'),
    'v2 RAMC (two-participant ref)': (['RAMC2'], 'diarizen-v2-ramc', 'diarizen-v2-independent-ramc', 'dscore-two-participants.txt'),
    's80 VoxConverse': (['VOX'], 'diarizen-voxconverse', 'diarizen-independent-voxconverse', 'dscore.txt'),
    'v2 VoxConverse': (['VOX'], 'diarizen-v2-voxconverse', 'diarizen-v2-independent-voxconverse', 'dscore.txt'),
}


def refs_for(spec, folder):
    if spec == ['VOX']:
        return [folder / 'reference.txt']
    if spec == ['RAMC2']:
        return [ROOT / 'data/ramc-speaker-reference/rttm']
    return spec


def main(out):
    res = {}
    for name, (refspec, a, b, stored) in C.items():
        entry = {}
        for side, folder in (('A', a), ('B', b)):
            if folder is None:
                continue
            f = O / folder
            hyps = sorted(f.glob('*.rttm'))
            refs = refs_for(refspec, f)
            ref = {}
            for r in refs:
                ref.update(load_rttm(r))
            hyp = {}
            for h in hyps:
                d = load_rttm(h)
                for u, v in d.items():
                    assert u not in hyp, (h, u)
                    hyp[u] = v
            # dscore scores every file present in ref or sys
            uem = dscore_uem(ref, hyp)
            uris = sorted(uem)
            der, tot, per = score_corpus(ref, hyp, uem, uris)
            stored_val = overall(f / stored) if stored and (f / stored).is_file() else None
            entry[side] = dict(folder=str(f), n_hyp_files=len(hyps), n_hyp_uris=len(hyp), n_ref_uris=len(ref),
                               ref_only=sorted(set(ref) - set(hyp)), hyp_only=sorted(set(hyp) - set(ref)),
                               refs=[str(r) for r in refs], ref_sha256=[sha(r) for r in refs] if len(refs) < 5 else None,
                               DER=der, total_ref_speech_s=tot['total'], miss=tot['miss'], fa=tot['fa'], conf=tot['conf'],
                               stored=stored_val, diff_vs_stored=None if stored_val is None else der - stored_val,
                               hyp_sha256={h.name: sha(h) for h in hyps})
            print(f"{name:32s} {side} files={len(hyps):4d} ref_uris={len(ref):4d} refonly={len(entry[side]['ref_only'])} "
                  f"hyponly={len(entry[side]['hyp_only'])} DER={der:.6f} stored={stored_val} total={tot['total']:.3f}", flush=True)
        if 'A' in entry and 'B' in entry:
            same = entry['A']['hyp_sha256'] == entry['B']['hyp_sha256']
            ndiff = sum(1 for k in entry['A']['hyp_sha256'] if entry['A']['hyp_sha256'].get(k) != entry['B']['hyp_sha256'].get(k))
            entry['A_B_identical_rttms'] = same
            entry['A_B_differing_rttms'] = ndiff
            print(f"{'':32s} A/B identical RTTM set: {same} (differing files: {ndiff})", flush=True)
        res[name] = entry
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
