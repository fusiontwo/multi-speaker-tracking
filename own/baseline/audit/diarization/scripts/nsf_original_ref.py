"""Score DiariZen NOTSOFAR-1 A/B RTTMs against the original (unnormalized) reference and the reconstructed one."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from der import load_rttm, score_corpus, dscore_uem
O = Path('/home/yereum/speech-official-XyMSS1/outputs'); D = Path('/home/yereum/speech-official-XyMSS1/data')
refs = {'original': D / 'diarization-benchmarks/nsf/rttm', 'reconstructed_chime_normalized': D / 'diarizen-nsf-reference/rttm'}
res = {}
for f in ['diarizen-nsf', 'diarizen-independent-nsf', 'diarizen-v2-nsf', 'diarizen-v2-independent-nsf']:
    hyp = {}
    for h in sorted((O / f).glob('*.rttm')):
        hyp.update(load_rttm(h))
    for name, rp in refs.items():
        ref = load_rttm(rp)
        uem = dscore_uem(ref, hyp)
        der, tot, _ = score_corpus(ref, hyp, uem, sorted(uem))
        res[f'{f} {name}'] = dict(DER=der, total=tot['total'])
        print(f, name, round(der, 6), round(tot['total'], 3))
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
