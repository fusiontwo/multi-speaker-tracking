"""Check Movies edit counts against the release scorer and MeetEval on identical character streams."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys

from meeteval.wer.wer.cp import cp_word_error_rate
from meeteval.wer.wer.utils import kaldialign_edit_distance


parser = argparse.ArgumentParser()
parser.add_argument('--pilot',action='store_true',help='Check the recorded nonempty pilot before evaluating the full split.')
args = parser.parse_args()
base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
scorer = root/'src/sglang-eval'
lock = json.loads((base/'locks/moss-scorer.json').read_text())
module = 'benchmarks/metrics/transcribe_diarize_metrics.py'
assert hashlib.sha256((scorer/module).read_bytes()).hexdigest()==lock['files'][module]
sys.path.insert(0,str(scorer))
from benchmarks.metrics import transcribe_diarize_metrics as metrics

assert metrics._rapidfuzz_levenshtein is not None
folder = root/'outputs/moss-movies-paper'
report = dict(scorer_revision=lock['revision'],meeteval=importlib.metadata.version('meeteval'),
              kaldialign=importlib.metadata.version('kaldialign'),rapidfuzz=importlib.metadata.version('rapidfuzz'),
              rapidfuzz_module=metrics._rapidfuzz_levenshtein.distance.__module__,references={})
for tag,data,file in [('timed','moss-movies','score'),('untimed','moss-movies-original','score-untimed')]:
    path = folder/(file+('-pilot' if args.pilot else '')+'.json')
    score = json.loads(path.read_text())
    manifest = root/'data'/data/'validation/metadata.jsonl'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==score['metadata_sha256']
    refs = {row['file_name']:row['transcription'] for line in manifest.read_text().splitlines() if (row:=json.loads(line))}
    inputs = {r['sample']:r for r in score['inputs']}
    rows = {}
    totals = Counter()
    for saved in score['appendix']['samples']:
        uid = saved['sample']
        item = inputs[uid]
        raw = (folder/item['prediction']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item['prediction_sha256'] and uid not in rows
        ref, hyp = refs[uid],json.loads(raw)['raw_text']
        for pattern in (r'\s*\(.*?\)', r'<.*?>', r'\[(?!S\d+\]).*?\]'):
            ref, hyp = re.sub(pattern,'',ref), re.sub(pattern,'',hyp)
        clean_ref,clean_hyp = metrics.clean_no_speaker(ref),metrics.clean_no_speaker(hyp)
        fast = metrics._char_stats(clean_ref,clean_hyp)
        other = kaldialign_edit_distance(list(clean_ref),list(clean_hyp))
        assert other['total']==fast.errors==saved['cer_errors'] and other['ref_len']==fast.ref_chars==saved['cer_chars']
        details = dict(cer_insertions=other['ins'],cer_deletions=other['del'],cer_substitutions=other['sub'],
                       cer_chars=other['ref_len'],cer_errors=other['total'])
        fast_cp = metrics.cp_cer_stats(ref,hyp)
        assert (fast_cp.valid,fast_cp.ref_chars,fast_cp.errors)==(saved['cp_valid'],saved['cp_chars'],saved['cp_errors'])
        if fast_cp.valid:
            speakers = [metrics.split_clean_by_speaker(text,implicit_single_speaker=implicit)
                        for text,implicit in [(ref,False),(hyp,True)]]
            # Each character is one scoring token. The normalized per-speaker texts contain no whitespace.
            r,h = [{k:' '.join(v) for k,v in side.items()} for side in speakers]
            cp = cp_word_error_rate(r,h,reference_sort=False,hypothesis_sort=False)
            assert cp.errors==fast_cp.errors and cp.length==fast_cp.ref_chars
            details.update(cp_insertions=cp.insertions,cp_deletions=cp.deletions,cp_substitutions=cp.substitutions,
                           cp_chars=cp.length,cp_errors=cp.errors)
        else:
            assert fast_cp.errors==fast_cp.ref_chars==0
        totals.update(details)
        rows[uid] = dict(prediction_sha256=item['prediction_sha256'],cp_valid=saved['cp_valid'],**details)
    assert len(rows)==len(inputs)==(1 if args.pilot else 800)
    if not args.pilot:
        assert rows.keys()==refs.keys()
    for prefix in ('cer','cp'):
        assert totals[prefix+'_errors']==sum(totals[prefix+'_'+k] for k in ('insertions','deletions','substitutions'))
    report['references'][tag] = dict(recordings=len(rows),cp_valid=sum(r['cp_valid'] for r in rows.values()),
                                      original_score_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                      totals=dict(totals),rows=rows)
    print(tag,len(rows),dict(totals),flush=True)
if not args.pilot:
    (base/'evidence/inputs/moss-movies-scorer-parity.json').write_text(json.dumps(report,indent=2)+'\n')
