"""Check dscore's exact per-meeting error times against both original AISHELL-4 evaluations."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
SCORER = ROOT / 'src/diarizen/dscore'
sys.path.insert(0, str(SCORER))
from score import gen_uem, load_rttms, merge_turns, trim_turns
from scorelib import metrics
from scorelib.rttm import write_rttm
from scorelib.uem import write_uem


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def components(reference, hypotheses, out):
    ref, _ = load_rttms([reference])
    hyp, ids = load_rttms(hypotheses)
    ref = [turn for turn in ref if turn.file_id in ids]
    uem = gen_uem(ref, hyp)
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_rttm(tmp/'ref', merge_turns(trim_turns(ref, uem)))
        write_rttm(tmp/'hyp', merge_turns(trim_turns(hyp, uem)))
        write_uem(tmp/'uem', uem)
        argv = [metrics.MDEVAL_BIN, '-af', '-r', tmp/'ref', '-s', tmp/'hyp', '-c', '0', '-u', tmp/'uem']
        native = subprocess.check_output(argv, stderr=subprocess.STDOUT)
    out.write_bytes(native)
    decoded = native.decode()
    keys = [key.strip().removeprefix('f=') for key in metrics.FILE_REO.findall(decoded)]
    assert len(keys) == len(ids)+1 and set(keys) == ids | {'ALL'}
    values = {}
    for key, regex in [('reference', metrics.SCORED_SPEAKER_REO), ('miss', metrics.MISS_SPEAKER_REO),
                       ('false_alarm', metrics.FA_SPEAKER_REO), ('confusion', metrics.ERROR_SPEAKER_REO)]:
        # md-eval emits exactly six decimal places in seconds.
        times = [int(Decimal(v)*1_000_000) for v in regex.findall(decoded)]
        values[key] = dict(zip(keys, times, strict=True))
        assert sum(values[key][uid] for uid in ids) == values[key]['ALL']
    return {uid: {key: by_id[uid] for key, by_id in values.items()} for uid in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    reference = ROOT/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AISHELL4/rttm'
    out = ROOT/'outputs/diarizen-aishell-dscore-components'
    out.mkdir(exist_ok=True)
    scope = 'single' if args.pilot else 'full'
    report = dict(scope=scope, reference_sha256=digest(reference), md_eval_sha256=digest(Path(metrics.MDEVAL_BIN)),
                  time_unit='microseconds', models={})
    for model in ('diarizen', 'diarizen-v2'):
        receipts = json.loads((BASE/'evidence/inputs'/(model+'-aishell-independent.json')).read_bytes())
        assert report['reference_sha256'] == receipts['reference_sha256']
        focus = receipts['single_hypothesis_substitution']['uid']
        rows = {r['uid']:r for r in receipts['rows'] if not args.pilot or r['uid']==focus}
        assert len(rows) == (1 if args.pilot else 20)
        runs = {}
        native_hashes = {}
        for env, suffix in [('primary', '-aishell4-sox'), ('independent', '-independent-aishell4')]:
            files = [ROOT/'outputs'/(model+suffix)/(uid+'.rttm') for uid in sorted(rows)]
            assert all(digest(p) == rows[p.stem][env]['rttm_sha256'] for p in files)
            raw = out/(model+'-'+env+'-'+scope+'.txt')
            runs[env] = components(reference, files, raw)
            native_hashes[env] = digest(raw)
            for uid, row in runs[env].items():
                expected = (receipts[env+'_DER'] if not args.pilot else rows[focus][env]['DER']) if uid=='ALL' else rows[uid][env]['DER']
                actual = 100 * (row['miss']+row['false_alarm']+row['confusion']) / row['reference']
                assert abs(actual-expected) < 1e-8, (model,env,uid,actual,expected)
        deltas = {}
        for uid, a in runs['primary'].items():
            b = runs['independent'][uid]
            assert a['reference']==b['reference']
            deltas[uid] = {key:b[key]-a[key] for key in ('miss','false_alarm','confusion')}
        report['models'][model] = dict(runs=runs, independent_minus_primary=deltas, native_output_sha256=native_hashes)
        print(model, scope, focus, deltas[focus], deltas['ALL'], flush=True)
    dest = BASE/'evidence/inputs'/('diarizen-aishell-error-components-'+scope+'.json')
    dest.write_text(json.dumps(report, indent=2)+'\n')


if __name__=='__main__':
    main()
