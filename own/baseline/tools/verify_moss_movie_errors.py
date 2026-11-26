"""Attribute the full Movies CER numerator to decoded recordings and verify both reference releases."""
import hashlib
import json
from pathlib import Path
import re
from decimal import Decimal, ROUND_CEILING

from moss_runs import targets

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
folder = ROOT/'outputs/moss-movies-paper'
config = ROOT/'models/moss/generation_config.json'
cap = json.loads(config.read_text())['max_new_tokens']
assert cap == 5120
report = dict(release_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(), token_cap=cap, references={})
reference_stats = {}
for tag, name in [('timed','score.json'), ('untimed','score-untimed.json')]:
    path = folder/name
    score = json.loads(path.read_text())
    stats = {r['sample']:r for r in score['appendix']['samples']}
    reference_stats[tag] = stats
    files = {r['sample']:r for r in score['inputs']}
    assert len(stats)==len(files)==800 and stats.keys()==files.keys()
    totals = dict(cer_errors=0,cer_chars=0,cp_errors=0,cp_chars=0)
    capped, empty, unknown = [], [], []
    for uid in sorted(files):
        row = files[uid]
        dest = folder/row['prediction']
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==row['prediction_sha256']
        generation = json.loads(dest.read_text())['generation']
        assert generation['max_new_tokens']==cap and not generation['do_sample']
        detail = stats[uid]
        for k in totals:
            totals[k] += detail[k]
        if not detail['cer_chars']:
            empty.append(uid)
        if 'generated_tokens' not in generation:
            unknown.append(uid)
        elif generation['generated_tokens']==cap:
            capped.append(dict(sample=uid, audio_sha256=row['audio_sha256'], prediction_sha256=row['prediction_sha256'],
                               prompt_tokens=generation['prompt_tokens'], **{k:detail[k] for k in totals}))
    assert abs(100*totals['cer_errors']/totals['cer_chars']-score['appendix']['cer_no_spk'])<1e-9
    assert abs(100*totals['cp_errors']/totals['cp_chars']-score['appendix']['cp_cer'])<1e-9
    report['references'][tag] = dict(recordings=len(files), score_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        aggregate=totals, empty_reference_after_cleaning=empty, token_count_unlogged=unknown,
        capped=capped, capped_cer_errors=sum(r['cer_errors'] for r in capped),
        capped_cp_errors=sum(r['cp_errors'] for r in capped))
    print(tag,totals,len(capped),len(empty),len(unknown),flush=True)
texts = {}
for tag,name in [('timed','moss-movies'),('untimed','moss-movies-original')]:
    metadata = ROOT/'data'/name/'validation/metadata.jsonl'
    texts[tag] = {row['file_name']:row['transcription'] for line in metadata.read_text().splitlines()
                  if (row:=json.loads(line))}
changed = []
for uid,timed in reference_stats['timed'].items():
    untimed = reference_stats['untimed'][uid]
    if timed['cp_valid']!=untimed['cp_valid']:
        tags = {tag:sorted(set(re.findall(r'\[S\d+\]',text[uid]))) for tag,text in texts.items()}
        changed.append(dict(sample=uid,speaker_tags=tags,timed=timed,untimed=untimed))
report['changed_cp_eligibility'] = changed
timed = report['references']['timed']
outlier, = timed['capped']
totals = timed['aggregate']
assert totals['cp_chars'] == totals['cer_chars']
bounds = {}
for prefix, published in zip(('cer', 'cp'), targets['movies'][:2]):
    denominator = totals[prefix+'_chars']
    other_errors = sum(row[prefix+'_errors'] for uid, row in reference_stats['timed'].items() if uid != outlier['sample'])
    assert outlier[prefix+'_errors'] == totals[prefix+'_errors'] - other_errors
    upper = (Decimal(str(published)) + Decimal('.005')) * denominator / 100
    highest_error_count_rounding_to_paper = int(upper.to_integral_value(rounding=ROUND_CEILING)) - 1
    bounds[prefix] = dict(reference_characters=denominator, errors_other_799=other_errors,
                          lowest_full_split_percent_with_other_799_fixed=100*other_errors/denominator,
                          published_percent=published, max_errors_at_published_precision=highest_error_count_rounding_to_paper,
                          min_error_reduction_needed_from_other_799=max(0,other_errors-highest_error_count_rounding_to_paper))
report['timed_outlier_bound'] = dict(
    scope='Algebraic bound with all 800 references retained and only the single capped prediction free to change.',
    sample=outlier['sample'], bounds=bounds,
    cp_minus_cer_error_count_capped=outlier['cp_errors']-outlier['cer_errors'],
    cp_minus_cer_error_count_other_799=bounds['cp']['errors_other_799']-bounds['cer']['errors_other_799'])
(BASE/'evidence/inputs/moss-movies-error-counts.json').write_text(json.dumps(report,indent=2)+'\n')
