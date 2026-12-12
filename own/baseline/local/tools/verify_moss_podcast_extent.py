"""Measure the end of decoded speech against every published Podcast annotation."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import statistics
import sys

from moss_runs import base, root, read_run, targets

parser = argparse.ArgumentParser()
parser.add_argument('--pilot',action='store_true')
parser.add_argument('--independent',action='store_true')
args = parser.parse_args()
run = 'moss-google'+('-independent' if args.independent else '')
environment = 'moss-independent' if args.independent else 'moss'
folder = root/'outputs'/run
score = folder/('score-pilot.json' if args.pilot else 'score.json')
if not args.pilot:
    assert read_run(folder,'google',environment)['all_valid']
data = json.loads(score.read_text())
scorer = root/'src/sglang-eval'
module = 'benchmarks/metrics/transcribe_diarize_metrics.py'
lock = json.loads((base/'locks/moss-scorer.json').read_text())
assert hashlib.sha256((scorer/module).read_bytes()).hexdigest()==lock['files'][module]
sys.path.insert(0,str(scorer))
from benchmarks.metrics.transcribe_diarize_metrics import clean_no_speaker, split_clean_by_speaker
sys.path.insert(0,str(root/'env/edlib-alignment-overlay'))
import edlib
from scipy.optimize import linear_sum_assignment

def appendix(text):
    for pattern in (r'\s*\(.*?\)',r'<.*?>',r'\[(?!S\d+\]).*?\]'):
        text = re.sub(pattern,'',text)
    return text

def normalized(text):
    return clean_no_speaker(appendix(text))

def align(reference, prediction, turns, cutoff):
    ref, hyp = normalized(reference), normalized(prediction)
    parts = [normalized(text) for _,_,text in turns]
    assert ''.join(parts)==ref
    after = b''.join(bytes([start>cutoff])*len(part) for (start,_,_),part in zip(turns,parts,strict=True))
    path = edlib.align(hyp,ref,mode='NW',task='path')
    offset = 0
    counts = dict.fromkeys('=XID',0)
    late = dict.fromkeys('=XD',0)
    for length,op in re.findall(r'(\d+)([=XID])',path['cigar']):
        n = int(length)
        counts[op] += n
        if op!='I':
            late[op] += sum(after[offset:offset+n])
            offset += n
    assert offset==len(ref) and counts['=']+counts['X']+counts['I']==len(hyp)
    assert path['editDistance']==counts['X']+counts['I']+counts['D'] and sum(late.values())==sum(after)
    return dict(insertions=counts['I'],substitutions=counts['X'],deletions=counts['D'],errors=path['editDistance'],
                late_reference_chars=sum(after),late_matches=late['='],late_substitutions=late['X'],late_deletions=late['D'],
                cigar_sha256=hashlib.sha256(path['cigar'].encode()).hexdigest())

def cp_distance(reference,prediction):
    r = list(split_clean_by_speaker(appendix(reference),implicit_single_speaker=False).values())
    h = list(split_clean_by_speaker(appendix(prediction),implicit_single_speaker=True).values())
    size = max(len(r),len(h))
    r.extend(['']*(size-len(r)))
    h.extend(['']*(size-len(h)))
    cost = [[edlib.align(y,x,mode='NW')['editDistance'] for y in h] for x in r]
    rows, columns = linear_sum_assignment(cost)
    return sum(cost[i][j] for i,j in zip(rows,columns,strict=True)), sum(map(len,r))

manifest = root/'data/moss-google/validation/metadata.jsonl'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==data['metadata_sha256']
references = {item['file_name']:item['transcription'] for item in map(json.loads,manifest.read_text().splitlines())}
durations = json.loads((base/'evidence/inputs/moss-duration-basis.json').read_text())['google']
assert durations['manifest_sha256']==data['metadata_sha256']
bounds = {row['file']:row for row in durations['rows']}
stats = {row['sample']:row for row in data['appendix']['samples']}
if args.independent:
    frontend = json.loads((base/'evidence/inputs/moss-podcast-frontends.json').read_bytes())['rows']
    primary = root/'outputs/moss-google'
    primary_inputs = {r['sample']:r for r in json.loads((primary/'score.json').read_bytes())['inputs']}
    model_dir = root/'models/moss'
    model_revision = json.loads((base/'locks/hub.json').read_bytes())['moss']['revision']
    eos = json.loads((model_dir/'generation_config.json').read_bytes())['eos_token_id']
    eos_ids = eos if isinstance(eos,list) else [eos]
    context_limit = json.loads((model_dir/'config.json').read_bytes())['text_config']['max_position_embeddings']
rows = {}
for item in data['inputs']:
    uid = item['sample']
    raw = (folder/item['prediction']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==item['prediction_sha256']
    record = json.loads(raw)
    assert record['input_sha256']==item['audio_sha256']
    expected = references[uid]
    markers = list(re.finditer(r'\[([\d.]+)\]',expected))
    assert len(markers)%2==0 and markers
    turns = [(float(a[1]),float(b[1]),expected[a.end():b.start()]) for a,b in zip(markers[::2],markers[1::2],strict=True)]
    ref_end = max(b for _,b,_ in turns)
    assert ref_end==bounds[uid]['end']
    pred_end = max(s['end'] for s in record['segments'] if s['end'] is not None)
    words = normalized(record['raw_text'])
    parsed_words = ''.join(normalized(s['text']) for s in record['segments'])
    assert words.startswith(parsed_words)
    after = [words for start,_,words in turns if start>pred_end]
    assert len(normalized(expected))==stats[uid]['cer_chars'] and stats[uid]['cp_valid']
    alignment = align(expected,record['raw_text'],turns,pred_end)
    assert alignment['errors']==stats[uid]['cer_errors']
    assert alignment['late_reference_chars']==len(normalized(' '.join(after)))
    assert cp_distance(expected,record['raw_text'])==(stats[uid]['cp_errors'],stats[uid]['cp_chars'])
    g = record['generation']
    assert g==item['generation'] and g['max_new_tokens']==65536 and g['prompt']=='timestamps'
    rows[uid] = dict(audio_sha256=item['audio_sha256'],prediction_sha256=item['prediction_sha256'],
                     audio_seconds=bounds[uid]['physical'],reference_end=ref_end,last_complete_predicted_end=pred_end,
                     reference_minus_prediction_end=ref_end-pred_end,reference_turns_after=len(after),
                     reference_chars_starting_after=len(normalized(' '.join(after))),cer_chars=stats[uid]['cer_chars'],
                     predicted_chars=len(normalized(record['raw_text'])),cer_errors=stats[uid]['cer_errors'],
                     cp_chars=stats[uid]['cp_chars'],cp_errors=stats[uid]['cp_errors'],prompt_tokens=g['prompt_tokens'],
                     generated_tokens=g['generated_tokens'],max_new_tokens=g['max_new_tokens'],observed=g.get('observed'),alignment=alignment,
                     scored_suffix_chars_beyond_parser=len(words)-len(parsed_words),
                     ends_with_numeric_timestamp=bool(re.search(r'\[\d+(?:\.\d+)?\]\s*$',record['raw_text'])))

    if args.independent:
        obs = g['observed']
        assert record['runtime']['python'] == str(root/'env'/environment/'bin/python')
        assert record['runtime']['checkpoint'] == model_revision
        features = frontend[uid]
        assert features['audio_sha256'] == record['input_sha256'] == primary_inputs[uid]['audio_sha256']
        assert obs['prompt_ids_i64le_sha256'] == features['full_input_ids_sha256']
        assert obs['audio_placeholder_tokens'] == sum(obs['audio_feature_lengths']) == features['audio_tokens']
        assert len(obs['audio_feature_lengths']) == features['chunks']
        assert obs['audio_feature_lengths'][-1] == features['last_chunk_audio_tokens']
        assert obs['prompt_tokens'] == features['expanded_prompt_tokens'] == g['prompt_tokens']
        assert obs['generated_tokens'] == g['generated_tokens'] and obs['max_new_tokens'] == g['max_new_tokens']
        assert obs['eos_token_ids'] == eos_ids and obs['last_token_id'] == obs['final_token_ids'][-1]
        assert obs['max_position_embeddings'] == context_limit
        first_raw = (primary/primary_inputs[uid]['prediction']).read_bytes()
        assert hashlib.sha256(first_raw).hexdigest() == primary_inputs[uid]['prediction_sha256']
        first = json.loads(first_raw)
        rows[uid]['independent_decode'] = dict(
            primary_sha256=primary_inputs[uid]['prediction_sha256'],
            text_matches_primary=record['raw_text']==first['raw_text'],
            segments_match_primary=record['segments']==first['segments'],
            last_token_is_eos=obs['last_token_id'] in eos_ids,
            available_output_tokens_at_end=obs['max_new_tokens']-obs['generated_tokens'],
            available_context_tokens_at_end=context_limit-obs['prompt_tokens']-obs['generated_tokens'])

assert len(rows)==(1 if args.pilot else 25)
if not args.pilot:
    assert rows.keys()==references.keys()
total = {k:sum(row[k] for row in rows.values()) for k in ('reference_chars_starting_after','cer_chars','predicted_chars','cer_errors','cp_chars','cp_errors')}
for k in ('insertions','substitutions','deletions','late_deletions','late_substitutions','late_matches'):
    total[k] = sum(row['alignment'][k] for row in rows.values())
total['unavoidable_cer_deletions_from_lengths'] = sum(max(0,r['cer_chars']-r['predicted_chars']) for r in rows.values())
assert total['unavoidable_cer_deletions_from_lengths']<=total['cer_errors']
total['end_before_reference_by_over_60s'] = sum(r['reference_minus_prediction_end']>60 for r in rows.values())
total['without_final_numeric_timestamp'] = sum(not r['ends_with_numeric_timestamp'] for r in rows.values())
total['generated_16000_to_16999_tokens'] = sum(16000<=r['generated_tokens']<17000 for r in rows.values())
total['reached_requested_token_budget'] = sum(r['generated_tokens']==r['max_new_tokens'] for r in rows.values())
if args.independent:
    total['final_token_is_eos'] = sum(r['independent_decode']['last_token_is_eos'] for r in rows.values())
    total['raw_text_matches_primary'] = sum(r['independent_decode']['text_matches_primary'] for r in rows.values())
    total['gap_over_60s_and_final_eos'] = sum(r['reference_minus_prediction_end']>60 and
        r['independent_decode']['last_token_is_eos'] for r in rows.values())
total['cer_percent'] = 100*total['cer_errors']/total['cer_chars']
total['cp_cer_percent'] = 100*total['cp_errors']/total['cp_chars']
metrics = [total['cer_percent'],total['cp_cer_percent'],total['cp_cer_percent']-total['cer_percent']]
assert metrics==[data['appendix'][k] for k in ('cer_no_spk','cp_cer','delta_cer')]
report = dict(run=run,score_sha256=hashlib.sha256(score.read_bytes()).hexdigest(),roster_sha256=data['metadata_sha256'],
              scorer_revision=lock['revision'],alignment_engine='edlib '+importlib.metadata.version('edlib'),recordings=len(rows),metrics=metrics,
              published=targets['google'],difference_pp=[v-p for v,p in zip(metrics,targets['google'],strict=True)],
              totals=total,rows=rows)
groups = {}
for label,early in [('gap_at_most_60s',False),('gap_over_60s',True)]:
    part=[r for r in rows.values() if (r['reference_minus_prediction_end']>60)==early]
    if not part:
        continue
    counts={k:sum(r[k] for r in part) for k in ('cer_chars','cp_chars','cer_errors','cp_errors')}
    groups[label]=dict(recordings=len(part),**counts,cer_percent=100*counts['cer_errors']/counts['cer_chars'],
                       cp_cer_percent=100*counts['cp_errors']/counts['cp_chars'],
                       deletions=sum(r['alignment']['deletions'] for r in part))
assert sum(v['cer_errors'] for v in groups.values())==total['cer_errors']
report['coverage_groups']=groups
suffix_chars = sum(r['scored_suffix_chars_beyond_parser'] for r in rows.values())
report['parser_comparison'] = dict(scored_suffix_chars=suffix_chars,
    max_cer_difference_pp=100*suffix_chars/total['cer_chars'],
    files_with_suffix=sum(r['scored_suffix_chars_beyond_parser']>0 for r in rows.values()),
    meaning='The published scorer received the raw decoded text. Parsed segment text is its normalized prefix for each recording.')
report['unweighted_recording_average']=dict(cer_percent=statistics.mean(100*r['cer_errors']/r['cer_chars'] for r in rows.values()),
                                           cp_cer_percent=statistics.mean(100*r['cp_errors']/r['cp_chars'] for r in rows.values()))
if not args.pilot or args.independent:
    name = 'moss-podcast'+('-independent' if args.independent else '')+'-extent'+('-pilot' if args.pilot else '')+'.json'
    (base/'evidence/inputs'/name).write_text(json.dumps(report,indent=2)+'\n')
print(len(rows),json.dumps(total))
