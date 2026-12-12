"""Compare two raw Movies evaluations, including the recording that exhausted the decode budget."""
import argparse
import hashlib
import json
from pathlib import Path

from moss_runs import base, output, read_run, root


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def compare(count):
    first = output/'moss-movies-paper'
    repeat = output/'moss-movies-independent'
    corpus = root/'data/moss-movies/validation'
    metadata = corpus/'metadata.jsonl'
    ordered = [json.loads(line)['file_name'] for line in metadata.read_bytes().splitlines()]
    score = read(first/'score.json')
    assert sha(metadata)==score['metadata_sha256'] and len(ordered)==len(set(ordered))==800
    attested = {r['sample']:r for r in score['inputs']}
    edit_counts = {r['sample']:r for r in score['appendix']['samples']}
    sources = {r['rfilename']:r for r in read(base/'locks/moss-movies.json')['files']}
    expected_prompt = read(base/'locks/moss-paper-prompts.json')['prompts']['movies']
    prompt_hash = hashlib.sha256(expected_prompt.encode()).hexdigest()
    revision = read(base/'locks/hub.json')['moss']['revision']
    errors = read(base/'evidence/inputs/moss-movies-error-counts.json')['references']['timed']
    outlier, = errors['capped']
    first_pilot = read(base/'evidence/inputs/moss-paper-prompt-pilot.json')
    assert sha(first/'score.json') == errors['score_sha256']
    items = []
    missing_devices = []
    for uid in ordered[:count]:
        stem = Path(uid).stem
        sample = attested[uid]
        paths = [folder/(stem+'.json') for folder in (first,repeat)]
        assert not paths[0].samefile(paths[1])
        a, b = map(read,paths)
        assert sha(paths[0])==sample['prediction_sha256']
        audio_sha = sha(corpus/uid)
        assert audio_sha==sources['validation/'+uid]['lfs']['sha256']==sample['audio_sha256']
        for record, env in zip((a,b),('moss','moss-independent'),strict=True):
            assert record['input_sha256']==audio_sha and record['file_name']==uid
            assert record['runtime']['python']==str(root/'env'/env/'bin/python')
            assert record['runtime']['checkpoint']==revision
            if 'device' in record['runtime']:
                assert record['runtime']['device'].startswith('cuda')
            else:
                assert env=='moss' and uid==first_pilot['sample']
                assert sha(paths[0])==first_pilot['paper_movies_result_sha256']
                missing_devices.append(uid)
            g = record['generation']
            assert g['prompt']=='movies' and g['prompt_sha256']==prompt_hash and g['do_sample'] is False
            assert g['max_new_tokens']==5120
        seen = b['generation']['observed']
        assert seen['generated_tokens']==b['generation']['generated_tokens'] and seen['prompt_tokens']==b['generation']['prompt_tokens']
        raw_hashes = [hashlib.sha256(r['raw_text'].encode()).hexdigest() for r in (a,b)]
        items.append(dict(sample=uid,audio_sha256=audio_sha,prediction_sha256=[sha(p) for p in paths],
                          raw_text_sha256=raw_hashes,identical_text=a['raw_text']==b['raw_text'],
                          prompt_tokens=[a['generation'].get('prompt_tokens'),seen['prompt_tokens']],
                          generated_tokens=[a['generation'].get('generated_tokens'),seen['generated_tokens']],
                          repeat_generated_token_ids_sha256=seen['generated_ids_i64le_sha256'],
                          repeat_ended_in_eos=seen['last_token_id'] in seen['eos_token_ids']))
    key = next(r for r in items if r['sample']==outlier['sample'])
    stats = edit_counts[outlier['sample']]
    result = dict(scope='full split' if count==800 else 'ordered prefix including first-run length-limit case',
                  original_recordings=800,paired_recordings=count,identical_text=sum(r['identical_text'] for r in items),
                  differing_length_pairs=[r['sample'] for r in items if None not in r['generated_tokens'] and len(set(r['generated_tokens']))>1],
                  first_run_missing_length=[r['sample'] for r in items if r['generated_tokens'][0] is None],
                  first_run_unlogged_device=missing_devices,
                  first_run_capped_recording=dict(pair=key,first_run_cer_errors=stats['cer_errors'],
                                                 first_run_reference_characters=stats['cer_chars']),
                  first_run_score_sha256=sha(first/'score.json'),metadata_sha256=sha(metadata),items=items)
    if count==800:
        result['metrics'] = {}
        for name, untimed in [('timed',False),('untimed',True)]:
            reports = [read_run(f,'movies',env,untimed=untimed) for f,env in
                       ((first,'moss'),(repeat,'moss-independent'))]
            assert all(reports)
            result['metrics'][name] = [r['values'] for r in reports]
    dest = base/'evidence/inputs'/f'moss-movies-paired-{count}.json'
    tmp = dest.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,choices=(146,800),default=800)
    result = compare(parser.parse_args().count)
    print(result['paired_recordings'],result['identical_text'],result['first_run_capped_recording'])
