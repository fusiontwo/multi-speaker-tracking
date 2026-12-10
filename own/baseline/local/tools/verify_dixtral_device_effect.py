"""Bound the aggregate effect of replacing the original CPU prefix with GPU summary decodes."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from rouge_score.rouge_scorer import RougeScorer

from dixtral_qa_native_batch import base, load_cuts, root, sha, source

out = root/'outputs'


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def measure(count):
    prefix = out/'dixtral-summary'
    merged = out/'dixtral-summary-complete'
    certificate = read(prefix/'cpu-prefix.json')
    raw = records(merged/'predictions.jsonl')
    published = read(merged/'rouge.json')
    fullcheck = read(base/'evidence/inputs/dixtral-summary-rouge.json')
    assert sha(merged/'predictions.jsonl') == fullcheck['predictions_sha256']
    assert sha(source) == fullcheck['cutset_sha256'] == read(merged/'shards.json')['cutset_sha256']
    assert sha(prefix/'predictions.jsonl') == certificate['raw_sha256'] and certificate['device'] == 'cpu'
    assert certificate['command'][0] == str(root/'env/dixtral/bin/python')
    n = certificate['count']
    assert 0 < count <= n == 96 and count % 32 == 0 and len(raw) == len(published['items']) == 758
    assert raw[:n] == [dict(r, device=certificate['device']) for r in records(prefix/'predictions.jsonl')]
    assert '--encoder-batch' not in certificate['command']
    assert len({(r['cut'],r['speaker']) for r in raw}) == 758
    assert all(r['device'] == ('cpu' if i < n else 'cuda') for i,r in enumerate(raw))
    cuts = {c['id']:c for c in load_cuts(source)}
    assert len(cuts) == 160
    cut_hash = lru_cache(maxsize=None)(sha)
    items = []
    scorer = RougeScorer(['rougeL'],use_stemmer=False)
    for start in range(0,count,32):
        shard = out/f'dixtral-independent-shard-{start:03d}'
        cmd = read(shard/'command.json')
        assert Path(cmd[0]) == root/'env/dixtral-independent/bin/python'
        assert list(map(Path,cmd[2:4])) == [source,shard]
        assert cmd[4:] == ['--device','cuda','--encoder-batch','1','--start',str(start),'--count','32']
        repeated = records(shard/'predictions.jsonl')
        assert len(repeated) == 32
        for idx,b in enumerate(repeated,start):
            a = raw[idx]
            key = (a['cut'],a['speaker'])
            c = cuts[key[0]]
            origin = Path(c['recording']['sources'][0]['source'])
            refs = [q for q in c['custom']['speakers'][key[1]] if q['qa_type']=='summary']
            assert len(refs)==5 and [q['gt_answer'] for q in refs] == a['refs'] == b['refs']
            assert {q['prompt'] for q in refs} == {a['prompt']} == {b['prompt']}
            assert all(a[k] == b[k] for k in ('cut','speaker','input_audio_sha256'))
            assert a['input_audio_sha256'] == cut_hash(origin)
            assert b['device'] == 'cuda' and b['encoder_batch'] == 1 and a.get('encoder_batch') is None
            scores = [[scorer.score(ref,r['generated'])['rougeL'].fmeasure for ref in a['refs']] for r in (a,b)]
            given = published['items'][idx]
            assert (given['cut'],given['speaker']) == key and given['scores'] == scores[0] and given['best'] == max(scores[0])
            texts = [r['generated'].encode() for r in (a,b)]
            items.append(dict(index=idx,cut=key[0],speaker=key[1],audio_sha256=a['input_audio_sha256'],
                              raw_text_sha256=[hashlib.sha256(t).hexdigest() for t in texts],
                              identical_text=texts[0]==texts[1],first_scores=scores[0],repeat_scores=scores[1]))
    best = [r['best'] for r in published['items']]
    paired = [max(r['repeat_scores']) for r in items]
    scale = 100/len(raw)
    score = scale*math.fsum(best)
    assert math.isclose(score,fullcheck['rougeL_percent'],abs_tol=1e-10)
    confirmed = math.fsum(paired) + math.fsum(best[n:])
    result = dict(scope='Replace only the first 96 CPU summaries. Hold the other 662 first-run GPU predictions fixed.',
                  full_recordings=len(cuts),full_prompts=len(raw),original_cpu_prompts=n,paired_prompts=count,
                  paired_recordings=len({r['cut'] for r in items}),identical_text=sum(r['identical_text'] for r in items),
                  first_paired_ROUGE_L=100*math.fsum(best[:count])/count,
                  repeat_paired_ROUGE_L=100*math.fsum(paired)/count,first_full_score=score,
                  replacing_observed_pairs_only=(math.fsum(paired)+math.fsum(best[count:]))*scale,
                  remaining_unpaired_cpu_prompts=n-count,
                  minimum_full_if_only_cpu_prefix_changes=confirmed*scale,
                  maximum_full_if_only_cpu_prefix_changes=(confirmed+n-count)*scale,
                  paper_score=fullcheck['paper_rougeL_percent'],cutset_sha256=sha(source),items=items)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=64)
    count = p.parse_args().count
    result = measure(count)
    path = base/'evidence/inputs'/f'dixtral-summary-device-pairs-{count}.json'
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k!='items'})
