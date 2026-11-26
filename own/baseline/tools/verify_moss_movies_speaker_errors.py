"""Measure speaker-assignment errors at zero lexical error and the effect of label-only reference revisions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence/inputs'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def appendix(text):
    for pattern in (r'\s*\(.*?\)', r'<.*?>', r'\[(?!S\d+\]).*?\]'):
        text = re.sub(pattern,'',text)
    return text


def main(pilot):
    module = 'benchmarks/metrics/transcribe_diarize_metrics.py'
    scorer = root/'src/sglang-eval'
    assert sha(scorer/module) == read(base/'locks/moss-scorer.json')['files'][module]
    sys.path.insert(0,str(scorer))
    from benchmarks.metrics import transcribe_diarize_metrics as metrics
    paired = evidence/'moss-movies-paired-800.json'
    pairs = read(paired)['items']
    assert len(pairs)==800 and all(r['identical_text'] for r in pairs)
    folders = [root/'outputs'/v for v in ('moss-movies-paper','moss-movies-independent')]
    stats, refs, sources = {}, {}, {}
    cp_fields = ('cp_valid','cp_chars','cp_errors')
    for release, dataset, filename in [('timed','moss-movies','score.json'),('untimed','moss-movies-original','score-untimed.json')]:
        manifest = root/'data'/dataset/'validation/metadata.jsonl'
        tables = [read(folder/filename) for folder in folders]
        assert all(t['metadata_sha256']==sha(manifest) for t in tables)
        assert tables[0]['appendix']['samples']==tables[1]['appendix']['samples']
        refs[release] = {r['file_name']:appendix(r['transcription']) for l in manifest.read_text().splitlines() if (r:=json.loads(l))}
        stats[release] = {r['sample']:r for r in tables[0]['appendix']['samples']}
        assert len(refs[release])==len(stats[release])==800
        sources[release] = dict(metadata_sha256=sha(manifest),scores_sha256=[sha(folder/filename) for folder in folders])
    changes = defaultdict(Counter)
    exact = Counter()
    records = []
    for pair in pairs[:16] if pilot else pairs:
        uid = pair['sample']
        files = [p/(Path(uid).stem+'.json') for p in folders]
        assert [sha(p) for p in files]==pair['prediction_sha256']
        outputs=[read(p) for p in files]
        assert outputs[0]['raw_text']==outputs[1]['raw_text'] and all(r['input_sha256']==pair['audio_sha256'] for r in outputs)
        hyp=appendix(outputs[0]['raw_text'])
        clean_hyp=metrics.clean_no_speaker(hyp)
        normalized={}
        streams={}
        for version in refs:
            ref=refs[version][uid]
            normalized[version]=metrics.clean_no_speaker(ref)
            streams[version]=sorted(metrics.split_clean_by_speaker(ref,implicit_single_speaker=True).values())
            saved=stats[version][uid]
            cer=metrics._char_stats(normalized[version],clean_hyp)
            cp=metrics.cp_cer_stats(ref,hyp)
            assert (cer.errors,cer.ref_chars)==(saved['cer_errors'],saved['cer_chars'])
            assert (cp.valid,cp.ref_chars,cp.errors)==tuple(saved[k] for k in cp_fields)
        timed,untimed=[stats[v][uid] for v in ('timed','untimed')]
        if normalized['timed']!=normalized['untimed']:
            condition='reference_characters_changed'
        elif timed['cp_valid']!=untimed['cp_valid']:
            condition='same_characters_cp_eligibility_changed'
        elif streams['timed']!=streams['untimed']:
            condition='same_characters_speaker_assignment_changed'
        else:
            condition='same_characters_and_speaker_streams'
            assert all(timed[k]==untimed[k] for k in cp_fields)
        acc=changes[condition]
        acc['recordings']+=1
        for version in refs:
            row=stats[version][uid]
            for key in ('cp_chars','cp_errors','cer_chars','cer_errors'):
                acc[version+'_'+key]+=row[key]
        perfect=bool(timed['cp_valid'] and timed['cer_chars'] and not timed['cer_errors'])
        if perfect:
            assert normalized['timed']==clean_hyp
            exact.update(dict(recordings=1,recordings_with_assignment_errors=int(timed['cp_errors']>0),
                              cp_errors=timed['cp_errors'],characters=timed['cp_chars']))
        records.append(dict(sample=uid,condition=condition,lexically_exact_evaluable=perfect,
                            timed_cp_errors=timed['cp_errors'],untimed_cp_errors=untimed['cp_errors'],
                            audio_sha256=pair['audio_sha256']))
    if not pilot:
        assert len(records)==800
        for version in refs:
            for k in ('cp_chars','cp_errors','cer_chars','cer_errors'):
                assert sum(v[version+'_'+k] for v in changes.values())==sum(v[k] for v in stats[version].values())
    result=dict(scope='Fixed predictions from two raw inference runs on the same 800 recordings. Two reference revisions.',
                paired_inference_sha256=sha(paired),source_scorer_sha256=sha(scorer/module),sources=sources,
                timed_lexical_exact=exact,reference_changes=changes,items=records)
    name='moss-movies-speaker-errors'+('-pilot' if pilot else '')+'.json'
    tmp=(evidence/name).with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(evidence/name)
    print(len(records),dict(exact),json.dumps(changes),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args().pilot)
