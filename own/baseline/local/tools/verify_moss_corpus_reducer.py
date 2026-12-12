"""Check handwritten attribution and eligibility cases, then apply the same reducer to both raw Movies decodes."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
inputs=base/'evidence/inputs'
scorer=root/'src/sglang-eval'
lock=json.loads((base/'locks/moss-scorer.json').read_bytes())
for name in ('benchmarks/metrics/transcribe_diarize_metrics.py','benchmarks/metrics/_format.py'):
    assert hashlib.sha256((scorer/name).read_bytes()).hexdigest()==lock['files'][name]
sys.path[:0]=[str(scorer),str(base/'recipes')]
from benchmarks.metrics.transcribe_diarize_metrics import DiarizationRow, clean_no_speaker, _char_stats, cp_cer_stats
from moss_text_scoring import appendix_text,normalized_release_score


@lru_cache(None)
def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def controls():
    cases=[
        ('identity_swap','[S01] 你，好! [S2]A1','[S8]你好[S3]a1',(0,4,0,4)),
        ('speaker_collapse','[S1]甲乙[S2]丙丁','[S1]甲乙丙丁',(0,4,4,4)),
        ('boundary_swap','[S1]甲乙[S2]丙','[S1]甲[S2]乙丙',(0,3,2,3)),
        ('lexical_substitution','[S1]甲乙','[S1]甲丙',(1,2,1,2)),
        ('timestamp_event','[0.12][S1](笑)甲<ovl>乙</ovl>[event]','[S2]甲乙',(0,2,0,2)),
        ('digits','[S1]12','[S1]一二',(2,2,2,2)),
        ('unattributed_reference','甲乙','丙丁',(2,2,0,0)),
        ('empty_reference','','[S1]甲',(1,0,0,0)),
    ]
    saved=[]
    rows=[]
    for name,ref,hyp,expect in cases:
        a,b=map(appendix_text,(ref,hyp))
        cer=_char_stats(clean_no_speaker(a),clean_no_speaker(b))
        cp=cp_cer_stats(a,b)
        actual=(cer.errors,cer.ref_chars,cp.errors,cp.ref_chars)
        assert actual==expect,(name,actual,expect)
        saved.append(dict(name=name,reference=ref,hypothesis=hyp,cer_errors=actual[0],cer_chars=actual[1],cp_errors=actual[2],cp_chars=actual[3]))
        rows.append(DiarizationRow(name,'',ref,hyp))
    result=normalized_release_score(rows)
    # The empty reference contributes one insertion only to the unfiltered reducer.
    assert result['count']==8 and result['cer_valid_samples']==7 and result['cp_cer_valid_samples']==6
    for key,value in {'cer_no_spk':100*5/19,'cp_cer':100*9/17,'cer_no_spk_cp_valid':100*3/17,'delta_cer':100*6/17}.items():
        assert math.isclose(result[key],value,abs_tol=1e-10),(key,result[key],value)
    return dict(cases=saved,aggregate=result)


def full():
    pair=json.loads((inputs/'moss-movies-paired-800.json').read_bytes())
    data={}
    for name in ('moss-movies-paper','moss-movies-independent'):
        folder=root/'outputs'/name
        variants={}
        for variant,dataset,file in [('timed','moss-movies','score.json'),('untimed','moss-movies-original','score-untimed.json')]:
            previous=folder/file
            prev=json.loads(previous.read_bytes())
            metadata=root/'data'/dataset/'validation/metadata.jsonl'
            assert sha(metadata)==prev['metadata_sha256']
            refs={r['file_name']:r['transcription'] for line in metadata.read_bytes().splitlines() if (r:=json.loads(line))}
            rows=[]
            for item in prev['inputs']:
                uid=item['sample']
                audio=root/'data/moss-movies/validation'/uid
                hyp=folder/item['prediction']
                assert sha(hyp)==item['prediction_sha256'] and sha(audio)==item['audio_sha256']
                rows.append(DiarizationRow(uid,str(audio),refs[uid],json.loads(hyp.read_bytes())['raw_text']))
            assert len({r.sample_id for r in rows})==len(refs)==len(rows)==800
            current=normalized_release_score(rows)
            per=prev['appendix']['samples']
            empty={s['sample']:s['cer_errors'] for s in per if not s['cer_chars']}
            prev_values={k:prev['appendix'][k] for k in ('cer_no_spk','cp_cer','delta_cer')}
            denom=sum(s['cer_chars'] for s in per)
            assert math.isclose(prev_values['cer_no_spk']-current['cer_no_spk'],100*sum(empty.values())/denom,abs_tol=1e-10)
            assert math.isclose(prev_values['cp_cer'],current['cp_cer'],abs_tol=1e-10)
            variants[variant]=dict(metadata_sha256=sha(metadata),before_sha256=sha(previous),before=prev_values,
                after=current,empty_reference_errors=empty,reference_characters=denom,
                excluded_from_cp=[s['sample'] for s in per if s['cer_chars'] and not s['cp_valid']])
        data[name]=variants
    for v in ('timed','untimed'):
        a,b=[record[v] for record in data.values()]
        assert a['after']==b['after'] and a['before']==b['before']
    assert pair and (inputs/'moss-movies-scorer-parity.json').is_file()
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    test=controls()
    out=dict(revision=lock['revision'],scorer_sha256=lock['files'],controls=test)
    file='moss-normalized-release-controls'
    if args.full:
        assert json.loads((inputs/(file+'.json')).read_bytes())==out
        out.update(paired_raw_evidence_sha256=sha(inputs/'moss-movies-paired-800.json'),runs=full())
        file='moss-normalized-release-movies'
    (inputs/(file+'.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(file,test['aggregate'],flush=True)
