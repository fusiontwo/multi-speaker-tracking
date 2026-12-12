"""Recover per-speaker insertions at the archived cpWER assignment on the emitted words."""
import ast
import csv
import json
from pathlib import Path
import sys

import kaldialign

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import replay
sys.path.insert(0,str(replay.ART/'src/dixtral/src'))

EPS = '<E-D-I-T-E-P-S>'


def source_indices(raw, final):
    i = j = 0
    result = {}
    for a,b in kaldialign.align(raw,final,EPS):
        if a == b:
            result[j] = i
        i += a != EPS
        j += b != EPS
    assert (i,j)==(len(raw),len(final))
    return result


def score(archived, cut_ids, wave_receipt, raw_rows, scorer_rows, directory):
    if raw_rows:
        from txt_norm import get_text_norm
        normal = get_text_norm('whisper_nsf')
    table, = directory.glob('*/0/all_session_wer.csv')
    corpus = []
    verified = all(v['same_normalized'] for v in archived['speakers']) and archived['same_cp_counts']
    with table.open() as stream:
        for row in csv.DictReader(stream):
            sid = row['session_id']
            cut = cut_ids[sid]
            assignment = ast.literal_eval(row['cp_assignment'])
            folder = table.parent/'wer'/sid
            ref = replay.read(folder/'ref.json')
            hyp = replay.by_speaker(folder/'tcp_wer_hyp.json')
            rows = []
            for rname,hname in assignment:
                assert rname is not None and hname is not None
                r = [w for seg in sorted(ref,key=lambda s:float(s['start_time'])) if seg['speaker']==rname for w in seg['words'].split()]
                h = hyp[hname].split()
                original = raw_rows.get((cut,hname))
                generated = normal(original['raw']).split() if original else []
                if original:
                    seg, = scorer_rows[cut,hname]['segments']
                    assert normal(seg['text']).split()==h
                    old = source_indices(generated,h)
                else:
                    old = {}
                pairs = kaldialign.align(r,h,EPS)
                ins,sub,deletions = [],0,0
                i=j=0
                for a,b in pairs:
                    if a==EPS:
                        ins.append(dict(after_ref=i,hyp_word=j,word=b,matching_raw_word=old.get(j)))
                    elif b==EPS:
                        deletions+=1
                    else:
                        sub+=(a!=b)
                    i+=a!=EPS
                    j+=b!=EPS
                assert (i,j)==(len(r),len(h))
                rows.append(dict(reference_speaker=rname,hyp_speaker=hname,reference_words=len(r),hyp_words=len(h),
                    substitutions=sub,deletions=deletions,insertions=ins,raw_normalized_identical=(generated==h) if original else None,
                    raw_word_count=len(generated) if original else None))
            rec=dict(cp_length=sum(v['reference_words'] for v in rows),cp_insertions=sum(len(v['insertions']) for v in rows),
                     cp_deletions=sum(v['deletions'] for v in rows),cp_substitutions=sum(v['substitutions'] for v in rows))
            rec['cp_errors']=sum(rec[k] for k in ('cp_insertions','cp_deletions','cp_substitutions'))
            assert all(n==int(row[k]) for k,n in rec.items()),(rec,row)
            corpus.append(dict(recording=sid,cut=cut,speakers=rows,counts=rec))
    assert all(sum(r['counts'][k] for r in corpus)==v for k,v in archived['cp_counts'].items())
    return dict(archive_reproduced=verified,recordings=corpus,observed_inputs=wave_receipt)


def main(cohort, check):
    replay.ORIG = replay.NSF if cohort=='nsf' else replay.AMI
    cuts = {c['recording']['id']:c['id'] for c in replay.items()}
    if check:
        archive=replay.read(replay.ORIG/'completed.json')
        report=score(dict(speakers=[],same_cp_counts=True,cp_counts=archive['counts']),cuts,None,{}, {},replay.ORIG/'decode')
        print(cohort,[r['counts'] for r in report['recordings']])
        return
    archived=replay.read(replay.target_file('result'))
    folder=Path(archived['path'])
    observed=replay.read(folder/'observed-inputs.json')
    assert archived['inputs_receipt']==replay.digest(folder/'observed-inputs.json')
    for bundle in [*observed['calls'],observed['audio']]:
        for v in bundle.values():
            assert replay.digest(folder/v['path'])==v['file_sha256']
    batches=replay.batch_roster()
    raw=replay.read_streams(folder/'generated.jsonl',batches,True)
    parsed=replay.read_streams(folder/'scorer-inputs.jsonl',batches,False)
    report=score(archived,cuts,archived['inputs_receipt'],raw,parsed,folder/'decode')
    replay.write(replay.target_file('alignments'),report)


if __name__=='__main__':
    main(sys.argv[1],'--check' in sys.argv)
