"""Compare the same native speaker batches from the two separately installed raw LibriSpeechMix evaluations."""
import argparse
import json
from pathlib import Path

from dicow_runs import cuts
from verify_dicow_native_pair import base, full, read_group, root, sha


def compare(count):
    roster=cuts(full)
    assert len(roster)==2620 and (count==len(roster) or 0<count<len(roster) and count%32==0)
    source=json.loads((base/'evidence/inputs/librispeech-test-clean.json').read_bytes())['files']
    original=root/'data/libri-verified'
    roles=[root/'outputs'/s for s in ['dicow-lsmix-1-oracle-ctc-native','dicow-independent-lsmix-1-oracle-native']]
    envs=[str(root/'env'/s/'bin/python') for s in ['dicow-paper','dicow-independent']]
    weights=json.loads((base/'locks/hub.json').read_bytes())['dicow']['revision']
    recordings=[]
    for start in range(0,count,32):
        selected=roster[start:min(start+32,count)]
        group=[read_group(role/f'group-{start:05d}') for role in roles]
        for i,(attempt,table,rows,ordered) in enumerate(group):
            assert ordered==selected
            runtime=json.loads((attempt/'decode/runtime.json').read_bytes())
            assert runtime['python']==envs[i]
            assert runtime['weights']==weights
        for cut in selected:
            audio,=cut['recording']['sources']
            path=Path(audio['source'])
            assert audio['type']=='file' and sha(path)==source[str(path.relative_to(original))]
            rec_id=cut['recording']['id']
            entries=[]
            for i,(attempt,table,rows,ordered) in enumerate(group):
                r=rows[rec_id]
                pred=Path(r['tcp_wer_hyp_json'])
                # An identical completed native group may point to its preserved original attempt.
                assert pred.is_file()
                decode,= [d for d in pred.parents if (d/'runtime.json').is_file()]
                origin=json.loads((decode/'runtime.json').read_bytes())
                assert origin['python']==envs[i] and origin['weights']==weights
                assert origin['git']==json.loads((attempt/'decode/runtime.json').read_bytes())['git']
                ref=pred.with_name('ref.json')
                entries.append(dict(raw_decode=str(decode),prediction_sha256=sha(pred),reference_sha256=sha(ref),
                                    errors=int(r['tcp_errors']),words=int(r['tcp_length']),
                                    substitutions=int(r['tcp_substitutions']),insertions=int(r['tcp_insertions']),
                                    deletions=int(r['tcp_deletions'])))
            assert entries[0]['raw_decode']!=entries[1]['raw_decode']
            assert entries[0]['reference_sha256']==entries[1]['reference_sha256'] and entries[0]['words']==entries[1]['words']
            recordings.append(dict(cut=cut['id'],recording=rec_id,source_sha256=sha(path),outputs=entries))
    assert len(recordings)==len({r['cut'] for r in recordings})==count
    totals=[{k:sum(r['outputs'][j][k] for r in recordings) for k in ['errors','words','substitutions','insertions','deletions']} for j in range(2)]
    for t in totals:
        assert t['errors']==sum(t[k] for k in ('substitutions','insertions','deletions'))
        t['tcpWER_percent']=100*t['errors']/t['words']
    report=dict(count=count,full_split_recordings=2620,complete=count==2620,source_cutset_sha256=sha(full),
                environments=envs,identical_predictions=sum(r['outputs'][0]['prediction_sha256']==r['outputs'][1]['prediction_sha256'] for r in recordings),
                totals=totals,recordings=recordings)
    dest=base/'evidence/inputs'/f'dicow-lsmix1-paired-{count}.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(dest)
    print(count,report['identical_predictions'],totals)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,required=True)
    compare(p.parse_args().count)
