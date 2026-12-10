"""Prepare and check the first original LibriSpeechMix minibatch across the two grouping rules."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from functools import lru_cache

from dicow_runs import base, cuts, native_path, reference_path, root, verify_decoder_inputs, verify_run
from native_speaker_batches import speaker_pairs

full=reference_path('librispeechmix/librispeechmix_cutset_test-clean-1mix')
pair=full.parent/'native-order-first-pair.jsonl.gz'
older=root/'outputs/dicow-lsmix-1-oracle-ctc'
new=root/'outputs/dicow-native-order-pilot'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def read_group(group):
    done,=group.glob('attempt-*/completed.json')
    receipt=json.loads(done.read_bytes())
    table=done.parent/receipt['report']
    assert sha(table)==receipt['sha256']
    inputs=done.parent/'reference.jsonl.gz'
    ordered=cuts(inputs)
    verify_decoder_inputs(done.parent,inputs,ordered,None)
    with table.open() as stream:
        rows=list(csv.DictReader(stream))
    indexed={r['session_id']:r for r in rows}
    assert len(indexed)==len(rows)==len(ordered)
    return done.parent,table,indexed,ordered


def main(prepare,count):
    roster=cuts(full)
    selected=roster[:count]
    assert len(speaker_pairs(selected))==count//2
    assert not prepare or count==2
    if prepare and not pair.exists():
        temp=pair.with_suffix('.pending')
        temp.write_bytes(gzip.compress(b''.join((json.dumps(r)+'\n').encode() for r in selected),mtime=0))
        temp.replace(pair)
    assert cuts(pair)==roster[:2]
    if prepare:
        print(pair)
        return
    order=sorted(row['id'] for row in roster)
    observations=[]
    destination=new if count==2 else native_path(older)
    official=json.loads((base/'evidence/inputs/librispeech-test-clean.json').read_bytes())['files']
    for i,cut in enumerate(selected):
        uid=cut['id']
        index=order.index(uid)
        files=[]
        assert cut['type']=='MonoCut'
        recording=cut['recording']
        source,=recording['sources']
        assert source['type']=='file'
        start=i//32*32
        for group in (older/f'group-{index//32*32:05d}',destination/f'group-{start:05d}'):
            attempt,table,rows,ordered=read_group(group)
            if group.parent==destination:
                assert ordered==selected[start:start+len(ordered)]
            row=rows[recording['id']]
            folder=table.parent/'wer'/recording['id']
            files.append(dict(ref_sha256=sha(folder/'ref.json'),hyp_sha256=sha(folder/'tcp_wer_hyp.json'),
                              tcp_errors=int(row['tcp_errors']),words=int(row['tcp_length']),directory=str(attempt)))
        assert files[0]['ref_sha256']==files[1]['ref_sha256'] and files[0]['words']==files[1]['words']
        audio=Path(source['source'])
        digest=sha(audio)
        assert digest==official[str(audio.relative_to(root/'data/libri-verified'))]
        observations.append(dict(cut=uid,recording=recording['id'],raw_audio_sha256=digest,sorted_batch=order[index//2*2:index//2*2+2],
                                 legacy=files[0],native=files[1]))
    errors={key:sum(r[key]['tcp_errors'] for r in observations) for key in ('legacy','native')}
    words=sum(r['native']['words'] for r in observations)
    score=100*errors['native']/words
    if count==2:
        assert score==verify_run(new,pair,2,'dicow-paper',False)
    result=dict(scope=f'first {count} of 2620 original recordings',reference_sha256=sha(full),
                ordered_cuts=[c['id'] for c in selected],identical_hypotheses=sum(r['legacy']['hyp_sha256']==r['native']['hyp_sha256'] for r in observations),
                errors=errors,words=words,tcpWER_percent=score,recordings=observations)
    tag='pilot' if count==2 else f'prefix-{count}'
    path=base/'evidence/inputs'/f'dicow-native-order-{tag}.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(result['scope'],errors,words,result['identical_hypotheses'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--count',type=int,choices=(2,32,224),default=2)
    args=parser.parse_args()
    main(args.prepare,args.count)
