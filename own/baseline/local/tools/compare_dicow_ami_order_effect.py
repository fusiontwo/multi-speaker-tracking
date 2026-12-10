"""Compare the two completed grouping schemes in the same AMI independent environment."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from dicow_runs import base, cuts, reference_path, root, scored_recordings
from native_speaker_batches import speaker_pairs


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    inputs=base/'evidence/inputs'
    names=['dicow-independent-ami-ihm-oracle','dicow-independent-ami-ihm-oracle-native']
    ref=reference_path('ami/ami-ihm-mix_cutset_test')
    published=speaker_pairs(cuts(ref))
    runs=[]
    sessions=[]
    partners=[]
    for name in names:
        folder=root/'outputs'/name
        score=read(inputs/(name+'-all-word-errors.json'))
        emma=read(inputs/(name+'-all-emma-score.json'))
        assert score['run']==emma['run']==name and score['recordings']==emma['recordings']==16
        assert emma['native']==emma['emma'] and score['manifest_sha256']==sha(ref)
        order=[]
        for receipt in sorted(folder.glob('group-*/attempt-*/completed.json')):
            paths=receipt.parent
            runtime=read(paths/'decode/runtime.json')
            assert runtime['python']==str(root/'env/dicow-independent/bin/python')
            order.extend(speaker_pairs(cuts(paths/'reference.jsonl.gz')))
        layout={speaker:pair for pair in order for speaker in pair}
        assert len(layout)==sum(map(len,published)) and len({s for p in published for s in p})==len(layout)
        rows={}
        for part,table,cut,entry in scored_recordings(folder):
            uid=cut['recording']['id'].split('_',1)[1]
            hyp=Path(entry['tcp_wer_hyp_json'])
            info=score['rows'][uid]
            assert sha(hyp)==info['hypothesis_sha256'] and info['tcp']['errors']==int(entry['tcp_errors'])
            rows[uid]=(cut,info,hyp)
        assert set(rows)==set(score['rows'])
        runs.append(dict(name=name,manifest_sha256=sha(ref),weights_sha256=score['weights_sha256'],
                         emma_reference_sha256=emma['official_reference_sha256'],tcp=score['totals']['tcp'],
                         actual_batches=len(order),expected_batches=len(published),
                         same_ordered_pairs=sum((Counter(order)&Counter(published)).values()),order_matches=order==published))
        sessions.append(rows)
        partners.append(layout)
    assert runs[1]['order_matches'] and not runs[0]['order_matches']
    assert runs[0]['weights_sha256']==runs[1]['weights_sha256'] and runs[0]['emma_reference_sha256']==runs[1]['emma_reference_sha256']
    result=[]
    for uid in sessions[0]:
        cut,a,h1=sessions[0][uid]
        cut2,b,h2=sessions[1][uid]
        assert cut==cut2 and a['reference_sha256']==b['reference_sha256'] and a['wav_sha256']==b['wav_sha256']
        affected=[s for s in partners[0] if s[0]==cut['id'] and partners[0][s]!=partners[1][s]]
        result.append(dict(session=uid,raw_sha256=a['wav_sha256'],changed_batch_speakers=[s[1] for s in affected],
                           hypothesis_sha256=[sha(h1),sha(h2)],same_hypothesis=sha(h1)==sha(h2),
                           tcp=[a['tcp'],b['tcp']],difference=b['tcp']['errors']-a['tcp']['errors']))
    out=dict(runs=runs,recordings=result,changed_hypotheses=sum(not r['same_hypothesis'] for r in result),
             recordings_with_different_partners=sum(bool(r['changed_batch_speakers']) for r in result),
             net_error_difference=sum(r['difference'] for r in result),
             scope='Within the independent installation. Original audio, reference annotations, model revision and released EMMA scoring verified for both complete raw runs.')
    dest=inputs/'dicow-independent-ami-order-effect.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(out,indent=2)+'\n')
    tmp.replace(dest)
    print(runs[0]['same_ordered_pairs'],len(published),out['recordings_with_different_partners'],
          out['changed_hypotheses'],out['net_error_difference'],[(r['session'],r['difference']) for r in result if r['difference']])


if __name__=='__main__':
    main()
