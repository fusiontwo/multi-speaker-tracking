"""Compare two full DiCoW raw decodes, including meeting hypotheses and both official-score checks."""
import argparse
from collections import Counter
import hashlib
import json

from dicow_runs import base, root, scored_recordings

p=argparse.ArgumentParser()
p.add_argument('channel',choices=['ihm','sdm'])
p.add_argument('turns',choices=['oracle','diar','diar-direct'])
p.add_argument('--native',action='store_true')
args=p.parse_args()
inputs=base/'evidence/inputs'
names=[f'dicow-ami-{args.channel}-{args.turns}-ctc', f'dicow-independent-ami-{args.channel}-{args.turns}']
if args.native:
    names=[name+'-native' for name in names]
def read(path):
    return json.loads(path.read_bytes())
evidence=[read(inputs/(name+'-all-word-errors.json')) for name in names]
emma=[read(inputs/(name+'-all-emma-score.json')) for name in names]
sessions=set(evidence[0]['rows'])
assert len(sessions)==16 and all(set(m['rows'])==sessions and m['recordings']==m['reference_roster_size']==16 for m in evidence)
assert [m['scorer_environment'] for m in evidence]==[str(root/'env'/n) for n in ['dicow-independent','dicow-paper']]
for k in ('checkpoint_revision','weights_sha256','source_commit','manifest_sha256','tcp_collar_seconds'):
    assert evidence[0][k]==evidence[1][k]
files={}
for name,doc in zip(names,evidence):
    for _,report,_,native in scored_recordings(root/'outputs'/name):
        hyp=report.parent/'wer'/native['session_id']/'tcp_wer_hyp.json'
        uid=hyp.parent.name.split('_',1)[1]
        assert uid in doc['rows'] and hashlib.sha256(hyp.read_bytes()).hexdigest()==doc['rows'][uid]['hypothesis_sha256']
        assert (name,uid) not in files
        files[name,uid]=hyp
assert len(files)==2*len(sessions)
rows={}
def transcript(path):
    return Counter(json.dumps(s,sort_keys=True) for s in read(path))
for uid in sorted(sessions):
    a,b=[r['rows'][uid] for r in evidence]
    assert a['wav_sha256']==b['wav_sha256'] and a['frames']==b['frames']
    first,second=[files[n,uid] for n in names]
    assert not first.samefile(second)
    rows[uid]=dict(raw_sha256=a['wav_sha256'],first_hypothesis_sha256=a['hypothesis_sha256'],
                   independent_hypothesis_sha256=b['hypothesis_sha256'],same_bytes=first.read_bytes()==second.read_bytes(),
                   same_normalized_segments=transcript(first)==transcript(second),
                   tcp_errors=[a['tcp']['errors'],b['tcp']['errors']],reference_words=a['tcp']['length'])
    assert a['tcp']['length']==b['tcp']['length']
for local,external in zip(evidence,emma):
    assert external['recordings']==16 and external['official_reference_sha256']==emma[0]['official_reference_sha256']
    assert external['native']=={k:local['totals']['tcp'][k] for k in external['native']}
    assert external['native']==external['emma']
out=dict(runs=names,checkpoint_sha256=evidence[0]['weights_sha256'],source_commit=evidence[0]['source_commit'],
         identical_hypothesis_files=sum(r['same_bytes'] for r in rows.values()),
         matching_segment_multisets=sum(r['same_normalized_segments'] for r in rows.values()),
         emma_reference_sha256=emma[0]['official_reference_sha256'],totals=[x['totals']['tcp'] for x in evidence],rows=rows)
tag='-native' if args.native else ''
dest=inputs/f'dicow-ami-{args.channel}-{args.turns}{tag}-paired.json'
pending=dest.with_suffix('.pending')
pending.write_text(json.dumps(out,indent=2)+'\n')
pending.replace(dest)
print(len(rows),out['identical_hypothesis_files'],out['matching_segment_multisets'],out['totals'])
