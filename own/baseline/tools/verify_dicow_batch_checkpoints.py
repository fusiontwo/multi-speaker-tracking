"""Verify within-environment recovery, including a following batch freshly decoded after the restart."""
import csv
import hashlib
import json
from pathlib import Path

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_trace(decode,steps,expected,group=None):
    trace=decode/'batch-origins.jsonl'
    rows=[json.loads(line) for line in trace.read_text().splitlines()]
    assert [r['batch'] for r in rows]==list(range(expected))
    identity=read(steps/'identity.json')
    assert identity['runtime']==read(decode/'runtime.json')
    for i,row in enumerate(rows):
        receipt=steps/f'{i:05d}.json'
        saved=read(receipt)
        assert saved['request']['index']==i and row['receipt_sha256']==sha(receipt)
        assert sha(receipt.with_suffix('.npz'))==saved['sha256'] and row['source']==saved['raw_run']
        donor=Path(saved['raw_run'])
        if group:
            assert donor.parent.parent.resolve()==group.resolve() and donor.name=='decode'
        assert read(donor/'runtime.json')==identity['runtime']
        if row['mode']=='same-environment recovery':
            assert donor!=decode
            original=[json.loads(l) for l in (donor/'batch-origins.jsonl').read_text().splitlines()]
            assert any(r['batch']==i and r['mode']=='raw' and r['receipt_sha256']==row['receipt_sha256'] for r in original)
        else:
            assert row['mode']=='raw'
    return rows


def verify_pilot():
    outputs=root/'outputs'
    steps=outputs/'dicow-batch-checkpoint-ami-control-v2/steps'
    raw,resumed=[outputs/('dicow-batch-checkpoint-ami-'+s+'-v2') for s in ('raw','resumed')]
    paths=[outputs/'dicow-feature-cache-ami-pilot',raw,resumed]
    rosters=[check_trace(p,steps,2) for p in (raw,resumed)]
    assert [[r['mode'] for r in roster] for roster in rosters]==[['raw','raw'],['same-environment recovery','raw']]
    assert [r['receipt_sha256'] for r in rosters[0]]==[r['receipt_sha256'] for r in rosters[1]]
    products={}
    scores=[]
    for p in paths:
        products[p.name]={}
        for pattern in ['all_session_wer.csv','ref.json','tcp_wer_hyp.json','tc_orc_wer_hyp.json']:
            member,=p.rglob(pattern)
            products[p.name][pattern]=sha(member)
        table,=p.rglob('all_session_wer.csv')
        with table.open() as stream:
            row,=csv.DictReader(stream)
        for key in ('tcp_wer_hyp_json','tcorc_wer_hyp_json'):
            hyp=Path(row[key])
            assert hyp.is_relative_to(p) and sha(hyp)==products[p.name][hyp.name]
            row[key]=str(hyp.relative_to(p))
        scores.append(row)
    assert scores[0]==scores[1]==scores[2]
    assert len({tuple(v[k] for k in ('ref.json','tcp_wer_hyp.json','tc_orc_wer_hyp.json')) for v in products.values()})==1
    table,=resumed.rglob('all_session_wer.csv')
    with table.open() as stream:
        measured,=csv.DictReader(stream)
    assert int(measured['tcp_length'])==111 and int(measured['tcp_errors'])==32
    identity=read(steps/'identity.json')
    proof=dict(identity_sha256=sha(steps/'identity.json'),wrapper_sha256=identity['wrapper_sha256'],
               checkpoint_sha256=identity['checkpoint_sha256'],source=identity['runtime']['git'],
               checkpoint_revision=identity['runtime']['weights'],python=identity['runtime']['python'],
               traces=rosters,products=products,tcp_errors=32,tcp_words=111,
               native_batch_tokens_sha256=[read(steps/f'{i:05d}.json')['sha256'] for i in (0,1)],
               peak_memory=[read(p/'cuda-memory.json') for p in (raw,resumed)])
    dest=base/'evidence/inputs/dicow-batch-checkpoint-pilot.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(proof,indent=2)+'\n')
    tmp.replace(dest)
    print(proof['native_batch_tokens_sha256'],flush=True)


if __name__=='__main__':
    verify_pilot()
