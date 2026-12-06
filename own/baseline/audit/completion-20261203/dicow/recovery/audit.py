"""Independently authenticate the recovered B run and hand all four arms to the scorers."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent), str(ROOT/'audit/dicow-direct-reaudit-20261203')]
import follow_nsf
import independent
import rescore as r
import speakers


def audit():
    folder = r.ART/'outputs/dicow-nsf-b-token-recovery'
    terminal = folder/'completed.json'
    while not terminal.is_file():
        time.sleep(30)
    result = json.loads(terminal.read_bytes())
    work = Path(result['work'])
    assert work.parent==folder and work.name.startswith('decode-')
    rec = work/'complete.json'
    assert rec.read_bytes()==terminal.read_bytes()
    cfg = r.pinned()
    inputs = cfg['inputs']['nsf']
    ref = Path(inputs['manifest'])
    cuts, order = r.roster(ref,inputs['manifest_sha256'],160)
    assert result['inputs']==inputs and order==inputs['ordered_cut_session_sha256']
    assert result['tree']==str(r.tree('b')) and result['installation']=='b' and result['commit']==r.COMMIT
    assert result['tool_sha256']==cfg['direct_sha256']
    assert result['models']=={k:v for k,v in cfg['models'].items() if k.startswith('BUT-FIT/DiCoW')}
    driver=json.loads((independent.BOUND/'nsf-segments-b.json').read_bytes())
    mask=Path(driver['mask'])
    assert result['driver_sha256']==r.sha(Path(driver['receipt']))==driver['receipt_sha256']
    assert result['mask_sha256']==r.sha(mask)==driver['segments']['mask_sha256']
    cmd = r.decode_cmd('b','diar',ref,mask)
    wrapper = ROOT/'recipes/dicow_batch_checkpoints.py'
    pilot = json.loads((ROOT/'evidence/inputs/dicow-batch-checkpoint-pilot.json').read_bytes())
    executed=[cmd[0],str(wrapper),*cmd[1:]]
    assert result['native_command']==cmd and result['executed_command']==executed==json.loads((work/'command.json').read_bytes())
    assert result['wrapper_sha256']==pilot['wrapper_sha256']==r.sha(wrapper)
    assert result['recovery_sha256']==r.sha(HERE/'recover.py')
    cache=folder/'tokens'
    identity=json.loads((cache/'identity.json').read_bytes())
    assert result['cache_identity_sha256']==r.sha(cache/'identity.json')
    assert identity['checkpoint_sha256']==pilot['checkpoint_sha256']
    assert identity['runtime']==json.loads((work/'runtime.json').read_bytes())
    traces=list(map(json.loads,(work/'batch-origins.jsonl').read_text().splitlines()))
    assert len(traces)==389 and [x['batch'] for x in traces]==list(range(389))
    for row in traces:
        meta=cache/f"{row['batch']:05d}.json"
        origin=Path(row['source'])
        assert origin.parent==folder and row['mode'] in ('raw','same-environment recovery')
        assert r.sha(meta)==row['receipt_sha256']
        m=json.loads(meta.read_bytes())
        assert m['request']['index']==row['batch'] and m['raw_run']==str(origin)
        assert r.sha(meta.with_suffix('.npz'))==m['sha256']
        # A stopped earlier run can retain a partial final append after this fully committed record.
        evidence=map(json.loads,(origin/'batch-origins.jsonl').read_bytes().split(b'\n')[:-1])
        assert any(x['mode']=='raw' and x['batch']==row['batch'] and x['source']==str(origin)
                   and x['receipt_sha256']==row['receipt_sha256'] for x in evidence)
    table,=work.rglob('all_session_wer.csv')
    log=work/'decode.log'
    assert result['table']==str(table) and result['table_sha256']==r.sha(table) and result['log_sha256']==r.sha(log)
    measured=r.score(table,log,cuts,ref,r.target('nsf','diar'))
    r.verify_summary(result,measured)
    out=dict(split='nsf',stage='diar',side='b',receipt=str(rec),receipt_sha256=r.sha(rec),
             command=cmd,executed_command=executed,mask_sha256=r.sha(mask),scorer=r.scorer_env(),
             wrapper_sha256=r.sha(wrapper), tokens_identity_sha256=r.sha(cache/'identity.json'),
             independently_checked_raw_batches=len(traces), **measured)
    verified=HERE/'verified'
    path=verified/'nsf-diar-b.json'
    if path.exists():
        assert json.loads(path.read_bytes())==out
    else:
        with tempfile.NamedTemporaryFile('w',dir=verified,delete=False) as f:
            json.dump(out,f,indent=2)
            f.write('\n')
        os.replace(f.name,path)
    independent.control()
    assert independent.run(path)
    speakers.run(path)
    follow_nsf.score.BOUND=verified
    follow_nsf.main()
    import nsf_decision
    decisions=nsf_decision.refresh()
    assert 'dicow-c345fc3ce0ad1d38' in decisions



if __name__=='__main__':
    audit()
