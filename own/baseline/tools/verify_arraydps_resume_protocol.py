"""Verify that resumed waveform evidence belongs to the declared installation and paper sampler."""
import hashlib
import json
from pathlib import Path
import sys

base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_benchmark import ROOT, TABLES, restored_roster, trial_seed, verified


def main():
    rosters={speakers:restored_roster(speakers) for speakers in (2,3)}
    checkpoint=json.loads((base/'locks/direct.json').read_bytes())['arraydps/model_ckpt.pt']['sha256']
    runs={}
    negative=None
    for table,(speakers,channels) in TABLES.items():
        for role in ('primary','independent'):
            folder=ROOT/f'outputs/arraydps-table{table}-{role}'
            protocol_path=folder/'protocol.json'
            if not protocol_path.is_file():
                continue
            protocol=json.loads(protocol_path.read_bytes())
            expected_python=ROOT/'env'/('arraydps-gpu' if role=='primary' else 'arraydps-independent')/'bin/python'
            assert Path(protocol['executable'])==expected_python and protocol['independent']==(role=='independent')
            assert protocol['table']==table and protocol['checkpoint_sha256']==checkpoint
            hashes={}
            for path in sorted(folder.glob('[0-9][0-9][0-9][0-9]/trial[0-4]/recordings.json')):
                index=int(path.parent.parent.name)
                trial=int(path.parent.name[-1])
                seed=trial_seed(speakers,channels,index,trial,protocol['independent'])
                row=rosters[speakers][index]
                verified(path.parent,row,channels,seed,protocol)
                hashes[str(path.relative_to(folder))]=hashlib.sha256(path.read_bytes()).hexdigest()
                if negative is None:
                    verified(path.parent,row,channels,seed)
                    other=ROOT/'env/arraydps-independent/bin/python'
                    assert other!=expected_python
                    try:
                        verified(path.parent,row,channels,seed,dict(protocol,executable=str(other)))
                    except ValueError as error:
                        assert 'Wrong inference environment' in str(error)
                        negative=dict(trial=str(path.parent.relative_to(ROOT)),expected_python=str(expected_python),
                                      substituted_python=str(other),old_checks_accepted=True,new_checks_rejected=True)
                    else:
                        raise AssertionError('Mixed environments accepted')
            runs[folder.name]=dict(protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),receipts=hashes)
    total=sum(len(r['receipts']) for r in runs.values())
    assert negative and total>0
    result=dict(completed_trials=total,checks=runs,checkpoint_sha256_from_hashed_launcher_protocol=checkpoint,
                negative_control=negative,scope='Retry integrity audit on completed waveforms and run receipts. No new inference.')
    (base/'evidence/inputs/arraydps-resume-environment-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(total,negative)


if __name__=='__main__':
    main()
