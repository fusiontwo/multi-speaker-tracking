"""Cross-check each original development WAV, its two raw inferences and all four activity masks."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(raw):
    diagnostic=root/'outputs/phase-rsl-dev-local-independent'
    origin=root/'outputs/phase-rsl-dev-fractional'
    stage=[diagnostic.with_name(diagnostic.name+'-pilot'),diagnostic]
    peers=[origin,origin.with_name(origin.name+'-independent')]
    commands=[json.loads((p/'command.json').read_bytes()) for p in peers]
    assert commands[0]['python']!=commands[1]['python']
    for key in ['source_commit','model_sha256','checkpoint_files','fractional_pcm']:
        assert commands[0][key]==commands[1][key]
    records={}
    for p in stage:
        assert (p/'layout.json').is_file()
        batch=json.loads((p/'raw-members.json').read_bytes())
        assert not records.keys() & batch.keys()
        assert len(batch)==1 if p==stage[0] else bool(batch)
        command=json.loads((p/'command.json').read_bytes())
        assert command==dict(commands[1],corpus='rsl_dev_local',pilot=p==stage[0])
        records.update(batch)
    dbs=[sqlite3.connect((p/'probabilities.sqlite3').as_uri()+'?mode=ro',uri=True) for p in peers]
    frames=0
    for name,rec in records.items():
        wav=raw.parent/name
        assert wav.resolve().is_relative_to(raw.resolve()) and sha(wav.read_bytes())==rec['raw_sha256']
        for db in dbs:
            digest,n,angle,posterior,packed,mask=db.execute(
                'SELECT raw_sha,frames,azimuth,probability_sha,probabilities,webrtc_center_masks FROM recordings WHERE member=?',
                (name,)).fetchone()
            probabilities=zlib.decompress(packed)
            assert digest==rec['raw_sha256'] and n==rec['frames'] and angle==rec['azimuth']
            assert len(probabilities)==n*38*4 and posterior==rec['posterior_sha256']==sha(probabilities)
            assert len(mask)==4*((n+7)//8) and sha(mask)==rec['mask_sha256']
        frames+=rec['frames']
    report=dict(scope='New independent raw inference on dev members. The publisher archive is still being checked by both development jobs.',
                member_source=str(raw),checkpoint_files=commands[0]['checkpoint_files'],model_sha256=commands[0]['model_sha256'],
                environments=[c['python'] for c in commands],newly_inferred=len(records),frames=frames,posterior_values=38*frames,
                stage_receipts_sha256=[sha((p/'raw-members.json').read_bytes()) for p in stage],members=records)
    dest=base/'evidence/inputs/phase-rsl-dev-local-independent.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(dest)
    print(len(records),frames,38*frames)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_directory',type=Path)
    verify(parser.parse_args().raw_directory)
