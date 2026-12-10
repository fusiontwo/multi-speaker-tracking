"""Rebuild SMS-WSJ's published room geometry and impulse responses without substituting speech."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'src/sms-wsj'
binding = root/'src/sms-wsj-rirgen'
sys.path.insert(0,str(source))
from sms_wsj.database import create_rirs


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    pending.replace(path)


def main(pilot):
    split, filename, number, count = ('cv_dev93','pilot','459',460) if pilot else ('test_eval92','test','0',1332)
    folder = root/'outputs/arraydps-sms-rooms'/filename
    folder.mkdir(exist_ok=True,parents=True)
    proof = base/'evidence/inputs/arraydps-sms-room-publisher.json'
    article, current, cpp = 'ab63d4bb7cd49e8c40a1e3c744362b0da68d3ba8','f6b94bb987d620fc8bbe005a92bd042e09a68d9b','bdcfa3d4079454e4518a94e03a6a22f29bc56b6d'
    for repo, revision in [(source,current),(binding,cpp)]:
        assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==revision
        subprocess.run(['git','-C',repo,'diff','--quiet',revision],check=True)
    original_cpp = subprocess.check_output(['git','-C',source,'show',article+':sms_wsj/reverb/rirgen/rirgen.h'])
    assert original_cpp == (binding/'rirgen/rirgen.h').read_bytes()
    releases = read(proof)
    if not pilot:
        calibration = read(base/'evidence/inputs/arraydps-sms-room-pilot.json')
        assert calibration['publisher_receipt_sha256']==sha(proof) and calibration['source_commit']==current
        assert len(calibration['filters']) == 4
    geometry_file = folder/'rooms/scenarios.json'
    datasets = {name:{'count': count if name==split else 0} for name in ('train_si284','cv_dev93','test_eval92')}
    if not geometry_file.exists():
        create_rirs.experiment.run(command_name='scenarios',config_updates=dict(
            database_path=str(geometry_file.parent),datasets=datasets))
    rooms = read(geometry_file)['datasets']
    assert set(rooms[split]) == {str(i) for i in range(count)} and all(not r for s,r in rooms.items() if s!=split)
    for uid, room in rooms[split].items():
        assert room['example_id']==uid and np.shape(room['sensor_position'])==(3,6) and np.shape(room['source_position'])==(3,4)
    single = folder/'single'
    single.mkdir(exist_ok=True)
    roster = {'datasets':{split:{number:rooms[split][number]}}}
    selected = single/'scenarios.json'
    if selected.exists():
        assert read(selected)==roster
    else:
        save(selected,roster)
    out = single/split/number
    generation = folder/'generation.json'
    if not generation.exists():
        if out.exists():
            raise RuntimeError('An incomplete native generation exists in '+str(out))
        start = time.monotonic()
        command=[str(Path(sys.executable).with_name('mpiexec')),'-n','2',sys.executable,'-m',
                 'sms_wsj.database.create_rirs','rirs','with',f'database_path={single}']
        subprocess.run(command,check=True,env=dict(os.environ,PYTHONPATH=str(source)))
        save(generation,dict(seconds=time.monotonic()-start,source_commit=current,command=command,scenario_sha256=sha(selected),
                             filters={p.name:sha(p) for p in sorted(out.glob('h_*.wav'))}))
    receipt = read(generation)
    assert receipt['scenario_sha256']==sha(selected) and receipt['source_commit']==current
    assert set(receipt['filters'])=={f'h_{i}.wav' for i in range(4)}
    checked={}
    for name, expected in receipt['filters'].items():
        p=out/name
        assert sha(p)==expected and sf.info(p).subtype=='DOUBLE'
        values,sr=sf.read(p,always_2d=True,dtype='float64')
        assert sr==8000 and values.shape==(8192,6) and np.isfinite(values).all()
        item=dict(file_sha256=expected,float64le_sha256=hashlib.sha256(values.astype('<f8').tobytes()).hexdigest(),
                  coefficients=values.size)
        if pilot:
            released=root/'data/sms-wsj-room-release'/name
            assert sha(released)==releases['files'][f'./{split}/{number}/{name}']['sha256']
            truth,rate=sf.read(released,always_2d=True,dtype='float64')
            assert rate==sr and truth.shape==values.shape
            delta=values-truth
            item.update(author_file_sha256=sha(released),author_float64le_sha256=hashlib.sha256(truth.astype('<f8').tobytes()).hexdigest(),
                        exact_coefficients=int(np.count_nonzero(delta==0)),maximum_absolute=float(np.max(np.abs(delta))),
                        relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(truth)))
        checked[name]=item
    record=dict(python=sys.executable,source_commit=current,publication_time_source_commit=article,rirgen_commit=cpp,
                cpp_sha256=sha(binding/'rirgen/rirgen.h'),publisher_receipt_sha256=sha(proof),
                geometry_sha256=sha(geometry_file),selected_room_sha256=sha(selected),split=split,room=number,
                geometry_count=count,filters=checked,native_rir_seconds=receipt['seconds'],
                notes='RIR and geometry only. No WSJ0 speech, observation, or separation score.')
    save(base/'evidence/inputs'/('arraydps-sms-room-'+filename+'.json'),record)
    print(split,count,number,receipt['seconds'],checked,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
