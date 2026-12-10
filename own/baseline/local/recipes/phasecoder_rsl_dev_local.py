"""Independently infer available RSL development WAVs whose bytes match original archive members."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import sys
import zlib

import numpy as np
from scipy.io import wavfile
from phasecoder_jax import checkpoint_utils, phasecoder_model
from phasecoder_frames import azimuth_probabilities
from phasecoder_rsl_geometry import microphone_positions
from phasecoder_rsl_vad import masks

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    inspected=root/'outputs/phase-rsl-dev-fractional'
    target=inspected.with_name(inspected.name+'-independent')
    identity=read(target/'configuration.json')
    weights=read(target/'command.json')
    actual=read(args.output/'command.json')
    assert actual==dict(weights,corpus='rsl_dev_local',pilot=args.pilot)
    assert weights['python']==sys.executable==str(root/'env/phasecoder-independent/bin/python')
    assert actual['fractional_pcm'] and args.fractional_pcm
    assert sha(Path(phasecoder_model.__file__))==identity['model']==actual['model_sha256']
    assert sha(Path(checkpoint_utils.__file__))==identity['loader']
    assert args.raw_directory.name=='RSL2019'
    coords=microphone_positions(args.output)
    assert np.array_equal(coords,identity['coords']) and identity['raw_channels']=={'4':[0,1,2,3],'6':[1,2,3,4]}
    geometry=phasecoder_model.arbitrary_mic_geometry_embeddings(coords)
    model=checkpoint_utils.load_model()
    records=args.output/'raw-members.json'
    results=read(records) if records.is_file() else {}
    dbfile='probabilities.sqlite3'
    with sqlite3.connect((inspected/dbfile).as_uri()+'?mode=ro',uri=True) as first, sqlite3.connect(target/dbfile,timeout=60) as second:
        store='SELECT raw_sha,frames,azimuth,probability_sha,webrtc_center_masks FROM recordings WHERE member=?'
        for distance in ('100cm','150cm'):
            for path in sorted((args.raw_directory/distance).rglob('*.wav')):
                member=str(path.relative_to(args.raw_directory.parent))
                source=first.execute('SELECT raw_sha FROM recordings WHERE member=?',(member,)).fetchone()
                if source is None:
                    continue
                raw=path.read_bytes()
                digest=hashlib.sha256(raw).hexdigest()
                assert digest==source[0],member
                stored=second.execute(store,(member,)).fetchone()
                if stored:
                    assert stored[0]==digest
                    if member in results:
                        assert results[member]['posterior_sha256']==stored[3]
                        assert results[member]['mask_sha256']==hashlib.sha256(stored[4]).hexdigest()
                        if args.pilot:
                            return
                    continue
                match=re.fullmatch(r'RSL_(100|150)_(\d+)_([FM]\d+)_(\d+)\.wav',path.name)
                assert match and distance==match[1]+'cm'
                rate,pcm=wavfile.read(io.BytesIO(raw))
                raw_mics=pcm[:,identity['raw_channels'][str(pcm.shape[1])]]
                probabilities=azimuth_probabilities(model,geometry,raw_mics,rate,fractional_pcm=True)
                assert probabilities.shape[1]==38
                packed=probabilities.astype('<f4',copy=False).tobytes()
                raw_mask=np.packbits(masks(raw_mics,rate,len(probabilities)),axis=1).tobytes()
                signature=(digest,len(probabilities),int(match[2]),hashlib.sha256(packed).hexdigest(),raw_mask)
                # Only compare the other run's result after decoding this WAV in this environment.
                assert signature==first.execute(store,(member,)).fetchone(),member
                second.execute('BEGIN IMMEDIATE')
                same=second.execute(store,(member,)).fetchone()
                if same is None:
                    second.execute('INSERT INTO recordings VALUES(?,?,?,?,?,?,?)',
                                   (member,*signature[:4],zlib.compress(packed),raw_mask))
                else:
                    assert same==signature
                results[member]=dict(raw_sha256=digest,frames=len(probabilities),azimuth=int(match[2]),
                                     posterior_sha256=signature[3],mask_sha256=hashlib.sha256(raw_mask).hexdigest())
                tmp=records.with_suffix('.pending')
                tmp.write_text(json.dumps(results,indent=2)+'\n')
                tmp.replace(records)
                second.commit()
                print(len(results),member,flush=True)
                if args.pilot:
                    return
    assert results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--raw-directory',type=Path,required=True)
    p.add_argument('--fractional-pcm',action='store_true',required=True)
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args())
