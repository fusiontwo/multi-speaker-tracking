"""Compare array metadata of the unmatched evaluation split to the authors' per-scene CSV."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
from spatex_scene_seed import base, builder, dataset, read, root, sha, src, validation_seed


class GeometryReached(Exception):
    """The released dataset has read the original utterances and generated the array."""


def run(count):
    subset='4_var_unmatch'
    evidence=base/'evidence/inputs'
    old=read(evidence/'spatex-scene-channels.json')
    audit=old['subsets'][subset]
    blob=subprocess.check_output(['git','-C',src,'show',old['author_commit']+':'+audit['author_file']])
    assert hashlib.sha256(blob).hexdigest()==audit['author_csv_sha256']
    author=list(csv.DictReader(io.StringIO(blob.decode())))
    assert len(author)==len(audit['roster'])==500
    template=read(src/'data_protocol'/subset/'meta.json')
    assert template['num_samples']==500 and template['segment_len']==2
    generator=read(evidence/'spatex-generator-history.json')['code_sha256']
    assert sha(Path(dataset.__file__))==generator['src/training/dataset.py']
    assert sha(Path(builder.__file__))==generator['src/training/build_testsets.py']
    builder.COMMON['input_dir']=str(root/'data/libri-verified/LibriSpeech')
    generated,_=builder._make_dataset(2.,500,builder._subset_configs()[subset])
    control=root/'outputs/spatex-recovered-seed/data/seg_2s'/subset/'meta/000000.json'
    pilot_meta=read(control)
    expected_path=evidence/'spatex-unmatched-geometry-roster-pilot.json'
    if count==500:
        assert read(expected_path)['pilot_full_metadata_sha256']==sha(control)
    frontend_load=dataset._load_wav
    array=generated._sample_array
    probes=[]
    raw_files={}
    @lru_cache(maxsize=None)
    def fingerprint(path):
        return sha(path)
    inputs=[]
    def load(path,*args):
        p=Path(path)
        raw_files[p.name]=fingerprint(p)
        inputs.append(p.name)
        return frontend_load(path,*args)
    def capture(*args):
        n,geometry,xyz=array(*args)
        probes.append(dict(microphones=n,geometry=geometry,coordinates=xyz.tolist()))
        raise GeometryReached
    rows=[]
    with patch.object(dataset,'_load_wav',load),patch.object(dataset,'_compose_sample_seed',validation_seed),patch.object(generated,'_sample_array',capture):
        for index in range(count):
            inputs.clear()
            try:
                generated[index]
            except GeometryReached:
                pass
            assert len(probes)==index+1 and len(inputs)>=2
            current=probes[-1]
            uid=f'{index:06d}'
            row=author[index]
            before=audit['roster'][index]
            assert row['sample_id']==uid==before['scene'] and int(row['n_valid_mics'])==before['author_mics']
            coords=np.asarray(current.pop('coordinates'),dtype='<f4')
            assert coords.shape==(current['microphones'],3)
            if index==0:
                assert np.array_equal(coords,np.asarray(pilot_meta['mic_xyz'],dtype='<f4')[:len(coords)])
                assert current['geometry']==pilot_meta['geometry_type'] and len(coords)==pilot_meta['n_valid_mics']
            rows.append(dict(scene=uid,source_utterances=list(inputs),array_sha256=hashlib.sha256(coords.tobytes()).hexdigest(),
                             **current,original_channels=before['physical_mics'],author_channels=before['author_mics']))
    result=dict(author_commit=old['author_commit'],author_csv_sha256=audit['author_csv_sha256'],
                generator=generator,pilot_full_metadata_sha256=sha(control),examined=count,
                original_differences=sum(r['original_channels']!=r['author_channels'] for r in rows),
                corrected_differences=sum(r['microphones']!=r['author_channels'] for r in rows),
                geometry_counts=dict(Counter(r['geometry'] for r in rows)),raw_utterance_checksums=raw_files,rows=rows,
                scope='Raw utterances and released array generator up to array creation, before room simulation. The two-second author CSV supplies channel counts, not XYZ coordinates.')
    dest=evidence/('spatex-unmatched-geometry-roster-'+('pilot' if count==1 else '500')+'.json')
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print(count,result['original_differences'],result['corrected_differences'],result['geometry_counts'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,choices=(1,500),required=True)
    run(parser.parse_args().count)
