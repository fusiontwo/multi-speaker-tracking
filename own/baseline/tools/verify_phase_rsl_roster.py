"""Check the recording authors' angular grid against the actual RSL2019 filenames and PhaseCoder outputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
inputs=base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def audit(pilot):
    paper=root/'docs/phase-author-assets/camera-ready.txt'
    corpus=root/'docs/rsl-corpus-authors.html'
    assert 'TIMIT' in paper.read_text() and 'at 10° resolution' in paper.read_text()
    author_html=' '.join(corpus.read_text().split())
    assert sha(corpus)=='cbc9aee3027bcc1368f430a37363f782a6a1daed4ff2b8cc2fcd04e7b5317341'
    assert 'RSR2015' in author_html and '5 degree' in author_html
    inventory=read(inputs/'rsl-test-restored-wavs.json')
    angles=read(inputs/'phase-rsl-appendix-directions.json')['angle_bins_degrees']
    assert angles==list(range(-180,181,10))
    pairs={r['recording']:r for r in read(inputs/'phase-rsl-independent.json')['rows']}
    masks=read(inputs/'phase-rsl-test-recording-conditions.json')
    raw={Path(v['member']).name:v['wav_sha256'] for v in inventory['files']}
    chosen=[next(k for k in sorted(raw) if int(Path(k).stem.split('_')[2])%10==5)] if pilot else sorted(raw)
    positions=[]
    for name in chosen:
        _,distance,azimuth,condition=Path(name).stem.split('_')
        angle=int(azimuth)
        assert sha(root/'data/rsl2019-origin'/name)==raw[name]==pairs[name]['audio_sha256']
        outputs=[]
        for role,suffix in [('primary',''),('independent','-independent')]:
            path=root/'outputs'/('phase-rsl-fractional'+suffix)/Path(name).with_suffix('.npz')
            assert sha(path)==pairs[name][role+'_sha256']
            with np.load(path,allow_pickle=False) as arrays:
                outputs.append(arrays['azimuth'])
        assert np.array_equal(*outputs) and outputs[0].shape==(pairs[name]['frames'],38)
        floor=min(abs((v-angle+180)%360-180) for v in angles)
        assert floor in (0,5)
        positions.append(dict(name=name,distance_cm=int(distance),angle_deg=angle,condition=condition,
                              nearest_output_bin_error_deg=floor,frames=len(outputs[0]),wav_sha256=raw[name]))
    floors={r['name']:r['nearest_output_bin_error_deg'] for r in positions}
    summary=[]
    for mode in range(4):
        rows=[r for r in masks['per_recording'] if r['recording'] in floors and r['mode']==mode]
        assert len(rows)==len(positions)
        total=sum(r['active'] for r in rows)
        outside=[r for r in rows if floors[r['recording']]>0]
        outside_frames=sum(r['active'] for r in outside)
        assert all(r['error_sum']>=r['active']*floors[r['recording']] for r in rows)
        summary.append(dict(mode=mode,active_frames=total,off_grid_frames=outside_frames,
                            minimum_possible_frame_MAE_deg=sum(r['active']*floors[r['recording']] for r in rows)/total))
    dev=None
    if not pilot:
        with sqlite3.connect(f'file:{root}/outputs/phase-rsl-dev-fractional/probabilities.sqlite3?mode=ro',uri=True) as db:
            selected=db.execute('select member,raw_sha,azimuth from recordings order by rowid limit 22749').fetchall()
        assert len(selected)==22749
        observed=Counter()
        for member,digest,angle in selected:
            name=Path(member).stem
            match=re.fullmatch(r'RSL_(100|150)_(\d+)_([FM]00[123])_(\d+)',name)
            assert match and int(match[2])==angle and re.fullmatch('[0-9a-f]{64}',digest)
            observed[angle]+=1
        dev=dict(checked_raw_members=len(selected),angles_deg=sorted(observed),off_grid_recordings=sum(n for deg,n in observed.items() if deg%10),
                 ordered_member_hashes_sha256=hashlib.sha256(json.dumps(selected,separators=(',',':')).encode()).hexdigest())
    out=dict(paper='https://proceedings.mlr.press/v306/dementyev26a.html',paper_text_sha256=sha(paper),
             recording_authors='https://bidishasharma.github.io/RSL2019/',
             author_page_commit='ed2de1903f5afd2df5e1eac5e68661b575627438',author_page_sha256=sha(corpus),
             author_archive_sha256=inventory['archive_sha256'],phasecoder_output_centers_deg=angles,
             mask_receipt_sha256=sha(inputs/'phase-rsl-test-recording-conditions.json'),test_recordings=len(positions),
             off_grid_test_recordings=sum(v>0 for v in floors.values()),angles_deg=sorted({r['angle_deg'] for r in positions}),
             dev_prefix=dev,results=summary,recordings=positions,
             scope='All 80 test recordings retained in the full audit. Values are quantization lower bounds for diagnostic WebRTC masks. The authors’ actual speech mask remains unknown.')
    dest=inputs/('phase-rsl-roster'+('-pilot' if pilot else '')+'.json')
    temp=dest.with_suffix('.pending')
    temp.write_text(json.dumps(out,indent=2)+'\n')
    temp.replace(dest)
    print(len(positions),out['off_grid_test_recordings'],summary,dev and (len(dev['angles_deg']),dev['off_grid_recordings']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    audit(p.parse_args().pilot)
