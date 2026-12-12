"""Digitize the authors' plotted samples and identify the recording using only OptiTrack and the dashed curve."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import center_of_mass, distance_transform_edt, label, maximum_filter

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
source = ROOT/'docs/phasecoder-v2-source.tar.gz'
if not source.is_file():
    with urlopen('https://arxiv.org/src/2601.21124v2',timeout=45) as stream:
        source.write_bytes(stream.read())
source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
assert source_hash=='6320b4ef6cc3e34fa2fd4cbaaab5474700e7d86f6b3c80774ad574770c0867e7'
with tarfile.open(source) as tar:
    blob = tar.extractfile('trajectory_graph.png').read()
image = Image.open(io.BytesIO(blob)).convert('RGBA')
assert image.size==(1890,1438)
canvas = Image.new('RGBA',image.size,'white')
canvas.alpha_composite(image)
rgb = np.asarray(canvas)[:,:,:3]
# Centers of the six vertical labeled grid lines (0,5,...,25 s) and the five
# horizontal ticks (180,135,90,45,0 degrees), measured on the original PNG.
xticks = [427,696,966,1235,1505,1775]
yticks = [85,349,613,877,1141]
def seconds(x):
    return (x-xticks[0])*25/(xticks[-1]-xticks[0])
def degrees(y):
    return (yticks[-1]-y)*180/(yticks[-1]-yticks[0])
blue = (rgb==[31,119,180]).all(axis=2)
blue[:350] = False  # legend above the plotted trajectory
distance = distance_transform_edt(blue)
peaks = (distance==maximum_filter(distance,size=17)) & (distance>7)
components,n = label(peaks)
centers = sorted(center_of_mass(peaks,components,range(1,n+1)),key=lambda pair:pair[1])
predictions = [dict(x=float(x),y=float(y),time_s=seconds(x),degrees=degrees(y)) for y,x in centers]
dark = (rgb==[51,51,51]).all(axis=2)
gt = []
for x in range(xticks[0],xticks[-1]+1,4):
    yy = np.flatnonzero(dark[375:1000,x])+375
    if len(yy)>=2 and np.ptp(yy)<30:
        gt.append([float(seconds(x)),float(degrees(np.median(yy)))])
truth = np.asarray(gt)
assert len(gt)>150 and len(predictions)>45
assets = ROOT/'data/phase-locata-task3'
manifest = json.loads((assets/'manifest.json').read_text())
assert len(manifest)==16
for row in manifest:
    assert hashlib.sha256((assets/row['file']).read_bytes()).hexdigest()==row['sha256']
def xyz(a):
    return np.column_stack([a[axis] for axis in 'xyz'])
matches = []
for src in sorted(assets.rglob('position_source_*.txt')):
    s = np.genfromtxt(src,names=True)
    a = np.genfromtxt(src.parent/'position_array_benchmark2.txt',names=True)
    assert np.array_equal(a['second'],s['second'])
    t = s['hour']*3600+s['minute']*60+s['second']
    t -= t[0]
    rot = np.stack([a[f'rotation_{i}{j}'] for i in (1,2,3) for j in (1,2,3)],axis=-1).reshape(-1,3,3)
    rel = np.einsum('tji,tj->ti',rot,xyz(s)-xyz(a))
    angle = np.degrees(np.arctan2(rel[:,1],rel[:,0]))
    valid = truth[:,0]<=t[-1]
    observed = np.interp(truth[valid,0],t,angle)
    error = np.abs((observed-truth[valid,1]+180)%360-180)
    matches.append(dict(file=str(src.relative_to(assets)),duration_s=float(t[-1]),points=int(valid.sum()),
                        mean_abs_deg=float(error.mean()),max_abs_deg=float(error.max())))
matches.sort(key=lambda row:row['mean_abs_deg'])
angles = np.array([p['degrees'] for p in predictions])
doc = dict(source_archive_sha256=source_hash,figure_png_sha256=hashlib.sha256(blob).hexdigest(),
           pose_manifest_sha256=hashlib.sha256((assets/'manifest.json').read_bytes()).hexdigest(),
           x_ticks_px=xticks,y_ticks_px=yticks,angle_quantization_max_distance_to_10_deg=float(np.max(np.abs(angles/10-np.round(angles/10)))*10),
           candidates_by_ground_truth_only=matches,ground_truth_points=gt,published_model_points=predictions)
(BASE/'evidence/inputs/phase-figure4.json').write_text(json.dumps(doc,indent=2)+'\n')
print(len(gt),len(predictions),doc['angle_quantization_max_distance_to_10_deg'],matches[:2],flush=True)
