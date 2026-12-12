"""Recover overlapping markers in the authors' Figure 4 using its published spatial-token clock."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image

base=Path(__file__).resolve().parents[1]
inputs=base/'evidence/inputs'
previous=inputs/'phase-figure4.json'
figure=json.loads(previous.read_bytes())
poster=json.loads((inputs/'phase-icml-poster.json').read_bytes())
archive=base/'.artifacts/docs/phasecoder-v2-source.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==figure['source_archive_sha256']
with tarfile.open(archive) as tar:
    png=tar.extractfile('trajectory_graph.png').read()
assert hashlib.sha256(png).hexdigest()==figure['figure_png_sha256']
im=Image.open(io.BytesIO(png)).convert('RGBA')
canvas=Image.new('RGBA',im.size,'white')
canvas.alpha_composite(im)
blue=(np.asarray(canvas)[:,:,:3]==[31,119,180]).all(axis=2)
x0,x1=figure['x_ticks_px'][0],figure['x_ticks_px'][-1]
y0,y1=figure['y_ticks_px'][-1],figure['y_ticks_px'][0]
assert (x0,x1,y0,y1)==(427,1775,1141,85) and '160' in str(poster['observed'])
# The strip containing the legend is checked separately for any disk centers.
def markers(half_height,half_width):
    found={}
    for tick in range(157):
        x=round(x0+tick*.16*(x1-x0)/25)
        for angle in range(0,181,10):
            y=round(y0-angle*(y0-y1)/180)
            if any(blue[y+dy-half_height:y+dy+half_height+1,x-half_width:x+half_width+1].all()
                   for dy in (-1,0,1)):
                assert tick not in found
                found[tick]=(angle,x,y)
    return found

found=markers(10,3)
for dimensions in [(9,3),(9,4),(10,2),(10,4),(11,2)]:
    assert markers(*dimensions)==found
original={(round(p['time_s']/.16),round(p['degrees']/10)*10) for p in figure['published_model_points']
          if abs(p['time_s']-.16*round(p['time_s']/.16))<=25/(x1-x0)}
decoded={(tick,v[0]) for tick,v in found.items()}
assert original<=decoded and len(original)==51 and min(v[2] for v in found.values())>350
# Validate the entire colored curve. All ink must fall on a measured marker disk or the connecting lines.
blue[:350]=False
yy,xx=np.nonzero(blue)
unexplained=np.full(len(xx),np.inf)
for _,x,y in found.values():
    unexplained=np.minimum(unexplained,np.hypot(xx-x,yy-y)-11.5)
points=list(found.values())
for (_,x,y),(_,u,v) in zip(points,points[1:]):
    dx,dy=u-x,v-y
    t=np.clip(((xx-x)*dx+(yy-y)*dy)/(dx*dx+dy*dy),0,1)
    unexplained=np.minimum(unexplained,np.hypot(xx-(x+t*dx),yy-(y+t*dy))-1.7)
assert unexplained.max()<2
result=dict(png_sha256=figure['figure_png_sha256'],digitization_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
            clock_evidence_sha256=hashlib.sha256((inputs/'phase-icml-poster.json').read_bytes()).hexdigest(),
            seconds_per_tick=.16,previous_isolated_markers=len(original),total_markers=len(found),
            blue_curve_pixels=len(xx),max_pixel_residual=float(unexplained.max()),
            points=[dict(tick=k,seconds=k*.16,angle=v[0],x=v[1],y=v[2]) for k,v in found.items()])
out=inputs/'phase-figure4-raster-markers.json'
out.write_text(json.dumps(result,indent=2)+'\n')
print(len(found),len(xx),unexplained.max())
