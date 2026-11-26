"""Read the authors' plotted progressive-training trace from the Figure 3 vector PDF."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

import numpy as np
from pypdf import PdfReader
from pypdf.generic import ContentStream

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
url = 'https://arxiv.org/src/2410.06670v2'
archive = root / 'docs/lseend-v2-sources.tar.gz'
digest = 'bb525f5acd99afc46c8f5808b2003ab0bbde0bfab5ff78408038c1705497c34e'
if not archive.exists():
    with urlopen(url, timeout=60) as response:
        data = response.read()
    assert hashlib.sha256(data).hexdigest() == digest
    archive.write_bytes(data)
assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
member = 'figs/der_dev_smth_v4.pdf'
with tarfile.open(archive) as tar:
    tex = tar.extractfile('bare_jrnl_new.tex').read()
    data = tar.extractfile(member).read()
assert member.encode() in tex and b'Savizky-Golay' in tex
pdf = PdfReader(io.BytesIO(data))
page = pdf.pages[0]
labels = {}
def label(text, cm, tm, font, size):
    if text.strip():
        labels[text.strip()] = cm[5]
page.extract_text(visitor_text=label)
ticks_x, ticks_y, legend, curves = [], [], {}, {}
color = None
points = []
for operands, operator in ContentStream(page['/Contents'], pdf).operations:
    if operator in (b'RG', b'SCN', b'G'):
        color = tuple(map(float, operands))
    if operator == b'm':
        points = [tuple(map(float, operands))]
    elif operator == b'l':
        points.append(tuple(map(float, operands)))
    elif operator == b'S' and points:
        x, y = points[0]
        u, v = points[-1]
        if len(points) == 2 and x == u and abs((v-y)-266.112)<1e-5:
            ticks_x.append(x)
        elif len(points) == 2 and y == v and abs((u-x)-357.12)<1e-5:
            ticks_y.append(y)
        elif len(points)>100:
            assert color not in curves
            curves[color] = points
        elif color in curves and len(points)==3 and y==v:
            legend[color] = y
        points = []
ticks_x = sorted(set(ticks_x))
ticks_y = sorted(set(ticks_y))
assert len(curves)==len(legend)==6
x_values = np.arange(200,2201,400)
y_values = np.arange(19,28)
assert all(str(int(n)) in labels for n in [*x_values,*y_values])
# The bounding box contributes horizontal and vertical border lines as well.
ticks_x = [v for v in ticks_x if 57.6001<v<414.7199]
ticks_y = [v for v in ticks_y if 38.0159<=v<304.1279]
assert len(ticks_x)==len(x_values) and len(ticks_y)==len(y_values)
xcoef = np.polyfit(ticks_x,x_values,1)
ycoef = np.polyfit(ticks_y,y_values,1)
assert np.max(abs(np.polyval(xcoef,ticks_x)-x_values))<1e-4
assert np.max(abs(np.polyval(ycoef,ticks_y)-y_values))<1e-4
published = '200s->400s->800s->1600s'
color, = [c for c,y in legend.items() if 3<y-labels[published]<4]
x, y = np.array(curves[color]).T
assert len(x)==398 and x[-1]==x[-2] and y[-1]==y[-2]
x,y=x[:-1],y[:-1]
seconds = np.polyval(xcoef,x)
times = np.rint(seconds).astype(int)
assert np.max(abs(seconds-times))<1e-4
assert (times[0],times[-1])==(100,2400) and np.all(np.diff(times)>0) and np.all(times%5==0)
der = np.polyval(ycoef,y)
assert np.max(abs(der-np.round(der,2)))<1e-5
report = dict(source=url,archive_sha256=digest,figure_member=member,figure_sha256=hashlib.sha256(data).hexdigest(),
              legend=published,stroke_color=color,axis_ticks=dict(seconds=ticks_x,percent=ticks_y),
              scope='Smoothed published visualization on AMI development. The raw scores and filter parameters are unspecified.',
              vertices=[dict(seconds=int(t),smoothed_DER=float(round(d,2))) for t,d in zip(times,der,strict=True)])
previous = root/'docs/lseend-v1-sources.tar.gz'
previous_url = 'https://arxiv.org/src/2410.06670v1'
previous_digest = 'a5f84591da88337b9850eb85a6067b19da0dce41ae7fc0010c36d3d215085334'
if not previous.exists():
    with urlopen(previous_url,timeout=60) as response:
        payload=response.read()
    assert hashlib.sha256(payload).hexdigest()==previous_digest
    previous.write_bytes(payload)
assert hashlib.sha256(previous.read_bytes()).hexdigest()==previous_digest
with tarfile.open(previous) as tar:
    assert tar.extractfile(member).read()==data
report['first_submission']=dict(source=previous_url,archive_sha256=previous_digest,identical_figure=True)
dest=base/'evidence/inputs/lseend-ami-figure3-curve.json'
dest.write_text(json.dumps(report,indent=2)+'\n')
print(len(times),report['vertices'][0],report['vertices'][-1])
