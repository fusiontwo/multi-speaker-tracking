"""Check counts, artifacts and measured provenance; render all final paper panels."""
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
import scipy
import sklearn
import matplotlib
from PIL import Image,ImageDraw
import numpy as np
import pandas as pd
import experiment as e
import evaluate as v

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for buf in iter(lambda:stream.read(2**20),b''):h.update(buf)
    return h.hexdigest()

def run():
    inputdir=e.EP/'unzipped_16channel'
    resources=dict(cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),
                   threads_visible=os.cpu_count(),blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),workers=4)
    config=dict(episode=str(e.EP),input_sha256={p.name:digest(p) for p in sorted(inputdir.glob('*.wav'))},
                program_sha256=e.m.read_json(e.EP/'episode.json')['program_sha256'],resources=resources,
                packages=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                              sklearn=sklearn.__version__,matplotlib=matplotlib.__version__),
                sample_rate=e.m.FS,fft=e.m.FFT,hop=e.m.HOP,frames=e.m.CONTEXT,band_hz=[300,3200],dev_until_s=1620,
                strict_eval_start='support start > 1620s',oracle_tie_tolerance=1e-9,mic_xy_m=e.POS.tolist(),seat_az_deg=np.rad2deg(e.AZ).tolist())
    (e.OUT/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    metrics=pd.concat([pd.read_csv(p) for p in v.RT.glob('metrics-*.csv')])
    rows=[]
    import math
    for k in (2,3,4,6,8,12,16):
        tab=pd.read_csv(v.RT/f'subsets-{k}.csv')
        assert len(tab)==math.comb(16,k)
        for method in ['individual','joint']:
            if k==2 and method=='joint':
                assert tab.joint_tie_fraction.min()==1
                continue
            a=tab[method]
            rows.append(dict(k=k,method=method,n=len(a),mean=a.mean(),variance=a.var(ddof=0),sd=a.std(ddof=0),
                             min=a.min(),q10=a.quantile(.1),q25=a.quantile(.25),median=a.median(),
                             q75=a.quantile(.75),q90=a.quantile(.9),max=a.max()))
            r=metrics.query("k==@k and method==@method and group=='all' and policy=='random'")
            np.testing.assert_allclose(a.mean(),r.both.iloc[0])
    v.save_csv(rows,'census_summary.csv')
    for p in ('pair_windows.csv','excerpt_scores.csv','sweep_similarity.csv'):
        a=e.OBS1/p
        assert digest(a)==digest(e.OUT.parents[1]/'baseline/observations/uma16-n01/a1-calibrated'/p)
    with tempfile.TemporaryDirectory() as tmp:
        for folder,stem in [(e.OUT/'figures','obs2'),(e.OBS1,'obs1')]:
            files=sorted(folder.glob('*.pdf'))
            if stem=='obs2':
                assert len(list(folder.glob('fig[1-7]-*.pdf')))==7
                assert (folder/'obs2-experiment-overview.pdf') in files
            sheet=Image.new('RGB',(1360,((len(files)+1)//2)*350),'#eeeeee')
            for i,p in enumerate(files):
                path=Path(tmp)/p.stem
                subprocess.run(['pdftoppm','-singlefile','-png','-r','168',str(p),str(path)],check=True)
                fonts=subprocess.check_output(['pdffonts',str(p)],text=True).splitlines()[2:]
                assert fonts and all('TimesNewRoman' in x and 'yes' in x for x in fonts),fonts
                if stem=='obs2':assert min(Image.open(p.with_suffix('.png')).info['dpi'])>599
                im=Image.open(path.with_suffix('.png'));im.thumbnail((660,325))
                x=i%2*680;y=i//2*350
                sheet.paste(im,(x,y+21));ImageDraw.Draw(sheet).text((x,y+2),p.stem,fill='black')
            sheet.save(Path('/tmp')/f'uma-final-{stem}.png')
    print('OK: 25199 subsets, obs1 measurement CSVs, seven obs2 result figures and the overview, embedded Times New Roman.')
if __name__=='__main__':run()
