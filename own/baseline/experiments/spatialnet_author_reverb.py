"""Run the SRMR authors' open MATLAB scorer and verify its relation to the challenge fixtures."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import pandas as pd
import xlrd
import soundfile as sf
from scipy.signal import resample_poly
from evaluation.io import digest
from experiments.figures import plt,save

ROOT=Path('results/metrics/spatialnet_author_reverb')
DEMO=Path('data_external/spatialnet_author_audio')
TOOL=Path('data_external/reverb_se_metrics/challenge.zip')
SCORER=Path('vendor/srmr_toolbox')
SIGNAL=Path('vendor/octave_signal')
METHODS={'unp':'Unprocessed','wpe':'WPE','wpe_bfit':'WPE + BeamformIt','wpd':'WPD','small':'SpatialNet-Small','large':'SpatialNet-Large'}


def quote(value):
    return "'"+str(Path(value).resolve()).replace("'","''")+"'"


def main():
    ROOT.mkdir(exist_ok=True);fixture=ROOT/'fixture';fixture.mkdir(exist_ok=True)
    with zipfile.ZipFile(TOOL) as z:
        names=z.namelist()
        xls=next(n for n in names if n.endswith('/Test_results.xls'))
        data=xlrd.open_workbook(file_contents=z.read(xls)).sheet_by_index(0)
        refs={float(data.cell_value(i,0)):float(data.cell_value(i,1)) for i in range(1,11)}
        examples=[]
        for n in names:
            if '/SRMRtoolbox-ReverbChallenge/audio/' in n and n.endswith('.wav'):
                p=fixture/Path(n).name;p.write_bytes(z.read(n))
                rt=float(p.stem.split('reverb')[-1]) if 'reverb' in p.stem else 0.
                examples.append((p,refs[rt]))
    if len(examples)!=10:raise ValueError('Missing organizer reference fixtures')
    expected=json.loads((DEMO/'inventory.json').read_text())['assets']
    jobs=[(p,'challenge',ref) for p,ref in sorted(examples)]
    for r in expected:
        p=Path(r['path'])
        if p.name.startswith('Reverb_'):
            if digest(p)!=r['sha256'] or r['channels']!=1 or r['sample_rate']!=16000:raise ValueError('Unexpected released waveform')
            jobs.append((p,'author',None))
    if len(jobs)!=70:raise ValueError('Need all 60 published REVERB WAVs')
    raw=ROOT/'octave_scores.tsv'
    driver=ROOT/'original_metric.m'
    cmds=['addpath(genpath('+quote(SIGNAL/'inst')+'));','addpath(genpath('+quote(SCORER)+'));',
        '[x,fs]=audioread('+quote(SCORER/'test/test.wav')+');',
        "value=SRMR(x,fs,'fast',0,'norm',0);", 'load('+quote(SCORER/'test/test.mat')+');',
        "assert(abs(value-correct_ratios(1))<1e-8);","f=fopen("+quote(raw)+",'w');"]
    for p,scope,_ in jobs:
        source=p
        if scope=='challenge':
            # The original P-code manual converts these 8 kHz fixture files to 16 kHz.
            x,rate=sf.read(p,dtype='float64')
            if rate!=8000:raise ValueError('Unexpected organizer fixture sampling rate')
            source=fixture/(p.stem+'_16k.wav')
            sf.write(source,resample_poly(x,2,1),16000,subtype='DOUBLE')
        cmds+=['[x,fs]=audioread('+quote(source)+');',"assert(fs==16000); v=SRMR(x,fs,'fast',0,'norm',0);",
               "fprintf(f,'"+p.name+"\\t%.15g\\n',v); fflush(f);"]
    cmds+=['fclose(f);'];driver.write_text('\n'.join(cmds)+'\n')
    env=dict(os.environ,OCTAVE_HOME=str(Path('.octave').resolve()),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (ROOT/'execution.log').open('w') as log:
        subprocess.run(['.octave/bin/octave','--no-gui','--quiet',str(driver)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with raw.open() as f:by_file={k:float(v) for k,v in csv.reader(f,delimiter='\t')}
    checks=[];records=[]
    for p,scope,reference in jobs:
        value=by_file[p.name]
        if not np.isfinite(value):raise ValueError('Nonfinite SRMR')
        if scope=='challenge':
            checks.append(dict(file=p.name,expected=reference,observed=value,difference=value-reference,sha256=digest(p)));continue
        _,room,idx,action=p.stem.split('_',3)
        records.append(dict(room=room,example=int(idx),action=action,SRMR=value,input_sha256=digest(p)))
    check=pd.DataFrame(checks);tbl=pd.DataFrame(records)
    tbl.to_csv(ROOT/'scores.csv',index=False);check.to_csv(ROOT/'official_fixtures.csv',index=False)
    vals=[]
    for (room,action),group in tbl.groupby(['room','action']):
        pivot=tbl[tbl.room==room].pivot(index='example',columns='action',values='SRMR')
        gain=pivot[action]-pivot.unp
        vals.append(dict(room=room,action=action,examples=len(group),mean=float(group.SRMR.mean()),mean_gain=float(gain.mean()),improved=int((gain>0).sum())))
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.6),sharey=True,layout='constrained')
    for room,ax in zip(('near','far'),axes):
        panel=tbl[tbl.room==room].pivot(index='example',columns='action',values='SRMR')
        for i,(_,row) in enumerate(panel.iterrows()):
            ax.plot(range(len(METHODS)),[row[k] for k in METHODS],color='#aeb9be',alpha=.66,lw=.65)
        ax.plot(range(len(METHODS)),[panel[k].mean() for k in METHODS],color='#376f80',marker='o',ms=3,lw=1.5,label='Mean of five')
        ax.set_xticks(range(6),['Raw','WPE','WPE+BF','WPD','Small','Large'],rotation=32,ha='right',fontsize=7)
        ax.set_title(room.capitalize()+' microphone');ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Speech-to-reverberation modulation ratio');axes[0].legend(frameon=False,fontsize=7)
    save(fig,'spatialnet_published_reverb','SRMR on all ten near/far REVERB examples released by the SpatialNet authors. Gray lines connect six published outputs from the same example. Dark points show the five-example condition mean. The original unnormalized time-domain SRMR method is run with the open MATLAB implementation by the metric authors. Its numerical comparison to the challenge answer sheet is retained. No dry reference, reference transcript or full split identity is assumed.',tbl)
    commits={str(path):subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for path in [SCORER,SIGNAL]}
    summary=dict(original_paper_full_split=False,source_files=60,examples=10,challenge_fixtures=10,
        challenge_max_abs_difference=float(check.difference.abs().max()),challenge_mean_abs_difference=float(check.difference.abs().mean()),
        toolbox_own_test_abs_tol=1e-8,scorer_revisions=commits,commands=digest(driver),script_sha256=digest(__file__),organizer_zip_sha256=digest(TOOL),
        scores_sha256=digest(ROOT/'scores.csv'),fixtures_sha256=digest(ROOT/'official_fixtures.csv'),results=vals,
        scope='Original trained outputs from a selected public author demo. Reference-free SRMR using the metric authors’ open code in GNU Octave, compared to the protected challenge-SRMR answer sheet on ten reference files. Published corpus statistics, ASR and full checkpoint reproduction are separate.')
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)


if __name__=='__main__':main()
