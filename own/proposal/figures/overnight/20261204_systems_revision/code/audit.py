"""Rebuild all prior figure source tables from copies of committed journals, with protected originals."""
from shared import *
import shutil,tempfile,subprocess,csv
import pandas as pd
import numpy as np
py=ROOT/'evaluation/.venv/bin/python'
jobs={0:['main'],2:['main','astra_dose_score','local_dose_score'],3:['analyze','context_interaction','astra_panel'],4:['main'],5:['main'],6:['main','analyze'],7:['main','joint_null','language_implementations'],8:['main','contrast'],10:['main','transport'],11:['main','transfer','astra_select_score'],12:['main','routed_score','risk_transfer','reference_scorer'],14:['main','natural','causal_policy','retain_core_score','endpoint_score','equal_budget']}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with tempfile.TemporaryDirectory(prefix='systems-figure-audit-') as temp:
    repo=Path(temp)/'repo';own=repo/'own';mirror=own/'proposal';mirror.mkdir(parents=True)
    for p in ROOT.parents[1].iterdir():
        if p.name not in ('own','.git'): (repo/p.name).symlink_to(p)
    for p in ROOT.parent.iterdir():
        if p.name!='proposal':(own/p.name).symlink_to(p)
    for name in ('common','experiments','runs'):shutil.copytree(ROOT/name,mirror/name,symlinks=True)
    for name in ('manifests','llm-only','spatial-only','acoustic-only','data','evaluation'):(mirror/name).symlink_to(ROOT/name)
    figures=mirror/'figures/overnight'/RID
    for name in ('main','supplementary','code','source_data','diagnostics'):(figures/name).mkdir(parents=True,exist_ok=True)
    (mirror/'reports/overnight'/RID).mkdir(parents=True)
    env=os.environ|{'PYTHONPATH':os.pathsep.join(map(str,[mirror,mirror/'common/evaluation',mirror/'evaluation'])),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    steps=[]
    for i,names in jobs.items():
        for name in names:
            cmd=next((mirror/'experiments').glob(f'E{i:02d}_*'))/'src'/(name+'.py')
            with (HERE/'logs'/f'audit_E{i:02d}_{name}.log').open('w') as log:
                rc=subprocess.run([py,cmd],env=env,cwd=mirror,stdout=log,stderr=subprocess.STDOUT).returncode
            steps.append(dict(experiment=i,script=name,returncode=rc))
    pd.DataFrame(steps).to_csv(RES/'original_audit_steps.csv',index=False)
    with (HERE/'logs/audit_plot.log').open('w') as log:subprocess.run([py,mirror/'common/visualization/figures.py'],cwd=mirror,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    rows=[];diffs=[]
    for origin in sorted((OLD/'source_data').glob('*.csv')):
        new=figures/'source_data'/origin.name
        a=pd.read_csv(origin);active=new.exists()
        if not active:
            base=next((mirror/'experiments').glob('E11*/results/'+RID+'/policy_metrics.csv'))
            original_metrics=pd.read_csv(base).set_index('policy');b=original_metrics.loc[a.policy].reset_index()[list(a.columns)] if origin.name.endswith('_policies.csv') and 'policy' in a else pd.DataFrame()
        else:b=pd.read_csv(new)
        try:pd.testing.assert_frame_equal(a,b,rtol=1e-7,atol=1e-8);same=True
        except AssertionError as exc:same=False;(HERE/'logs'/('difference_'+origin.stem+'.txt')).write_text(str(exc))
        if list(a.columns)==list(b.columns) and len(a)==len(b):
            for col in a.columns:
                if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
                    av=a[col].to_numpy(float);bv=b[col].to_numpy(float)
                    unequal=~np.isclose(av,bv,rtol=1e-7,atol=1e-8,equal_nan=True)
                    if unequal.any():diffs.append(dict(source=origin.name,column=col,changed_rows=unequal.sum(),max_abs_difference=np.nanmax(abs(av-bv))))
                else:
                    unequal=~a[col].fillna('').eq(b[col].fillna(''))
                    if unequal.any():diffs.append(dict(source=origin.name,column=col,changed_rows=unequal.sum(),max_abs_difference=np.nan))
        rows.append(dict(figure=origin.name.split('_')[0],source=origin.name,rows=len(a),columns=len(a.columns),archived_sha256=sha(origin),replay_sha256=sha(new) if active else '',emitted_by_current_script=active,numeric_and_text_equal=same))
    pd.DataFrame(rows).to_csv(RES/'original_figure_audit.csv',index=False)
    pd.DataFrame(diffs).to_csv(RES/'original_column_differences.csv',index=False)

    from PIL import Image
    render=[]
    for origin in sorted(list((OLD/'main').glob('*.pdf'))+list((OLD/'supplementary').glob('*.pdf'))):
        new=figures/origin.parent.name/origin.name
        pair=[]
        for name,p in [('original',origin),('replay',new)]:
            dest=Path(temp)/(name+'_'+p.stem)
            subprocess.run(['pdftoppm','-r','120','-png','-singlefile',str(p),str(dest)],check=True)
            pair.append(np.array(Image.open(dest.with_suffix('.png')).convert('RGB')))
        a,b=pair;render.append(dict(figure=origin.stem,original_location=origin.parent.name,
            pixels=a.shape[0]*a.shape[1],changed_pixels=np.any(a!=b,axis=2).sum() if a.shape==b.shape else -1,
            complete_file_formats=all(origin.with_suffix('.'+e).is_file() and new.with_suffix('.'+e).is_file() for e in ('png','pdf','svg')),
            original_plot_script=str((OLD/'code'/('plot_'+origin.stem.split('_')[0]+'.py')).relative_to(ROOT))))
    pd.DataFrame(render).to_csv(RES/'original_visual_replay.csv',index=False)
