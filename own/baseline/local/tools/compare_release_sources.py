"""Compare numerical code to the repository history visible at each paper revision."""
import hashlib
import json
from pathlib import Path
import subprocess

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
scopes={'dicow':['src/models/dicow','src/data','src/utils','src/txt_norm','configs/decode','utils/diarizen_diar.py'],
        'dixtral':['src/data','src/models','src/txt_norm','src/utils','demo/pipeline.py'],
        'moss':['moss_transcribe_diarize','examples','pyproject.toml']}
rows=[]
for record in json.loads((base/'evidence/paper-versions.json').read_text()):
    model=record['model']
    if model not in scopes:continue
    repo=root/'src'/('ts-asr' if model=='dicow' else model)
    earlier=record['public_default_branch_at_paper_submission']
    current=record['runtime_commit']
    if not earlier:continue
    cmd=['git','-C',str(repo)]
    if subprocess.run([*cmd,'cat-file','-e',earlier+'^{commit}'],stderr=subprocess.DEVNULL).returncode:
        subprocess.run([*cmd,'fetch','--quiet','--no-tags','--depth=1','origin',earlier],check=True)
    paths=scopes[model]
    def blobs(revision):
        lines=subprocess.check_output([*cmd,'ls-tree','-r',revision,'--',*paths],text=True).splitlines()
        files={}
        for line in lines:
            meta,name=line.split('\t',1)
            if name.endswith(('.py','.yaml','.toml','.json')):files[name]=meta.split()[2]
        return files
    old,new=blobs(earlier),blobs(current)
    files=[dict(file=p,paper_time_blob=old.get(p),release_blob=new.get(p)) for p in sorted(set(old)|set(new))]
    row=dict(model=model,paper_time_commit=earlier,release_commit=current,scopes=paths,files=files,
             equal=sum(f['paper_time_blob']==f['release_blob'] for f in files),
             different=sum(f['paper_time_blob']!=f['release_blob'] for f in files))
    rows.append(row)
    print(model,row['equal'],row['different'],[f['file'] for f in files if f['paper_time_blob']!=f['release_blob']][:15],flush=True)
(base/'evidence/inputs/paper-release-numerical-sources.json').write_text(json.dumps(rows,indent=2)+'\n')
