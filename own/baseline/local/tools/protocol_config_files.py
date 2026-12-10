"""Bind published inference settings to the exact Git blob or pinned model snapshot."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib

import yaml

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
locks=json.loads((base/'locks/hub.json').read_bytes())

@lru_cache(None)
def official_config(source, revision, filename, model_snapshot=False):
    tree=root/('models' if model_snapshot else 'src')/source
    contents=(tree/filename).read_bytes()
    algo=lambda b: hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    if model_snapshot:
        entry=locks[source]
        assert entry['revision']==revision and algo(contents)==entry['files'][filename]['blob']
        url=f"https://huggingface.co/{entry['id']}/blob/{revision}/{filename}"
    else:
        assert contents==subprocess.check_output(['git','-C',tree,'show',revision+':'+filename])
        remote=subprocess.check_output(['git','-C',tree,'remote','get-url','origin'],text=True).strip().removesuffix('.git')
        url=f'{remote}/blob/{revision}/{filename}'
    kind=Path(filename).suffix
    if kind=='.toml': config=tomllib.loads(contents.decode())
    elif kind=='.json': config=json.loads(contents)
    else: config=yaml.load(contents,Loader=yaml.BaseLoader)
    return dict(url=url,sha256=hashlib.sha256(contents).hexdigest(),git_blob=algo(contents),configuration=config)

def sources(model,ck,ds,condition,git_rev):
    src={'dicow':'ts-asr'}.get(model,model)
    at=lambda name:official_config(src,git_rev,name)
    card=lambda name:official_config(src,ck,name,True)
    if model=='community': return [card('config.yaml')]
    if model=='diarizen':
        src='diarizen-v2' if ck==locks['diarizen-v2']['revision'] else 'diarizen'
        return [card('config.toml')]
    if model=='lseend':
        key=next((k for name,k in [('AMI','ami'),('CALLHOME','callhome'),('DIHARD II ','dihard2'),('DIHARD III','dihard3')] if ds.startswith(name)),'')
        prefix='LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg'
        return [at(prefix+('_'+key if key else '')+'_infer.yaml')]
    if model=='moss': return [card(k) for k in ('generation_config.json','preprocessor_config.json','processor_config.json')]
    if model=='dicow':
        files=['configs/decode/dicow_v3_greedy.yaml','configs/decode/dicow_v3_beam_joint.yaml']
        if not condition.startswith('oracle'):files.append('configs/decode/dicow_v3_beam_joint_diar.yaml')
        return [at(name) for name in files]
    if model=='dixtral':
        return [at('configs/decode_qa/qa_ft.yaml' if ds.startswith('NSF-QA') else 'configs/decode/qa_ft.yaml')]
    if model=='arraydps':return [at('conf/conf_libritts_unet1d_attention_8k.yaml')]
    if model=='spatex': return [at('configs/spatex_fixed4.json' if 'fixed-array training' in condition else 'configs/spatex_variable.json')]
    return []
