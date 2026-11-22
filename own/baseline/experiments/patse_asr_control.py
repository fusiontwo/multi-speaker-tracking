"""Score clean-source ASR independently of extraction, and transcribe public PATSE outputs."""
import csv
import hashlib
import importlib.metadata
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from urllib.parse import quote

import requests
from huggingface_hub import HfApi,snapshot_download
from faster_whisper.utils import get_assets_path
from baselines.patse.transcribe import CONFIG,TargetTranscriber,tokens,word_errors
from evaluation.io import digest,write_jsonl

ROOT=Path('results/metrics/patse_original_asr')
SOURCES=Path('docs/sources/asset_search')
DATASET='real-recordings/LibriReplay-DOA'
REV='3dbff9bef0a6b5466c050e79d661334c1a112ca7'
DEMO='6e75f51bab6f207bf1cc1871d595639f12d7d440'
FILES=['model.bin','config.json','preprocessor_config.json','tokenizer.json','vocabulary.json']


def verified_download(url,identity):
    for attempt in range(4):
        try:
            response=requests.get(url,timeout=(15,80))
            response.raise_for_status()
            blob=response.content
            check=hashlib.sha256(blob).hexdigest() if len(identity)==64 else hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()
            if check!=identity:
                raise ValueError('Source blob mismatch')
            return blob
        except (requests.RequestException,ValueError):
            if attempt==3: raise


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(CONFIG.read_text())
    index=HfApi().dataset_info(DATASET,revision=REV,files_metadata=True)
    files={r.rfilename:(r.lfs.sha256 if r.lfs else r.blob_id) for r in index.siblings}
    data=list(csv.DictReader((SOURCES/'libri_replay_test.csv').open()))
    clean={}
    for row in data:
        ref=(row['asr_label_path'],row['session_key'],row['speaker_id'],row['speaker_activity_path'])
        if clean.setdefault(row['clean_path'],ref)!=ref:
            raise ValueError('Inconsistent text for shared clean playback')
    if len(data)!=1140 or len(clean)!=285 or len({r['recorded_path'] for r in data})!=456:
        raise ValueError('Incomplete LibriReplay evaluation metadata')
    base=f'https://huggingface.co/datasets/{DATASET}/resolve/{REV}/'
    def get_clean(name):
        label,session,spk,activity=clean[name]
        intervals=[list(map(float,line.split())) for line in verified_download(base+quote(activity),files[activity]).decode().splitlines() if line.strip()]
        return dict(path=name,session=session,speaker=spk,reference=tokens(verified_download(base+quote(label),files[label]).decode()),
                    reference_blob=files[label],reference_activity=intervals,activity_blob=files[activity],audio=verified_download(base+quote(name),files[name]))
    root_tree=json.loads((SOURCES/'patse_demo_tree.json').read_text())['data']
    if root_tree['sha']!=DEMO:
        raise ValueError('Demo source revision mismatch')
    selected=[x for x in root_tree['tree'] if x['path'] in [f'02_family_{i}_398_27-495_58.wav' for i in 'ABC']]
    if len(selected)!=3:
        raise ValueError('Require the three published PATSE target streams')
    protocol=dict(config=cfg, revision=REV,demo_revision=DEMO, corpus='all 285 distinct clean playback streams',
        reuse='Four physical configurations share each clean target; score the target once.',
        weights=cfg['revision'],seed=None,deterministic_decode='temperature 0, beam 5',
        dependency_versions={k:importlib.metadata.version(k) for k in ['faster-whisper','ctranslate2','onnxruntime']},
        vad_sha256=digest(Path(get_assets_path())/'silero_vad_v6.onnx'), config_sha256=digest(CONFIG),
        code_sha256=digest('baselines/patse/transcribe.py'),index_sha256=digest(SOURCES/'libri_replay_test.csv'))
    p=ROOT/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:
        raise ValueError('Fixed ASR conditions changed')
    p.write_text(json.dumps(protocol,indent=2)+'\n')
    rows=[]
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='patse_verified_whisper_') as tmp:
        models=Path(tmp)/'model'
        external=os.environ.get('PATSE_WHISPER_DIR')
        if external:
            models=Path(external)
        else:
            snapshot_download(repo_id=cfg['repository'],revision=cfg['revision'],allow_patterns=FILES,local_dir=models)
        model=TargetTranscriber(models)
        # CTranslate2 has loaded the published weights; return temporary space immediately.
        if not external:
            (models/'model.bin').unlink()
        for row in selected:
            wav=Path(tmp)/row['path']
            wav.write_bytes(verified_download(f'https://raw.githubusercontent.com/exp-demos/PATSE-audio-demo/{DEMO}/'+row['path'],row['sha']))
            result=model.recognize(wav)
            rows.append(dict(author_filename=row['path'],git_blob=row['sha'],**result))
        write_jsonl(ROOT/'teidan_author_streams.jsonl',rows)
        rows=[]
        todo=[]
        (ROOT/'clean').mkdir(exist_ok=True)
        for name in sorted(clean):
            saved=ROOT/'clean'/(Path(name).stem+'.json')
            if saved.exists():
                result=json.loads(saved.read_text())
                if result['input_sha256']!=files[name] or result['protocol_sha256']!=digest(p):
                    raise ValueError('Conflicting clean-source receipt')
                rows.append(result)
            else:
                todo.append(name)
        with ThreadPoolExecutor(max_workers=3) as workers:
            queue={}
            for i,name in enumerate(todo):
                for j in range(i,min(i+3,len(todo))):
                    if j not in queue:
                        queue[j]=workers.submit(get_clean,todo[j])
                entry=queue.pop(i).result()
                wav=Path(tmp)/'clean.wav'
                wav.write_bytes(entry.pop('audio'))
                result=dict(**entry,**model.recognize(wav),protocol_sha256=digest(p))
                result['word_errors']=word_errors(' '.join(result['reference']),' '.join(result['hypothesis']))['errors']
                result['reference_words']=len(result['reference'])
                saved=ROOT/'clean'/(Path(name).stem+'.json')
                temp=saved.with_suffix('.tmp')
                temp.write_text(json.dumps(result)+'\n');temp.replace(saved)
                rows.append(result)
                if len(rows)%10==0:
                    print('Clean sources scored',len(rows),flush=True)
        if len(rows)!=len(clean):
            raise ValueError('Partial clean-source cohort')
        rows.sort(key=lambda x:x['path'])
        write_jsonl(ROOT/'clean_sources.jsonl',rows)
        total=sum(x['word_errors'] for x in rows)
        words=sum(x['reference_words'] for x in rows)
        summary=dict(targets=len(rows),sessions=len({r['session'] for r in rows}),errors=total,words=words,WER=total/words,
                     teidan_demo_streams=len(selected),teidan_WER=None,extraction_WER=None,
                     scope='Full test clean-target downstream control. The separate 97-second author TEIDAN excerpt has no matching text in its release.',
                     model_sha256=model.weight_sha256,protocol_sha256=digest(p))
        (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
