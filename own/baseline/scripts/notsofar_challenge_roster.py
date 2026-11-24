"""Match every original CHiME-8 MC evaluation input against the local expanded release."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import requests
from urllib.parse import unquote
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from evaluation.io import digest,read_jsonl
from scripts.serial_experiments import save

OUT=Path('results/metrics/notsofar_challenge_devices')
REV='ba8fd0f034ce185fe4d24f47e53b4b8194795f07'
PREFIX='benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG'
API='https://huggingface.co/api/datasets/microsoft/NOTSOFAR/tree/'+REV+'/'+PREFIX
BASE='https://huggingface.co/datasets/microsoft/NOTSOFAR/resolve/'+REV+'/'+PREFIX
MANIFEST=Path('results/manifests/sessions.jsonl')

def git_blob(blob):
    return hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()

def main(output=OUT):
    output.mkdir(exist_ok=True, parents=True)
    client=requests.Session()
    client.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
    url=API+'?recursive=true&limit=1000'
    files=defaultdict(dict)
    while url:
        if unquote(url.split('?',1)[0])!=API:
            raise ValueError('Unexpected pagination origin')
        r=client.get(url,timeout=40);r.raise_for_status()
        for e in r.json():
            if e['type']!='file':continue
            rel=PurePosixPath(e['path']).relative_to(PREFIX)
            sid=rel.parts[0];key=str(PurePosixPath(*rel.parts[1:]))
            if key in files[sid]:raise ValueError('Duplicate publisher path')
            files[sid][key]=e
        url=r.links.get('next',{}).get('url')
    all_sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']=='test'}
    if len(files)!=80 or not files.keys()<=all_sessions.keys():raise ValueError('Unexpected challenge meeting roster')
    evidence=[]
    for sid,members in sorted(files.items()):
        s=all_sessions[sid]
        records={z['recording']:z for z in s['recordings']}
        folder=Path(s['utterances'][0]['annotation_source']).parent
        local_devices=json.loads((folder/'devices.json').read_text())
        # Official device definitions narrow the full-release roster. The two manifests intentionally differ.
        small=client.get(f'{BASE}/{sid}/devices.json',timeout=30);small.raise_for_status()
        if git_blob(small.content)!=members['devices.json']['oid']:raise ValueError('Publisher device manifest changed')
        devices=[d for d in small.json() if d['is_mc'] and not d['is_close_talk']]
        if len(devices)!=2 or not all(d in local_devices for d in devices):raise ValueError('Physical devices differ')
        tr='gt_transcription.json'
        if git_blob((folder/tr).read_bytes())!=members[tr]['oid']:
            raise ValueError('Local reference transcript differs for '+sid)
        for d in devices:
            names=[PurePosixPath(k) for k in d['wav_file_names'].split(',')]
            name=names[0].parts[0]
            rec=records[name]
            if len(names)!=7 or [str(folder/k) for k in names]!=rec['audio_paths']:
                raise ValueError('Different original channel order')
            hashes=[members[str(k)]['lfs']['oid'] for k in names]
            if any(digest(p)!=expected for p,expected in zip(rec['audio_paths'],hashes)):
                raise ValueError('Changed original multichannel waveform for '+sid+'/'+name)
            evidence.append(dict(session=sid,recording=name,frames=rec['frames'],sample_rate=rec['sample_rate'],
                channels=list(map(str,names)),input_sha256=hashes,original_devices_oid=members['devices.json']['oid'],
                original_reference_oid=members[tr]['oid'],local_reference_sha256=s['annotation_sha256']))
        print(sid,len(evidence),flush=True)
    save(output/'roster.json',evidence)
    save(output/'roster_complete.json',dict(meetings=len(files),recordings=len(evidence),channels_verified=7*len(evidence),
        roster_sha256=digest(output/'roster.json'),manifest_sha256=digest(MANIFEST),revision=REV,tree_url=API,
        source_sha256=digest(__file__),scope='CHiME-8 Task 2 original multichannel evaluation input identity. Every WAV SHA256 and every original reference Git blob verified; devices.json matched per ordered multichannel device.'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    main(parser.parse_args().output)
