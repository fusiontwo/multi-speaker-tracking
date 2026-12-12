"""Match the model-card and paper revisions and test the historical tokenizer on actual Movies inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import requests
from tokenizers import Tokenizer
from transformers import AutoProcessor

from verify_moss_movie_prompt_tokens import serving_helpers


base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
docs=root/'docs'
evidence=base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def id_hash(ids):
    return digest(np.asarray(ids,dtype='<i8').tobytes())


def movie_table(pdf):
    text=subprocess.check_output(['pdftotext','-layout',pdf,'-'],text=True)
    lines=text.splitlines()
    i,= [i for i,line in enumerate(lines) if re.search(r'^\s*Movies\s+cpCER',line)]
    assert 'CER' in lines[i-1] and 'Δcp' in lines[i+1]
    return dict(zip(('CER','cpCER','delta_cp'),[float(line.split()[-1]) for line in lines[i-1:i+2]]))


def acquire():
    owner='OpenMOSS-Team/MOSS-Transcribe-Diarize'
    hub='https://huggingface.co/api/models/'+owner
    fixed=['0844c4adb24300bc7c6cd91e379bc790f939f2d6','6fd616513b960e4aa32d2b08e7d0c4f34849fe40',
           '6ed90e43711363f5bb5a9569e459b36bd32a5309','10304d926740cf5a5cee05a268086e3265197910']
    def fetch(url,path):
        if not path.exists():
            response=requests.get(url,timeout=100)
            response.raise_for_status()
            path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_suffix(path.suffix+'.pending')
            temp.write_bytes(response.content)
            temp.replace(path)
    fetch(hub+'/commits/main',docs/'moss-full-hub-commits.json')
    for revision in fixed:
        p=docs/('moss-hub-history-'+revision[:7]+'.json')
        fetch(hub+'/revision/'+revision+'?blobs=true',p)
        assert read(p)['sha']==revision
    fetch('https://huggingface.co/'+owner+'/resolve/'+fixed[0]+'/tokenizer.json',
          docs/'moss-historical-tokenizer-0844c4a/tokenizer.json')
    fetch('https://api.github.com/repos/sgl-project/sglang-omni/issues/975',docs/'sglang-moss-975.json')
    for v in [5,6]:
        fetch('https://arxiv.org/pdf/2601.01554v'+str(v),docs/('moss-v'+str(v)+'.pdf'))


def main():
    revision_ids=['0844c4a','6fd6165','6ed90e4','10304d9']
    commits={c['id']:c for c in read(docs/'moss-full-hub-commits.json')}
    filename='model-00000-of-00001.safetensors'
    releases={}
    for prefix in revision_ids:
        response=docs/('moss-hub-history-'+prefix+'.json')
        d=read(response)
        files={x['rfilename']:x for x in d['siblings']}
        commit=commits[d['sha']]
        releases[prefix]=dict(revision=d['sha'],date=commit['date'],title=commit['title'],
                              hub_response_sha256=sha(response),weight_sha256=files[filename]['lfs']['sha256'],
                              tokenizer_sha256=files['tokenizer.json']['lfs']['sha256'])
    assert releases['6ed90e4']['weight_sha256']==releases['10304d9']['weight_sha256']==sha(root/'models/moss'/filename)
    assert releases['0844c4a']['weight_sha256']==releases['6fd6165']['weight_sha256']!=releases['6ed90e4']['weight_sha256']
    papers={}
    for v, path in [(5,docs/'moss-v5.pdf'),(6,docs/'moss-v6.pdf'),(7,docs/'moss.pdf')]:
        papers[v]=dict(pdf_sha256=sha(path),movies=movie_table(path),url=f'https://arxiv.org/pdf/2601.01554v{v}')
    assert papers[6]['movies']==papers[7]['movies']!=papers[5]['movies']
    old=docs/'moss-historical-tokenizer-0844c4a/tokenizer.json'
    current=root/'models/moss/tokenizer.json'
    assert sha(old)==releases['0844c4a']['tokenizer_sha256'] and sha(current)==releases['10304d9']['tokenizer_sha256']
    historical,latest=(Tokenizer.from_file(str(p)) for p in (old,current))
    helpers,_,_=serving_helpers()
    processor=AutoProcessor.from_pretrained(current.parent,trust_remote_code=True,local_files_only=True)
    prompt=helpers['render_prompt'](processor,read(base/'locks/moss-paper-prompts.json')['prompts']['movies'])
    a,b=prompt.split(processor.audio_token)
    def prompt_parts(tokenizer):
        return tokenizer.encode(a,add_special_tokens=False).ids,tokenizer.encode(b,add_special_tokens=False).ids
    previous,now=prompt_parts(historical),prompt_parts(latest)
    inputs=read(evidence/'moss-native-request-input-movies.json')
    rows={}
    for uid,r in inputs['rows'].items():
        span=processor._audio_span_ids(sum(r['lengths']))
        sequences=[[ *prefix, *span, *suffix] for prefix,suffix in (previous,now)]
        assert id_hash(sequences[1])==r['logical_ids_sha256']
        rows[uid]=dict(old_sequence_sha256=id_hash(sequences[0]),current_sequence_sha256=r['logical_ids_sha256'],
                       identical=sequences[0]==sequences[1])
    original_issue=read(docs/'sglang-moss-975.json')
    assert original_issue['number']==975 and 'val_000280' in original_issue['body']
    observations={}
    for uid in ['val_000145','val_000280']:
        data=[]
        for path in [root/'outputs'/d/(uid+'.json') for d in ['moss-movies-paper','moss-movies-independent']]:
            result=read(path)
            assert result['input_sha256']==inputs['rows'][uid]['raw_sha256']
            data.append(dict(generated_tokens=result['generation']['generated_tokens'],text_sha256=digest(result['raw_text'].encode()),
                             evidence_sha256=sha(path),prompt_sha256=result['generation']['prompt_sha256']))
        assert data[0]['text_sha256']==data[1]['text_sha256']
        observations[uid]=data
    report=dict(releases=releases,papers=papers,hub_history_sha256=sha(docs/'moss-full-hub-commits.json'),
                same_logical_input_sequences=sum(r['identical'] for r in rows.values()),
                inputs_with_different_ids=[k for k,r in rows.items() if not r['identical']],rows=rows,
                historical_serving_issue=dict(url=original_issue['html_url'],reported=original_issue['created_at'],
                                              public_issue_sha256=sha(docs/'sglang-moss-975.json'),clip='val_000280'),
                actual_paper_prompt_outputs=observations,
                scope='The July 8 weight matches the frozen checkpoint exactly. The historical serving report and our HF decodes use different prompts and releases. The old-weight tokenizer comparison holds the audio token expansion fixed.')
    (evidence/'moss-movies-publication-versions.json').write_text(json.dumps(report,indent=2)+'\n')
    print(papers,report['same_logical_input_sequences'],len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquire',action='store_true')
    if parser.parse_args().acquire:
        acquire()
    main()
