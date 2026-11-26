"""Check historical Dixtral source text and NSF-QA release trees for Table 4 judging assets."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess

import requests


base=Path(__file__).resolve().parents[1]
repo=(base/'.artifacts/src/dixtral').resolve()
inputs=base/'evidence/inputs'
data_api='https://huggingface.co/api/datasets/popcornell/NSF-QA'
code_api='https://api.github.com/repos/BUTSpeechFIT/Dixtral'


def get(url):
    result=requests.get(url,timeout=90)
    result.raise_for_status()
    return result.json()


def git(*args):
    return subprocess.check_output(['git','-C',repo,*args],text=True).strip()


def digest_list(values):
    return hashlib.sha256(('\n'.join(sorted(values))+'\n').encode()).hexdigest()


def tree(revision):
    files=get(data_api+'/revision/'+revision)['siblings']
    paths=sorted(r['rfilename'] for r in files)
    return dict(revision=revision,files=len(paths),tree_paths_sha256=digest_list(paths),
                scripts=[p for p in paths if Path(p).suffix.lower() in ('.py','.sh','.ipynb','.md','.yaml','.yml','.toml')],
                judge_named_paths=[p for p in paths if re.search(r'judg|gemini|rubric|grader',p,re.I)])


def main():
    earlier=json.loads((inputs/'dixtral-judge-assets.json').read_bytes())
    head=git('rev-parse','HEAD')
    assert head==json.loads((base/'locks/sources.json').read_bytes())['dixtral']['commit']
    assert git('rev-parse','--is-shallow-repository')=='false'
    history=git('rev-list',head).splitlines()
    blobs={}
    for commit in history:
        for line in git('ls-tree','-r',commit).splitlines():
            meta,path=line.split('\t',1)
            if Path(path).suffix.lower() in ('.py','.sh','.md','.yaml','.yml','.txt','.json','.toml','.ipynb'):
                blobs.setdefault(meta.split()[2],set()).add(path)
    # Batch blob hydration in partial checkouts, then use Git's length-delimited reader.
    missing=subprocess.check_output(['git','-C',repo,'rev-list','--objects','--all','--missing=print'],text=True)
    needed=[line[1:] for line in missing.splitlines() if line.startswith('?') and line[1:] in blobs]
    if needed:
        subprocess.run(['git','-C',repo,'fetch','--quiet','--no-tags','--no-write-fetch-head','--stdin','origin'],
                       input='\n'.join(needed)+'\n',text=True,check=True)
    response=subprocess.check_output(['git','-C',repo,'cat-file','--batch'],input=''.join(b+'\n' for b in blobs).encode())
    probes=re.compile(rb'gemini|google\.generativeai|genai[.]Client|LLM.{0,8}judge|judg.{0,12}prompt|grad.{0,10}answer|correct.{0,4}incorrect|semantic.{0,8}equival|evaluation.{0,6}rubric',re.I)
    offset=0
    hits=[]
    for oid,paths in blobs.items():
        end=response.index(b'\n',offset)
        identity,kind,n=response[offset:end].split()
        assert identity.decode()==oid and kind==b'blob'
        blob=response[end+1:end+1+int(n)]
        assert hashlib.sha1(b'blob '+n+b'\0'+blob).hexdigest()==oid
        matches=sorted({m.group().decode(errors='replace') for m in probes.finditer(blob)})
        if matches:
            hits.append(dict(blob=oid,paths=sorted(paths),matched_terms=matches))
        offset=end+int(n)+2
    assert offset==len(response)
    revisions=get(data_api+'/commits/'+earlier['head'])
    with ThreadPoolExecutor(4) as pool:
        distributions=list(pool.map(tree,[r['id'] for r in revisions]))
    discussions=get(data_api+'/discussions')['discussions']
    result=dict(code_repository='https://github.com/BUTSpeechFIT/Dixtral',code_head=head,reachable_commits=history,
                unique_text_blobs_scanned=len(blobs),blobs_sha256=digest_list(blobs),matched_blobs=hits,
                github_releases=[i['html_url'] for i in get(code_api+'/releases?per_page=100')],
                github_issues=[i['html_url'] for i in get(code_api+'/issues?state=all&per_page=100')],
                dataset='https://huggingface.co/datasets/popcornell/NSF-QA',dataset_revisions=distributions,
                dataset_discussions=[dict(num=i['num'],title=i['title']) for i in discussions],
                required='Gemini 2.5 Flash judge instructions, exact model snapshot, generation settings and binary-answer parsing for Table 4.',
                scope='Source text search and dataset filenames. Does not establish that the judge was never shared elsewhere.')
    (inputs/'dixtral-judge-release-history.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(len(history),len(blobs),len(hits),[(r['files'],r['scripts'],r['judge_named_paths']) for r in distributions])


if __name__=='__main__':
    main()
