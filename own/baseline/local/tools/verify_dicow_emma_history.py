"""Trace the public EMMA evaluation assets through the paper submission date and AMI roster correction."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import requests

from dicow_runs import base, root


def read(path):
    return json.loads(path.read_bytes())


def get(url):
    for attempt in range(3):
        response=requests.get(url,timeout=30)
        if response.status_code not in (429,502,503,504) or attempt==2:
            response.raise_for_status()
            return response
        time.sleep(1+attempt)


def git_blob(blob):
    return hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()


def main():
    release=read(base/'locks/dicow-emma-scorer.json')
    repo=release['repo']
    api='https://huggingface.co/api/spaces/'+repo
    host='https://huggingface.co/spaces/'+repo
    history=get(api+'/commits/'+release['commit']).json()
    assert history[0]['id']==release['commit']
    paper,=[r for r in read(base/'evidence/paper-versions.json') if r['model']=='dicow']
    when=datetime.fromisoformat(paper['compared_paper_submission'])
    eligible=[r for r in history if datetime.fromisoformat(r['date'].replace('Z','+00:00'))<=when]
    dated=max(eligible,key=lambda r:r['date'])['id']
    def tree(entry):
        rev=entry['id']
        obj=get(api+'/revision/'+rev+'?blobs=true').json()
        assert obj['sha']==rev
        return rev,{f['rfilename']:f for f in obj['siblings']}
    with ThreadPoolExecutor(max_workers=3) as pool:
        trees=dict(pool.map(tree,history))
    latest=trees[release['commit']]
    paper_tree=trees[dated]
    locked={r['path']:r['sha256'] for r in release['files']}
    locked.update({r['path']:r['sha256'] for r in read(base/'locks/dicow-emma-reference.json')['files']})
    score_paths=['leaderboard_server.py','utils.py','tasks_metadata.json','requirements.txt',
                 *sorted(p for p in latest if p.startswith('txt_norm/')),
                 *sorted(p for p in latest if p.startswith('references/') and Path(p).name in ('ami-sdm.json','ami-ihm-mix.json'))]
    checks={}
    for name in score_paths:
        disk=root/'docs/emma-scorer'/name
        if not disk.is_file():
            disk=root/'docs/emma'/Path(name).name
        data=disk.read_bytes()
        assert hashlib.sha256(data).hexdigest()==locked[name] and git_blob(data)==latest[name]['blobId']
        old=paper_tree[name]['blobId']
        changed=old!=latest[name]['blobId']
        prior=get(host+'/resolve/'+dated+'/'+name).content if changed else data
        assert git_blob(prior)==old
        record=dict(paper_blob=old,release_blob=latest[name]['blobId'],same_bytes=not changed,
                    paper_sha256=hashlib.sha256(prior).hexdigest(),release_sha256=locked[name])
        if changed and name=='requirements.txt':
            record.update(paper_requirements=prior.decode().splitlines(),release_requirements=data.decode().splitlines())
        checks[name]=record
    correction,=[r for r in history if 'full-corpus -> full-corpus-asr' in r['title']]
    index=history.index(correction)
    revisions=[history[index+1]['id'],correction['id'],dated]
    ref='references/single_channel_gt_diar/ami-sdm.json'
    rosters={}
    for rev in revisions:
        content=get(host+'/resolve/'+rev+'/'+ref).content
        assert git_blob(content)==trees[rev][ref]['blobId']
        segments=json.loads(content)
        rosters[rev]=dict(sha256=hashlib.sha256(content).hexdigest(),segments=len(segments),
                          recordings=sorted({s['session_id'] for s in segments}))
    histories=[]
    possible=set()
    for entry in history:
        files=trees[entry['id']]
        names=sorted(p for p in files if p.startswith(('submissions/','results/')) or p.endswith(('_hyp.json','_results.json')))
        possible.update(names)
        histories.append(dict(commit=entry['id'],date=entry['date'],title=entry['title'],
                              file_count=len(files),paths_sha256=hashlib.sha256('\n'.join(sorted(files)).encode()).hexdigest(),
                              candidate_submissions=names))
    latest_results=read(base/'evidence/inputs/dicow-published-targets.json')
    assert latest_results['leaderboard_revision']==release['commit']
    result=dict(space=host,paper=paper['paper_url'],submission_time=when.isoformat(),as_of_commit=dated,
                pinned_commit=release['commit'],checks=checks,ami_roster_history=rosters,history=histories,
                public_submission_paths=sorted(possible),public_board={k:v['model_ids'] for k,v in latest_results['public_tables'].items()},
                scope='Public versioned files and advertised score table. Submission attachments in private or runtime storage were not accessed. Public commit timing does not establish the authors’ installed package versions.')
    out=base/'evidence/inputs/dicow-emma-publication-history.json'
    pending=out.with_suffix('.pending')
    pending.write_text(json.dumps(result,indent=2)+'\n')
    pending.replace(out)
    print(dated,len(history),[n for n,v in checks.items() if not v['same_bytes']],[(r[:10],len(x['recordings'])) for r,x in rosters.items()],sorted(possible))


if __name__=='__main__':
    main()
