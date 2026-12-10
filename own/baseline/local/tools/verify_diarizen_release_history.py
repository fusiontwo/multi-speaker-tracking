"""Bind both sets of Table VIII scores to the actual weights and PLDA files at each Hub revision."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

from verify_community_checkpoint_history import get, git_blob, sha

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
ASSETS = ('pytorch_model.bin', 'config.toml', 'plda/plda.npz', 'plda/xvec_transform.npz')
DATASETS = ('AMI', 'AISHELL-4', 'AliMeeting', 'NOTSOFAR-1', 'MSDWild', 'DIHARD3', 'RAMC', 'VoxConverse')


def read_rows(raw):
    scores = {}
    for line in raw.decode().splitlines():
        fields = [s.strip().strip('*') for s in line.strip().strip('|').split('|')]
        if len(fields) in (2, 3) and fields[0] in DATASETS and re.fullmatch(r'\d+(\.\d+)?', fields[-1]):
            scores[fields[0]] = float(fields[-1])
    return scores


def revisions(key, pin):
    repo = 'https://huggingface.co/'+pin['id']
    api = 'https://huggingface.co/api/models/'+pin['id']
    cache = ROOT/'docs'/('history-'+key+'-checkpoints')
    cache.mkdir(exist_ok=True)
    commits = json.loads(get(api+'/commits/'+pin['revision'], cache/'commits.json', {}))
    assert commits[0]['id']==pin['revision']

    def check(commit):
        rev = commit['id']
        tree = get(api+'/tree/'+rev+'?recursive=true&limit=100', cache/(rev+'.tree.json'), {})
        files = {e['path']:e for e in json.loads(tree) if e['type']=='file'}
        card = b''
        if 'README.md' in files:
            card = get(repo+'/resolve/'+rev+'/README.md', cache/(rev+'.md'), {})
            assert git_blob(card)==files['README.md']['oid']
        assets = {p:files[p].get('lfs',{}).get('oid',files[p]['oid']) for p in ASSETS if p in files}
        return dict(revision=rev, date=commit['date'], title=commit['title'], tree_url=repo+'/tree/'+rev,
                    tree_sha256=sha(tree), card_sha256=sha(card) if card else None, assets=assets, scores=read_rows(card),
                    evaluation_files=[p for p in files if p.endswith(('.wav','.flac','.rttm','.uem','.scp'))])

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(check, commits))
    current = rows[0]
    assert len(current['scores'])==8 and set(current['assets'])==set(ASSETS)
    for p, oid in current['assets'].items():
        raw = (ROOT/'models'/key/p).read_bytes()
        actual = sha(raw) if len(oid)==64 else git_blob(raw)
        assert actual==oid==pin['files'][p].get('sha256',pin['files'][p]['blob'])
    return rows


def main():
    pins = json.loads((BASE/'locks/hub.json').read_bytes())
    history = {k:revisions(k,pins[k]) for k in ('diarizen','diarizen-v2')}
    for key, rows in history.items():
        for row in rows:
            row['matches_locked_assets'] = [k for k,v in history.items() if row['assets']==v[0]['assets']]
            row['matches_locked_scores'] = [k for k,v in history.items() if row['scores']==v[0]['scores']]
        assert rows[0]['matches_locked_assets']==rows[0]['matches_locked_scores']==[key]
    first = {}
    for key in history:
        matches = [r for rows in history.values() for r in rows
                   if r['matches_locked_assets']==r['matches_locked_scores']==[key]]
        first[key] = min(matches,key=lambda r:r['date'])['tree_url']
    history_repo = ROOT/'src/diarizen-history.git'
    sox_commit = subprocess.check_output(['git','-C',history_repo,'log','--all','--format=%H','-Ssox in.wav','--','README.md'],
                                        text=True).strip()
    note = subprocess.check_output(['git','-C',history_repo,'show',sox_commit+':README.md'])
    line, = [l for l in note.decode().splitlines() if 'sox in.wav -c 1 out.wav' in l]
    report = dict(first_matching_weight_config_plda_and_scorecard=first, commits=history,
                  first_sox_documentation=dict(commit=sox_commit, readme_sha256=sha(note), text=line,
                    url='https://github.com/BUTSpeechFIT/DiariZen/blob/'+sox_commit+'/README.md'))
    (BASE/'evidence/inputs/diarizen-checkpoint-publication-history.json').write_text(json.dumps(report,indent=2)+'\n')
    print(first, {k:len(rows) for k,rows in history.items()})
    for key,rows in history.items():
        for row in rows:
            if row['matches_locked_assets']!=row['matches_locked_scores']:
                print(key,row['revision'][:9],row['matches_locked_assets'],row['matches_locked_scores'])


if __name__=='__main__':
    main()
