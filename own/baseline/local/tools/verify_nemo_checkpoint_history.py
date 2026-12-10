"""Compare the public NeMo archives and bind each published score table to its model revision."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
from tempfile import NamedTemporaryFile

import requests
import torch
import yaml

base = Path(__file__).resolve().parents[1]
assets = (base/'.artifacts').resolve()
hub = 'https://huggingface.co'
repo = 'nvidia/Nemotron-3-Diarization'
archive_name = 'Nemotron-3-Diarization.nemo'
documents = assets/'docs/nemo-weights-history'


def read_or_fetch(url, path):
    if not path.exists():
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        assert 'next' not in response.links, 'Unexamined page in '+url
        path.write_bytes(response.content)
    return path.read_bytes()


def card_scores(raw):
    rows = {}
    dataset = ''
    metrics = []
    for line in raw.decode().splitlines():
        if line.startswith('#### '):
            dataset = line[5:].strip()
            metrics = []
        elif line.startswith('|'):
            cols = [s.strip().replace('**','') for s in line.strip('|').split('|')]
            if cols[0]=='Model':
                metrics = []
                if cols[1]=='Latency' and cols[2].startswith('DER'):
                    for heading in cols[2:]:
                        group = re.search(r'\(([\d–-]+) spk\)',heading)
                        if group:
                            assert heading.startswith('DER')
                            speakers = re.sub(r'[–-]','_',group[1])
                            metrics.append(f'DER_{speakers}_spk_percent')
                        else:
                            metrics.append({'DER':'DER_percent','SCA':'SCA_percent','MAE':'speaker_count_MAE'}[heading.split()[0]])
            elif metrics and cols[0]=='`Nemotron-3-Diarization`' and cols[1].endswith(' s'):
                key = (dataset, cols[1].removesuffix(' s'))
                assert key not in rows
                rows[key] = dict(zip(metrics,map(float,cols[2:]),strict=True))
    return rows


def fetch_archive(url, path, digest, size):
    if not path.is_file():
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            try:
                with requests.get(url, stream=True, timeout=(15,60)) as response:
                    response.raise_for_status()
                    check = hashlib.sha256()
                    for chunk in response.iter_content(1<<20):
                        out.write(chunk)
                        check.update(chunk)
                assert out.tell()==size and check.hexdigest()==digest
                out.flush()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    with path.open('rb') as f:
        assert path.stat().st_size==size and hashlib.file_digest(f,'sha256').hexdigest()==digest


def inspect_archive(path):
    with tarfile.open(path) as source:
        members = {Path(m.name).name:m for m in source if m.isfile()}
        assert set(members)=={'model_config.yaml','model_weights.ckpt'}
        cfg = source.extractfile(members['model_config.yaml']).read()
        stream = io.BytesIO(source.extractfile(members['model_weights.ckpt']).read())
    weights_digest = hashlib.sha256(stream.getbuffer()).hexdigest()
    state = torch.load(stream, map_location='cpu', weights_only=True)
    tensors = {}
    for name,value in state.items():
        buf = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        tensors[name] = dict(shape=list(value.shape),dtype=str(value.dtype),
                             sha256=hashlib.sha256(buf).hexdigest())
    return dict(config_sha256=hashlib.sha256(cfg).hexdigest(),parsed_configuration=yaml.safe_load(cfg),
                weights_member_sha256=weights_digest,tensors=tensors)


def main(cache):
    documents.mkdir(parents=True,exist_ok=True)
    cache.mkdir(parents=True,exist_ok=True)
    locked = json.loads((base/'locks/hub.json').read_bytes())['nemotron']
    active = locked['files'][archive_name]['sha256']
    api = f'{hub}/api/models/{repo}'
    raw = read_or_fetch(f"{api}/commits/{locked['revision']}", documents/'commits.json')
    history = json.loads(raw)
    assert history[0]['id']==locked['revision'] and history[-1]['title']=='initial commit'
    official = {}
    with (base/'master_evaluation.csv').open() as f:
        for row in csv.DictReader(f):
            if row['model']=='nemotron':
                key = (row['dataset'],row['evaluation_condition'].split()[0])
                official.setdefault(key,{})[row['metric']] = float(row['published_score'])
    assert len(official)==32
    tables = []
    archives = {}
    revisions = []
    for item in reversed(history):
        rev = item['id']
        tree = json.loads(read_or_fetch(f'{api}/tree/{rev}',documents/(rev+'.json')))
        by_name = {q['path']:q for q in tree}
        names = {}
        for name,q in by_name.items():
            if name.startswith(archive_name):
                digest = q['lfs']['oid']
                link = f'{hub}/{repo}/resolve/{rev}/{name}'
                archives.setdefault(digest,dict(first_revision=rev,first_url=link,bytes=q['size']))
                names[name] = digest
        card = by_name.get('README.md')
        count = 0
        matches = False
        metric_count = 0
        deltas = {}
        if card:
            oid = card['oid']
            content = read_or_fetch(f'{hub}/{repo}/raw/{rev}/README.md',documents/(oid+'.readme'))
            assert hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()==oid
            scores = card_scores(content)
            count = len(scores)
            metric_count = sum(map(len,scores.values()))
            if scores:
                for key in sorted(scores.keys() | official.keys()):
                    actual, target = scores.get(key,{}), official.get(key,{})
                    differences = {k:[actual.get(k),target.get(k)] for k in sorted(target.keys()|actual.keys())
                                   if actual.get(k)!=target.get(k)}
                    if differences:
                        deltas[' '.join(key)] = differences
                matches = not deltas
                tables.append((rev,names[archive_name],matches))
        revisions.append(dict(revision=rev,date=item['date'],score_conditions=count,score_metrics=metric_count,
                              matches_locked_scores=matches,differences_from_locked_table=deltas,archives=names,
                              readme_blob=card['oid'] if card else None))
    assert tables[-1]==(locked['revision'],active,True)
    frozen = {}
    for digest,entry in archives.items():
        path = assets/'models/nemotron'/archive_name if digest==active else cache/(digest+'.nemo')
        fetch_archive(entry['first_url'],path,digest,entry['bytes'])
        inspected = inspect_archive(path)
        frozen[digest] = inspected.pop('tensors')
        entry.update(inspected,tensors=len(frozen[digest]))
    for digest,entry in archives.items():
        keys = sorted(frozen[active].keys() | frozen[digest].keys())
        changes = {k:[frozen[active].get(k),frozen[digest].get(k)] for k in keys
                   if frozen[active].get(k)!=frozen[digest].get(k)}
        entry['different_tensors_from_locked'] = changes
        serial = json.dumps(frozen[digest],sort_keys=True,separators=(',',':')).encode()
        entry['tensor_manifest_sha256'] = hashlib.sha256(serial).hexdigest()
    output = dict(repository=repo,locked_revision=locked['revision'],locked_sha256=active,
                  history_url=f"{api}/commits/{locked['revision']}",history_sha256=hashlib.sha256(raw).hexdigest(),
                  revisions=revisions,archives=archives,first_matching_32_condition_score_card=next(r for r,_,matches in tables if matches),
                  first_scoring_card=tables[0][0],table_bearing_revisions=len(tables),
                  score_bearing_archives=sorted({d for _,d,_ in tables}),locked_table_metrics=sum(map(len,official.values())))
    (base/'evidence/inputs/nemo-weight-publication-history.json').write_text(json.dumps(output,indent=2)+'\n')
    print(len(history),tables[0],{k:len(v['different_tensors_from_locked']) for k,v in archives.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('/dev/shm')/f'nemo-official-archive-audit-{os.getuid()}')
    main(parser.parse_args().cache)
