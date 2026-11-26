"""Validate native Dixtral ASR group outputs and aggregate the full Table 3 split."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import yaml

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
datasets = {'lsmix-1':'LibriSpeechMix 1 speaker','nsf':'NOTSOFAR-1 Small-SDM','ami-sdm':'AMI SDM',
            'lsmix-2':'LibriSpeechMix 2 speakers','lsmix-3':'LibriSpeechMix 3 speakers','mixer6':'Mixer 6 CH4'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def roster(path):
    with gzip.open(path, 'rt') as stream:
        return list(map(json.loads, stream))


def native_batches(cuts, maximum_cuts):
    """Keep the release cut order and every two-speaker evaluation batch intact."""
    groups=[]
    start=examples=0
    for index,cut in enumerate(cuts,1):
        tracks=[t['cut'] for t in cut['tracks']] if cut['type']=='MixedCut' else [cut]
        speakers={s['speaker'] for track in tracks for s in track.get('supervisions',[])}
        if not speakers:
            raise ValueError(f"No target speakers in {cut['id']}")
        examples+=len(speakers)
        if index-start>=maximum_cuts and examples%2==0:
            groups.append((start,index))
            start=index
    if start<len(cuts):
        groups.append((start,len(cuts)))
    return groups


def native_group(folder, cuts, revision, env_name):
    runtime = json.loads((folder/'runtime.json').read_bytes())
    assert runtime['python']==str(root/'env'/env_name/'bin/python') and runtime['checkpoint']==revision
    assert runtime['code']==json.loads((base/'locks/sources.json').read_bytes())['dixtral']['commit']
    assert runtime['device']=='cuda' and runtime['source_modified'] is False
    log=(folder/'decode.log').read_text(errors='replace')
    assert 'All model checkpoint weights were used when initializing DixtralForConditionalGeneration.' in log
    assert 'All the weights of DixtralForConditionalGeneration were initialized from the model checkpoint' in log
    conf=yaml.safe_load((folder/'hydra/.hydra/config.yaml').read_bytes())
    training=conf['training']
    assert training['decode_only'] and training['generation_num_beams']==1 and training['generation_max_length']==4000
    assert training['bf16_full_eval'] and training['per_device_eval_batch_size']==2 and training['eval_metrics_list']==['cp_wer']
    assert conf['model']['reinit_from']=='BUT-FIT/Dixtral_QA' and conf['model']['skip_reinit']
    assert conf['decoding']['decoding_ctc_weight']==0 and conf['data']['eval_text_norm']=='whisper_nsf'
    subset=folder/'reference.jsonl.gz'
    assert conf['data']['eval_cutsets']==[str(subset)] and not conf['data'].get('use_diar')
    assert roster(subset)==cuts and runtime['inputs']==sha(subset)
    uid={c['recording']['id'] if c['type']=='MonoCut' else c['id'] for c in cuts}
    assert len(uid)==len(cuts)
    score, = list((folder/'decode').rglob('all_session_wer.csv'))
    with score.open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==len(uid) and {r['session_id'] for r in rows}==uid
    metrics=['cp_errors','cp_length','cp_insertions','cp_deletions','cp_substitutions']
    total=dict.fromkeys(metrics,0)
    hashes={}
    for row in rows:
        name=row['session_id']
        assert int(row['cp_errors'])==sum(int(row[k]) for k in metrics[2:])
        for k in metrics:
            total[k]+=int(row[k])
        paths=[score.parent/'wer'/name/f for f in ['ref.json','tcp_wer_hyp.json']]
        for path in paths:
            segs=json.loads(path.read_bytes())
            assert all(s['session_id']==name for s in segs)
        hashes[name]=[sha(p) for p in paths]
    assert total['cp_length']>0
    return dict(native_csv_sha256=sha(score),recordings=len(rows),counts=total,transcript_sha256=hashes)


def read_full(key, independent=False):
    folder=root/'outputs'/('dixtral-asr-'+key+('-independent' if independent else '-primary'))
    score=folder/'score.json'
    if not score.exists():
        return None
    protocol=json.loads((base/'evidence/inputs/dixtral-asr-protocol.json').read_bytes())
    spec=protocol['table_3'][datasets[key]]
    source=root/'data/manifests'/spec['manifest']
    result=json.loads(score.read_bytes())
    assert result['manifest_sha256']==spec['cutset_sha256']==sha(source)
    cuts=roster(source)
    assert [(e['start'],e['stop']) for e in result['groups']]==native_batches(cuts,32 if key.startswith('lsmix') else 1)
    seen=set()
    errors=length=0
    for entry in result['groups']:
        folder_name=folder/entry['attempt']
        group=cuts[entry['start']:entry['stop']]
        fresh=native_group(folder_name,group,protocol['checkpoint_revision'], 'dixtral-independent' if independent else 'dixtral-gpu')
        assert fresh==json.loads((folder_name/'completed.json').read_bytes())
        assert fresh['recordings']==len(group) and not seen.intersection(c['id'] for c in group)
        seen.update(c['id'] for c in group)
        errors+=fresh['counts']['cp_errors']
        length+=fresh['counts']['cp_length']
    assert len(seen)==len(cuts)==result['cuts']==spec['cuts']
    assert (errors,length)==(result['cp_errors'],result['cp_length'])
    assert result['cpWER_percent']==100*errors/length
    return result
