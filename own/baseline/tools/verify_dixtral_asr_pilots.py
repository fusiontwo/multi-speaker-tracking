"""Trace the Table 3 CPU probes from official source utterances to native and independent word counts."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import meeteval
import yaml

from dixtral_asr_runs import base, root, sha

protocol=json.loads((base/'evidence/inputs/dixtral-asr-protocol.json').read_bytes())
libri=json.loads((base/'evidence/inputs/librispeech-test-clean.json').read_bytes())['files']
report={}
for n in (1,2,3):
    if n==1:
        trial=root/'outputs/dixtral-asr-lsmix1-probe'
        run=trial/'attempt-4'
        log=root/'logs/dixtral-asr-lsmix1-attempt4.log'
        environment='dixtral-gpu'
    else:
        trial=root/'outputs'/f'dixtral-asr-lsmix{n}-cpu-pilot'
        run=trial
        log=root/'logs'/f'dixtral-asr-lsmix{n}-cpu-pilot.log'
        environment='dixtral-independent'
    receipt,=list((run/'decode').rglob('all_session_wer.csv'))
    with receipt.open() as stream:
        row,=csv.DictReader(stream)
    local=trial/'reference.jsonl.gz'
    with gzip.open(local,'rt') as stream:
        cut=json.load(stream)
    spec=protocol['table_3'][f'LibriSpeechMix {n} speaker'+('s' if n>1 else '')]
    source=root/'data/manifests'/spec['manifest']
    assert sha(source)==spec['cutset_sha256']
    with gzip.open(source,'rt') as stream:
        assert min(map(json.loads,stream), key=lambda c:c['id'])==cut
    recordings=[cut['recording']] if n==1 else [t['cut']['recording'] for t in cut['tracks'] if t['cut']['type']!='PaddingCut']
    paths=[Path(a['source']) for r in recordings for a in r['sources']]
    assert len(paths)==n and len(set(paths))==n
    raw={p.name:sha(p) for p in paths}
    assert all(raw[p.name]==libri[str(p.relative_to(root/'data/libri-verified'))] for p in paths)
    uid=cut['recording']['id'] if n==1 else cut['id']
    assert uid==row['session_id']
    folder=receipt.parent/'wer'/uid
    ref=folder/'ref.json'
    hyp=folder/'tcp_wer_hyp.json'
    independent=meeteval.wer.cpwer(ref,hyp)[uid]
    counts={k:int(row['cp_'+k]) for k in ('errors','length','insertions','deletions','substitutions')}
    assert all(getattr(independent,key)==value for key,value in counts.items())
    conf=run/'hydra/.hydra/config.yaml'
    resolved=yaml.safe_load(conf.read_bytes())
    assert resolved['training']['generation_max_length']==4000 and resolved['training']['generation_num_beams']==1
    assert resolved['model']['reinit_from']=='BUT-FIT/Dixtral_QA' and resolved['training']['decode_only']
    assert resolved['data']['eval_cutsets']==[str(local)] and resolved['training']['use_cpu']
    assert resolved['model']['dixtral_base_model']==str(root/'models/dixtral') and resolved['model']['skip_reinit']
    text=log.read_text(errors='replace')
    assert str(root/'env'/environment/'lib') in text and 'All model checkpoint weights were used' in text
    assert 'All the weights of DixtralForConditionalGeneration were initialized from the model checkpoint' in text
    if n>1:
        runtime=json.loads((run/'runtime.json').read_bytes())
        assert runtime['device']=='cpu' and runtime['source_modified'] and runtime['inputs']==sha(local)
    report[str(n)]=dict(cut=cut['id'],sources=raw,counts=counts,cpWER_percent=100*counts['errors']/counts['length'],
                        scorer='native Dixtral plus independent meeteval.wer.cpwer',
                        runtime=environment,device='cpu',hypothesis_sha256=sha(hyp),reference_sha256=sha(ref),
                        native_csv_sha256=sha(receipt),hydra_sha256=sha(conf),log_sha256=sha(log))
before=root/'logs/dixtral-asr-lsmix1-attempt3.log'
assert 'mixed dtype (CPU)' in before.read_text() and 'self.self_attn_layer_norm(hidden_states)' in before.read_text()
out=dict(checkpoint=protocol['checkpoint_revision'],source=protocol['dixtral_commit'],
         cpu_patch_sha256=sha(base/'patches/dixtral-cpu-stno-precision.patch'),before_patch_log_sha256=sha(before),samples=report)
(base/'evidence/inputs/dixtral-asr-pilots.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:v['counts'] for k,v in report.items()})
