import argparse,json
from pathlib import Path
from .io import read_jsonl,write_jsonl,digest
from .metrics import diarization
from .records import attach_prediction

def validate_prediction_provenance(pred):
    if pred.get('status')!='completed':raise ValueError('Only completed real inference runs may be scored')
    if not pred.get('run_id'):raise ValueError('Run provenance required')
    if pred.get('model_kind')=='statistical_without_checkpoint':
        code_hash=pred.get('algorithm_sha256','')
        if len(code_hash)!=64 or any(c not in '0123456789abcdef' for c in code_hash):
            raise ValueError('Statistical algorithms require an explicit SHA256 of executed code')
        if pred.get('checkpoint_sha256') is not None:raise ValueError('Do not invent a statistical-model checkpoint')
    elif not pred.get('checkpoint_sha256'):
        raise ValueError('Checkpoint provenance required for learned predictions')

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',default='results/manifests/sessions.jsonl');p.add_argument('--predictions',required=True);p.add_argument('--protocol',default='configs/evaluation.json');p.add_argument('--output',required=True);a=p.parse_args()
    cfg=json.loads(Path(a.protocol).read_text());sessions={(s['dataset'],s['session']):s for s in read_jsonl(a.manifest)};out=[];records=[];seen=set()
    for pred in read_jsonl(a.predictions):
        key=(pred['dataset'],pred['session'],pred['recording'],pred['baseline'])
        if key in seen:raise ValueError(f'duplicate prediction {key}')
        seen.add(key);s=sessions[key[:2]]
        validate_prediction_provenance(pred)
        if s['split']=='train':raise ValueError('Training split cannot be reported as evaluation')
        if not s['utterances']:raise ValueError('Missing ground truth')
        if pred['recording'] not in {r['recording'] for r in s['recordings']}:raise ValueError('Unknown recording')
        m=diarization(s['utterances'],pred['segments'],s['uem'],cfg['collar_seconds'],cfg['skip_overlap'])
        provenance={k:pred.get(k) for k in ['run_id','checkpoint_sha256','conditioning','experiment_profile','cost_scope','model_kind','algorithm_sha256']}
        out.append(dict(dataset=key[0],session=key[1],recording=key[2],baseline=key[3],protocol_sha256=digest(a.protocol),prediction_provenance=provenance,**m))
        utterances=attach_prediction(s,key[2],key[3],pred['segments'],m,cfg['utterance_miss_recall_threshold'])
        for row in utterances:row['prediction_provenance']=provenance
        records.extend(utterances)
    write_jsonl(Path(a.output)/'metrics.jsonl',out);write_jsonl(Path(a.output)/'utterances.jsonl',records)
if __name__=='__main__':main()
