"""Apply already-frozen development thresholds to disjoint test identities."""
import argparse
import json
from pathlib import Path
import numpy as np
from .common import dump,sha


def detection(scores,labels,threshold):
    scores=np.asarray(scores);labels=np.asarray(labels,bool);pred=scores>threshold
    return dict(threshold=float(threshold),positive_examples=int(labels.sum()),negative_examples=int((~labels).sum()),
        true_positive=int(np.sum(pred&labels)),false_positive=int(np.sum(pred&~labels)),false_negative=int(np.sum(~pred&labels)),true_negative=int(np.sum(~pred&~labels)),
        true_positive_rate=float(np.mean(pred[labels])),false_positive_rate=float(np.mean(pred[~labels])),
        balanced_error=float((np.mean(~pred[labels])+np.mean(pred[~labels]))/2))


def run(args):
    out=Path(args.output).resolve();root=Path(args.run).resolve();frozen=root/'frozen_calibration.json';rules=json.loads(frozen.read_text())
    dev_ids={p.name for p in (Path(args.dev_clean)).iterdir() if p.is_dir()};test_ids={p.name for p in (Path(args.test_clean)).iterdir() if p.is_dir()}
    if dev_ids&test_ids:raise ValueError('Clean calibration/evaluation identities overlap')
    rows=[json.loads(s) for s in (root/'clean_test_identity/trials.jsonl').read_text().splitlines()];identity=[]
    for r in rules['identity']:
        positive=[max([v['genuine_score']]+v['impostor_scores']) for v in rows if v['N']==r['N'] and v['duration']==r['duration'] and v['K']==1]
        negative=[json.loads(p.read_text())['max_cosine'] for p in (root/'clean_test_identity/unknown').glob(f'*_{r["N"]}_{r["duration"]}.json')]
        for rule in ['development_eer_threshold','development_far05_threshold']:
            identity.append(dict(N=r['N'],duration=r['duration'],rule=rule,**detection(positive+negative,[1]*len(positive)+[0]*len(negative),r[rule])))
    tse=[json.loads(s) for s in (root/'target_extraction_test/trials.jsonl').read_text().splitlines()];presence=[]
    for rule in rules['target_presence']:
        scores=[r['metrics'][rule['method']]['projected_output_input_power_db'] for r in tse];labels=[r['target_present'] for r in tse]
        presence.append(dict(method=rule['method'],rule='development_far05_threshold',**detection(scores,labels,rule['development_far05_threshold'])))
    dump(out/'identity_detection.json',identity);dump(out/'target_presence_detection.json',presence)
    dump(out/'completion.json',dict(status='completed',identity_conditions=len(identity),target_presence_methods=len(presence),
        development_speakers=len(dev_ids),evaluation_speakers=len(test_ids),overlap=[],thresholds_sha256=sha(frozen),
        policy='Development thresholds applied unchanged. Test false-positive rates need not equal development nominal rates.',
        reference='LibriSpeech clean recording identities; controlled mixtures and held-out enrolled identities, no physical playback'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--dev-clean',required=True);p.add_argument('--test-clean',required=True);p.add_argument('--output',required=True);run(p.parse_args())
