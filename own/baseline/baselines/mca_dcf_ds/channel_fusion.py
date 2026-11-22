"""MCA Fig1(d): arithmetic channel mean of aligned NSD probabilities.

This produces an initialization prior, not trained MC separation. WPE, checkpoint
qualification, enrollment and frame-grid provenance remain caller obligations.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluation.io import digest, read_jsonl, write_jsonl
from .session_nsd import binary_segments


def fuse(channels):
    if len(channels)<2 or len({r['channel'] for r in channels})!=len(channels):
        raise ValueError('Distinct physical microphone channels required')
    first=channels[0];arrays=[]
    for item in channels:
        if item['speakers']!=first['speakers'] or not np.array_equal(item['boundaries_seconds'],first['boundaries_seconds']):
            raise ValueError('Explicit global identity and native-time alignment required')
        value=np.asarray(item['activity'])
        if value.shape!=(len(first['speakers']),len(first['boundaries_seconds'])-1):
            raise ValueError('Probability/identity/time shape mismatch')
        if not np.isfinite(value).all() or np.any((value<0)|(value>1)):
            raise ValueError('Finite probabilities, not logits or hard decisions, required')
        if not np.array_equal(item['speaker_coverage'],first['speaker_coverage']):
            raise ValueError('Different identity-support windows require an explicitly separate policy')
        arrays.append(value)
    return np.stack(arrays).mean(axis=0,dtype=np.float64)


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();plan=json.loads(Path(a.inputs).read_text());items=[];hashes={};identity=None
    if not plan.get('input_waveform_profile'):
        raise ValueError('Declare raw/WPE preprocessing; never infer it from a filename')
    for row in plan['channels']:
        root=Path(row['nsd']);summary=json.loads((root/'summary.json').read_text())
        meta=json.loads((Path(row['frontend'])/'metadata.json').read_text())
        pred=read_jsonl(root/'predictions.jsonl')[0]
        key=tuple(pred[k] for k in ['dataset','session','recording','conditioning','checkpoint_sha256'])
        if identity is not None and identity!=key:raise ValueError('Channel provenance mismatch')
        identity=key
        if meta['channel']!=row['channel'] or pred['conditioning']!='estimated':
            raise ValueError('This profile requires actual estimated-prior physical channels')
        data=np.load(root/'stitched.npz')
        items.append(dict(channel=row['channel'],speakers=summary['speakers'],**{k:data[k] for k in ['activity','speaker_coverage','boundaries_seconds']}))
        for path in [root/'summary.json',root/'stitched.npz',Path(row['frontend'])/'metadata.json']:
            hashes[str(path)]=digest(path)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    probability=fuse(items)
    np.savez_compressed(out/'fused.npz',activity=probability,boundaries_seconds=items[0]['boundaries_seconds'],speaker_coverage=items[0]['speaker_coverage'])
    prediction=dict(dataset=identity[0],session=identity[1],recording=identity[2],conditioning=identity[3],
        checkpoint_sha256=identity[4],baseline='qualified_NSD_physical_channel_mean',status='completed',
        run_id=str(out),segments=binary_segments(probability>.5,items[0]['speakers'],items[0]['boundaries_seconds']),
        experiment_profile=plan['input_waveform_profile'],original_paper_reproduction=False)
    write_jsonl(out/'predictions.jsonl',[prediction])
    (out/'prior.json').write_text(json.dumps(dict(**{k:prediction[k] for k in ['dataset','session','recording','conditioning','segments']},
        provenance=dict(kind='channel_mean_of_actual_qualified_NSD',inputs_sha256=digest(a.inputs),checkpoint_sha256=identity[4])),indent=2)+'\n')
    result=dict(status='completed_qualified_channel_fusion',channels=[r['channel'] for r in items],
        speakers=items[0]['speakers'],frames=probability.shape[1],input_waveform_profile=plan['input_waveform_profile'],
        input_hashes=hashes,source_sha256=digest(__file__),predictions_sha256=digest(out/'predictions.jsonl'),
        fused_sha256=digest(out/'fused.npz'),original_paper_reproduction=False,
        limitation='Only probability channel fusion; qualified SC checkpoint, inherited four-slot session adapter; no adapted RTM or trained MC separator')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
