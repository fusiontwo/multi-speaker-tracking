"""Locate the actual first over-counted AMI tracks in the four source-control recordings."""
import argparse
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'recipes'))
from nemo_publication_control import assets, current, ids, inputs, publication, sha, tensor


def read(path):
    return json.loads(path.read_bytes())


def segments(path, speaker, limit):
    selected = []
    for line in path.read_text().splitlines():
        cols = line.split()
        start = Decimal(cols[3])
        stop = min(limit,start+Decimal(cols[4]))
        if start<stop and cols[7]==speaker:
            selected.append([float(start),float(stop)])
    return sorted(selected)


def compare(x,y):
    assert x.shape==y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
    left,right = x>.5,y>.5
    delta = (x.float()-y.float()).abs()
    changed = (left!=right).nonzero()
    return dict(values=delta.numel(),different_values=int((delta!=0).sum()),max_abs_difference=float(delta.max()),
                strict_half_changes=len(changed),first_changed_frame=int(changed[0,0]) if len(changed) else None,
                different_active_count_frames=int((left.sum(-1)!=right.sum(-1)).sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--current',action='store_true')
    revision=current if p.parse_args().current else publication
    whole=assets/'outputs/nemo-sdm-0.32'
    canonical=read(inputs/'nemo-sdm-0.32-native-score.json')
    payload=subprocess.check_output(['zstd','-dc','--',whole/'predictions.pt.zst'])
    assert hashlib.sha256(payload).hexdigest()==canonical['predictions_sha256']
    archived=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)
    del payload
    records=dict(zip(archived['metadata']['recording_ids'],archived['predictions'],strict=True))
    excess={r['uid']:r for r in read(inputs/'nemo-ami-unmatched-tracks.json')[whole.name]['count_errors']}
    assert set(excess)==set(ids)-{'EN2002b'}
    folders={device:assets/'outputs'/f'nemo-source-control-{device}-{revision[:12]}' for device in ('cpu','cuda')}
    receipts={d:read(f/'completed.json') for d,f in folders.items()}
    assert receipts['cpu']['checkpoint']==receipts['cuda']['checkpoint'] and receipts['cpu']['records']==receipts['cuda']['records']
    configs={d:read(f/'config.json') for d,f in folders.items()}
    assert {k for k,v in configs['cpu'].items() if v!=configs['cuda'][k]}=={'precision','dataset_manifest','out_rttm_dir','out_preds_tensors'}
    wave_manifest={Path(r['audio_filepath']).stem:r for r in map(json.loads,(whole/'audio.jsonl').read_bytes().splitlines())}
    predictions={}
    for d,f in folders.items():
        data=torch.load(f/'predictions.pt',map_location='cpu',weights_only=True)
        predictions[d]=dict(zip(data['metadata']['recording_ids'],data['predictions'],strict=True))
        assert set(predictions[d])==set(ids)
    report=dict(source_revision=revision,whole_source_revision=current,checkpoint_sha256=receipts['cpu']['checkpoint']['sha256'],
                whole_posteriors_sha256=canonical['predictions_sha256'],
                precision={d:c['precision'] for d,c in configs.items()},source_control_receipts={d:sha(f/'completed.json') for d,f in folders.items()},
                source_control_stages={d:{k:v[0][0]['dtype'] for k,v in rec['stages'].items()} for d,rec in receipts.items()},
                recordings={})
    cache=receipts['cuda'].get('streaming_cache_steps')
    if cache:
        assert not configs['cuda']['async_streaming'] and cache[0]['before']['cache_frames']==0
        assert cache[0]['before']['fifo_frames']==0 and not cache[0]['before']['compressed']
        report['first_cache_transfer_step']=next(s for s in cache if s['after']['cache_frames']>0)
        report['first_cache_compression_step']=next(s for s in cache if s['after']['compressed'])
    for info in receipts['cuda']['records']:
        uid=info['uid']
        row=wave_manifest[uid]
        assert sha(Path(row['audio_filepath']))==info['source_wave_sha256'] and sha(Path(row['rttm_filepath']))==info['reference_sha256']
        pred={}
        paths={}
        for d,f in folders.items():
            observed=predictions[d][uid]
            assert tensor(observed)==receipts[d]['posteriors'][uid]
            pred[d]=observed.squeeze(0)
            paths[d]=f/'rttm'/(uid+'.rttm')
            assert sha(paths[d])==receipts[d]['rttm'][uid]
        n=len(pred['cuda'])
        assert n==6400
        pred['whole']=records[uid][0,:n]
        paths['whole']=whole/'rttm'/(uid+'.rttm')
        data=dict(seconds=info['seconds'],host_fp32_vs_gpu_bf16=compare(pred['cpu'],pred['cuda']),
                  full_bf16_vs_prefix_bf16=compare(pred['whole'],pred['cuda']))
        if uid in excess:
            track,=excess[uid]['unmatched']
            assert sha(paths['whole'])==excess[uid]['hypothesis_sha256']
            label=track['label']
            window={k:segments(path,label,Decimal(info['seconds'])) for k,path in paths.items()}
            first=window['whole'][0]
            assert first[0]==track['first_start_s'] and first[1]<info['seconds']
            channel=int(label.split('_')[-1])
            start,stop=(round(t*100) for t in first)
            data.update(unmatched_whole_meeting_label=label,segments_in_prefix=window,first_canonical_interval=first,
                        first_interval_probability={k:dict(peak=float(v[start:stop,channel].max()),
                            frames_strictly_above_half=int((v[start:stop,channel]>.5).sum())) for k,v in pred.items()})
            if cache:
                step, = [s for s in cache if s['start']<=start<s['end']]
                data['cache_at_first_canonical_onset']=step
        report['recordings'][uid]=data
    label='release' if revision==current else 'publication'
    report['scope']='The original clip end and batch membership differ from the full run. Host versus GPU also changes arithmetic precision. Direct track indices and counts are reported separately.'
    (inputs/('nemo-ami-first-extra-tracks-'+label+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    for uid,r in report['recordings'].items():
        print(uid,r.get('first_canonical_interval'),{k:v[0] if v else None for k,v in r.get('segments_in_prefix',{}).items()},
              r['host_fp32_vs_gpu_bf16']['strict_half_changes'],r['full_bf16_vs_prefix_bf16']['strict_half_changes'])


if __name__=='__main__':
    main()
