"""Evaluate frozen local EEND-TA on native simulator-labelled speech at all eight roster sizes."""
import json
from pathlib import Path
import time
import soundfile as sf
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import read_jsonl,write_jsonl,digest
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from experiments.voxconverse_transfer import NAMES


def main():
    src=Path('results/metrics/beyond_der_simulation_audit')
    dest=src/'frozen_evaluation';dest.mkdir(exist_ok=True)
    complete=json.loads((src/'complete.json').read_text())
    if complete['scenes']!=8 or complete['index_sha256']!=digest(src/'scenes.jsonl'):raise ValueError('Eight original-derived waveforms required')
    torch.set_num_threads(3);torch.manual_seed(2026);torch.backends.mha.set_fastpath_enabled(False)
    paths={k:Path(f'checkpoints/beyond_der_local_{k}/averaged.pt') for k in NAMES}
    models={k:load_checkpoint(p,'cpu') for k,p in paths.items()}
    spec=dict(sources=digest(src/'complete.json'),checkpoints={k:digest(p) for k,p in paths.items()},seed=2026,
        evaluation='First 220 s of each independently synthesized scene (all samples if shorter). Use emitted source segments from the original generator and intersect with the evaluated interval. Keep local checkpoints frozen. Full recording evidence for the reference simulation stored separately. This is a fixed diagnostic at each roster, one scene per count.',
        runner_sha256=digest(__file__))
    protocol=dest/'protocol.json';protocol.write_text(json.dumps(spec,indent=2)+'\n')
    rows=[];ledger=[]
    for desc in read_jsonl(src/'scenes.jsonl'):
        sid=desc['scene'];p=src/sid;folder=dest/sid;folder.mkdir(exist_ok=True)
        wav=p/(sid+'.wav')
        if digest(wav)!=desc['wav_sha256']:raise ValueError('Reconstructed source differs')
        audio,sr=sf.read(wav,frames=220*16000,always_2d=True,dtype='float32')
        extent=len(audio)/sr
        utt=[]
        for t in read_jsonl(p/'source_segments.jsonl'):
            start=t['render_start']/sr;end=min(t['render_end']/sr,extent)
            if start<end:utt.append(dict(speaker=t['speaker'],start=start,end=end,duration=end-start,utterance_id=f"{sid}:{t['uid']}:{start}",source_id=t['uid'],annotation_kind='Simulator source-placement interval with WebRTC-trimmed endpoints'))
        uem=[[0.,extent]]
        ref=folder/'ref.rttm';ref.write_text(''.join(f"SPEAKER {sid} 1 {r['start']:.8f} {r['end']-r['start']:.8f} <NA> <NA> {r['speaker']} <NA> <NA>\n" for r in utt))
        upath=folder/'ref.uem';upath.write_text(f'{sid} 1 0 {extent:.8f}\n')
        s=dict(dataset='EEND-sim-registered',session=sid,split='diagnostic',leakage_group=sid,uem=uem,utterances=utt)
        feat=features(audio,sr)
        for profile,(model,_,_) in models.items():
            tick=time.perf_counter()
            with torch.inference_mode():
                pred=model(feat[None]);count,turns=decode_segments(pred,extent)
            seconds=time.perf_counter()-tick
            result=dict(first_stop=count,segments=turns)
            (folder/(profile+'.json')).write_text(json.dumps(result))
            m=diarization(utt,turns,uem)
            native=nist_score(sid,result,ref,upath,folder)
            difference=max(abs(m[k]-v) for k,v in native.items())
            if difference>.005001:raise ValueError('Unexpected simulator time-score disagreement')
            records=attach_prediction(s,'native_mono',profile,turns,m)
            ledger.extend(records)
            rows.append(dict(scene=sid,full_roster=desc['speakers'],crop_reference_count=m['reference_count'],first_stop=count,
                profile=profile,scored_seconds=extent,turns=len(utt),missed_turns=sum(r['utterance_level_miss'] for r in records),
                DER=m['DER'],JER=m['JER'],MI=m['miss_seconds'],FA=m['false_alarm_seconds'],CF=m['confusion_seconds'],
                speaker_seconds=m['reference_speaker_seconds'],nist_difference_seconds=difference,model_seconds=seconds,
                saved_predictions_sha256=digest(folder/(profile+'.json'))))
        print(sid,extent,len(utt),flush=True)
    write_jsonl(dest/'profiles.jsonl',rows);write_jsonl(dest/'turns.jsonl',ledger)
    if len(rows)!=24:raise ValueError('Incomplete synthetic diagnostic')
    summary=dict(scenes=8,conditions=len(rows),original_mixture_hours=complete['hours'],scored_turn_profile_rows=len(ledger),
        measured_speaker_counts=[dict(scene=r['scene'],original=r['full_roster'],scored=r['crop_reference_count']) for r in rows if r['profile']=='baseline'],
        conditions_by_profile={p:dict(exact=sum(r['crop_reference_count']==r['first_stop'] for r in rows if r['profile']==p),
            mean_count_bias=sum(r['first_stop']-r['crop_reference_count'] for r in rows if r['profile']==p)/8,
            DER=sum(r['DER']*r['speaker_seconds'] for r in rows if r['profile']==p)/sum(r['speaker_seconds'] for r in rows if r['profile']==p)) for p in NAMES},
        max_nist_difference_seconds=max(r['nist_difference_seconds'] for r in rows),protocol_sha256=digest(protocol),
        profiles_sha256=digest(dest/'profiles.jsonl'),turns_sha256=digest(dest/'turns.jsonl'))
    (dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
