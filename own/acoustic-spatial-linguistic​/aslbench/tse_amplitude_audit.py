"""Correct scale-sensitive A3 interpretation using preserved output waveforms.

Official SpeakerBeam evaluation peak-matches saved estimates to the mixture.
Raw decoder gain is not calibrated for absolute energy or an ASR frontend.
No extraction model, source pairing, or raw output is changed here.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .common import ROOT,SR,dump,sha,progress
from .models import AcousticModels
from .metrics import wer,sisdr


def amplitude_views(estimate,mixture):
    y=np.asarray(estimate,np.float64);x=np.asarray(mixture,np.float64)
    peak=float(np.max(abs(y)));mix_peak=float(np.max(abs(x)))
    official=y*(mix_peak/peak) if peak>1e-12 else np.zeros_like(y)
    # Least-squares projection of the mixture onto the extracted waveform;
    # invariant to a nonzero multiplicative decoder scale, no target reference.
    coefficient=float(np.dot(x,y)/max(np.dot(y,y),1e-30))
    projected=y*coefficient
    power=float(10*np.log10((np.mean(projected**2)+1e-20)/(np.mean(x**2)+1e-20)))
    return official.astype(np.float32),projected.astype(np.float32),dict(raw_peak=peak,mixture_peak=mix_peak,
        official_peak_gain=mix_peak/peak if peak>1e-12 else 0.,mixture_projection_gain=coefficient,projected_output_input_power_db=power)


def run(args):
    prior=Path(args.prior);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    trials=[json.loads(line) for line in (prior/'target_extraction/trials.jsonl').read_text().splitlines()]
    if len(trials)!=400:raise RuntimeError('Expected the complete original A3 grid')
    dump(out/'protocol.json',dict(trials=400,methods=['speakerbeam','blind_css_enrollment_selection'],
        trigger='Saved SpeakerBeam decoder gain is uncalibrated; direct raw-waveform ASR and absolute energy ratios are scale-sensitive',
        ASR_normalization='Match each estimate peak to the paired mixture peak, as the vendor evaluation does before saving audio; same rule for both methods',
        official_source=str(ROOT/'vendor/speakerbeam/egs/libri2mix/eval.py'),
        official_source_sha256=sha(ROOT/'vendor/speakerbeam/egs/libri2mix/eval.py'),
        absent_analysis='Least-squares projection of the mixture onto each estimate, without target reference; report continuous power and predeclared -40/-30/-20/-10 dB thresholds plus isolated-output VAD',
        interpretation='Post-hoc amplitude correction/sensitivity analysis, not a calibrated target-absence detector. Peak normalization is not used to establish absence.',
        preserved='Original extraction waveforms, raw ASR, SI-SDR and scores remain unchanged'))
    models=AcousticModels(asr=True,embedding=False);rows=[]
    for trial in trials:
        dest=out/trial['id'].replace(':','_');dest.mkdir(exist_ok=True);p=dest/'result.json'
        if p.exists():rows.append(json.loads(p.read_text()));continue
        folder=Path(trial['audio_artifacts']);mixture,rate=sf.read(folder/'mixture.wav',dtype='float32')
        if rate!=8000:raise ValueError('Expected original A3 8-kHz files')
        metrics={}
        for method in ['speakerbeam','blind_css_enrollment_selection']:
            y,fs=sf.read(folder/(method+'.wav'),dtype='float32')
            if fs!=rate or len(y)!=len(mixture):raise ValueError('Mismatched A3 waveform')
            normalized,projected,m=amplitude_views(y,mixture)
            m.update(original_output_sha256=sha(folder/(method+'.wav')),original_metrics=trial['metrics'][method])
            if trial['target_present']:
                response=models.transcribe(resample_poly(normalized,2,1).astype(np.float32))
                m.update(normalized_asr=response,normalized_target_wer=wer(trial['target_reference_text'],response['text']))
                ref,_=sf.read(folder/'target_reference.wav',dtype='float32');before=sisdr(ref.copy(),y.copy());after=sisdr(ref.copy(),normalized.copy())
                if before is not None and after is not None and abs(before-after)>.02:raise RuntimeError('Unexpected SI-SDR change after scalar normalization')
                m['si_sdr_invariance_difference']=None if before is None or after is None else after-before
            else:
                vad=models.vad(resample_poly(projected,2,1).astype(np.float32))
                m.update(projected_vad_segments=vad,projected_voiced_seconds=sum(s['end']-s['start'] for s in vad),
                    projected_energy_positive={str(t):m['projected_output_input_power_db']>t for t in [-40,-30,-20,-10]})
            metrics[method]=m
        result=dict(id=trial['id'],repeat=trial['repeat'],K=trial['K'],SIR=trial['SIR'],target_present=trial['target_present'],enrollment_seconds=trial['enrollment_seconds'],metrics=metrics)
        dump(p,result);rows.append(result);progress('A3_amplitude_correction',trial=trial['id'])
    summary=[]
    for method in ['speakerbeam','blind_css_enrollment_selection']:
        present=[r['metrics'][method] for r in rows if r['target_present']];absent=[r['metrics'][method] for r in rows if not r['target_present']]
        summary.append(dict(method=method,present=len(present),absent=len(absent),
            original_mean_target_wer=float(np.mean([r['original_metrics']['target_wer']['wer'] for r in present])),
            normalized_mean_target_wer=float(np.mean([r['normalized_target_wer']['wer'] for r in present])),
            absent_projected_energy_positive={str(t):sum(r['projected_energy_positive'][str(t)] for r in absent) for t in [-40,-30,-20,-10]},
            absent_projected_vad_positive=sum(r['projected_voiced_seconds']>0 for r in absent)))
    dump(out/'summary.json',summary);dump(out/'completion.json',dict(status='completed',trials=len(rows),conditions=len(rows)*2,original_results_preserved=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--output',required=True);run(p.parse_args())
