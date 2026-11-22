"""Measure and validate playback/microphone timing using disjoint dev windows."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.intervals import by_speaker, activity_segments
from evaluation.reference_clock import measure_lag, fit_clock, predict_lag


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='results/metrics/libricss_reference_clock_v2')
    args=parser.parse_args()
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    config_path=Path('configs/libricss_reference_clock.json')
    config=json.loads(config_path.read_text())
    manifests=read_jsonl('results/manifests/sessions.jsonl')
    references={r['session']:r for r in read_jsonl('results/manifests/libricss_clean_references.jsonl')}
    plan=[]
    for session in manifests:
        if session['dataset']!='libricss' or session['split']!=config['split']:continue
        ref=references[session['session']]
        active=activity_segments(by_speaker(session['utterances'],session['uem']),session['uem'])
        windows=[]
        for speaker in sorted(ref['speaker_to_stem_channel']):
            ordinal=0
            for a,b,who in active:
                if who!={speaker}:continue
                start=round(a*16000);stop=min(round(b*16000),ref['frames'])
                while stop-start>=16000:
                    end=min(stop,start+48000)
                    windows.append(dict(speaker=speaker,start_sample=start,end_sample=end,
                        midpoint_seconds=(start+end)/32000,
                        partition='calibration' if ordinal%2==0 else 'validation',
                        clean_channel=ref['speaker_to_stem_channel'][speaker]))
                    ordinal+=1;start=end
        plan.append(dict(session=session['session'],split='dev',
            raw=session['recordings'][0]['audio_paths'][0],clean=ref['audio_path'],windows=windows))
    if len(plan)!=6:raise ValueError('Complete six-recording dev cohort required')
    (root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    lock=dict(created_utc=datetime.now(timezone.utc).isoformat(),config=config,
        config_sha256=digest(config_path),plan_sha256=digest(root/'plan.json'),
        source_hashes={p:digest(p) for p in [__file__,'evaluation/reference_clock.py',
            'evaluation/intervals.py','results/manifests/libricss_clean_references.jsonl']})
    (root/'protocol.json').write_text(json.dumps(lock,indent=2)+'\n')
    rows=[];reports=[];started=time.perf_counter()
    for entry in plan:
        local=[]
        with sf.SoundFile(entry['raw']) as raw,sf.SoundFile(entry['clean']) as clean:
            if raw.samplerate!=16000 or clean.samplerate!=16000 or raw.channels!=7 or clean.channels!=8:
                raise ValueError('Unexpected original audio format')
            for window in entry['windows']:
                a,b=window['start_sample'],window['end_sample']
                raw.seek(a);clean.seek(a)
                x=raw.read(b-a,dtype='float64',always_2d=True)[:,0]
                y=clean.read(b-a,dtype='float64',always_2d=True)[:,window['clean_channel']]
                lag=measure_lag(x,y,16000,config['maximum_lag_seconds'])
                local.append(dict(dataset='libricss',session=entry['session'],split='dev',**window,**lag))
        calibration=[r for r in local if r['partition']=='calibration' and r['status']=='measured'
            and abs(r['correlation'])>=config['minimum_calibration_correlation']]
        try:model=fit_clock(calibration)
        except (ValueError,RuntimeError) as error:
            reports.append(dict(session=entry['session'],status='insufficient_calibration',reason=str(error),accepted=False))
            rows.extend(local);continue
        speakers=[]
        for speaker in sorted({r['speaker'] for r in local}):
            validation=[r for r in local if r['speaker']==speaker and r['partition']=='validation']
            for row in local:
                if row['speaker']!=speaker or row['status']!='measured':continue
                row['affine_predicted_lag_samples']=predict_lag(model,speaker,row['midpoint_seconds'])
                row['affine_residual_samples']=row['lag_samples']-row['affine_predicted_lag_samples']
                row['fixed_residual_samples']=row['lag_samples']-predict_lag(model,speaker,row['midpoint_seconds'],False)
            measured=[r for r in validation if r['status']=='measured']
            residual=np.abs([r['affine_residual_samples'] for r in measured])
            fixed=np.abs([r['fixed_residual_samples'] for r in measured])
            enough=len(measured)>=config['acceptance']['minimum_validation_windows_per_speaker']
            median=float(np.median(residual)) if len(residual) else None
            p95=float(np.quantile(residual,.95)) if len(residual) else None
            accepted=bool(enough and len(measured)==len(validation) and median<=.5 and p95<=2.)
            speakers.append(dict(speaker=speaker,validation_windows=len(validation),measurable_windows=len(measured),
                median_absolute_residual_samples=median,p95_absolute_residual_samples=p95,
                fixed_median_absolute_residual_samples=float(np.median(fixed)) if len(fixed) else None,
                accepted_for_sample_alignment=accepted))
        report=dict(session=entry['session'],status='measured',model=model,speakers=speakers,
            accepted=all(r['accepted_for_sample_alignment'] for r in speakers),
            raw_sha256=digest(entry['raw']),clean_sha256=digest(entry['clean']))
        reports.append(report);rows.extend(local)
        print(json.dumps(dict(session=entry['session'],windows=len(local),apparent_drift_ppm=model['apparent_drift_ppm'],
            accepted=report['accepted'])),flush=True)
    write_jsonl(root/'windows.jsonl',rows)
    result=dict(status='completed_dev_reference_clock_diagnostic',recordings=len(reports),windows=len(rows),
        accepted_recordings=sum(r['accepted'] for r in reports),recording_results=reports,
        raw_channels_modified=False,test_waveforms_read=False,SI_SDR_computed=False,SDR_computed=False,
        reference_images_available=False,seconds=time.perf_counter()-started,
        protocol_sha256=digest(root/'protocol.json'),windows_sha256=digest(root/'windows.jsonl'),
        interpretation='Estimated reference timing only; measured delays include acoustic paths and playback processing. A successful rate fit alone cannot identify hardware clock error or create microphone source-image ground truth.')
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='recording_results'}),flush=True)


if __name__=='__main__':main()
