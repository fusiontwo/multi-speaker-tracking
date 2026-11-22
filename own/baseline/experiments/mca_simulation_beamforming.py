"""Evaluate cited seven-microphone MVDR on the held-out, aligned original simulation crops."""
import importlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from baselines.mca_dcf_ds.author_mvdr import beamform
from baselines.mca_dcf_ds.upstream import MCSeparator
from evaluation.io import digest, write_jsonl
from evaluation.metrics import si_sdr
from experiments.mca_original_simulation import ROOT, INPUT, example


def main():
    out=ROOT/'beamforming'
    out.mkdir(exist_ok=True)
    pilot=json.loads((ROOT/'summary.json').read_text())
    if digest(ROOT/'separator.pt')!=pilot['checkpoint_sha256'] or digest(INPUT)!=pilot['data_sha256']:
        raise ValueError('Changed supervised pilot or original sources')
    torch.set_num_threads(2)
    model=MCSeparator(channels=7,speakers=3)
    model.load_state_dict(torch.load(ROOT/'separator.pt',map_location='cpu',weights_only=True)['model'],strict=True)
    model.eval()
    f=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    forward=f.STFT(1024,256,window='hann',normalize=True)
    rows=[]
    for row in json.loads(INPUT.read_text())['records']:
        if row['split']!='val':continue
        z,_,activity,valid=example(row,forward)
        tic=time.perf_counter()
        with torch.inference_mode(): masks=model(z,activity)
        native=z[0].permute(0,2,1).numpy().astype(np.complex128)
        y,provenance=beamform(native,masks['speech_masks'][0].numpy().astype(np.float64),masks['noise_mask'][0,None].numpy().astype(np.float64))
        wall=time.perf_counter()-tic
        # The DCF analysis has no centering/padding. Normalized overlap-add restores the
        # original microphone samples on the common interior before comparing any action.
        window=np.hanning(1025)[:-1]
        def invert(spectra):
            frames=np.fft.irfft(spectra.T,n=1024,axis=1)
            n=(len(frames)-1)*256+1024
            w=np.zeros(n);den=np.zeros(n)
            for i,fr in enumerate(frames):
                start=i*256;w[start:start+1024]+=fr*window;den[start:start+1024]+=window**2
            return w[1024:-1024]/den[1024:-1024]
        raw=invert(native[0])
        crops=np.load(row['arrays']);meta=json.loads(Path(row['metadata']).read_text())['columns']
        first=1024;last=first+len(raw)
        physical=crops['mixture'][first:last,0]/float(meta['mixture_scale']['values'])
        err=float(abs(raw-physical).max())
        if err>2e-5:raise ValueError(f'Raw-channel reconstruction differs by {err}')
        gt=crops['gt_spk_direct_early_echoes'][first:last,0,:]/float(meta['gt_spk_direct_early_echoes_scale']['values'])
        tag=crops['gt_spk_activity_scores'][first:last]
        fname=row['source']+'_'+str(row['start_sample'])
        for i,array in enumerate(y):
            separated=invert(array)
            scored=bool(np.any(tag[:,i]==1) and np.linalg.norm(gt[:,i])>1e-6)
            path=out/(fname+f'_s{i}.wav')
            sf.write(path,separated,16000,subtype='FLOAT')
            rows.append(dict(source=row['source'],crop_start_sample=row['start_sample'],slot=i,score_start=first,score_end=last,
                covered_samples=len(raw),active_samples=int(np.sum(tag[:,i]==1)),scored=scored,
                raw_SI_SDR_dB=si_sdr(gt[:,i],raw) if scored else None,beamformed_SI_SDR_dB=si_sdr(gt[:,i],separated) if scored else None,
                output_RMS=float(np.sqrt(np.mean(separated**2))),array_sha256=row['arrays_sha256'],output_sha256=digest(path),
                max_raw_roundtrip_error=err,all_three_masks_and_MVDR_wall_seconds=wall))
    write_jsonl(out/'sources.jsonl',rows)
    scored=[i for i in rows if i['scored']]
    gains=np.array([r['beamformed_SI_SDR_dB']-r['raw_SI_SDR_dB'] for r in scored])
    summary=dict(windows=6,scenes=3,total_slots=len(rows),active_scored=len(scored),improved=int((gains>0).sum()),
        direct_early_reference0=True,raw_mean_dB=float(np.mean([r['raw_SI_SDR_dB'] for r in scored])),
        beamformed_mean_dB=float(np.mean([r['beamformed_SI_SDR_dB'] for r in scored])),mean_improvement_dB=float(gains.mean()),
        records_sha256=digest(out/'sources.jsonl'),cited_mvdr_sha256=provenance['source_sha256'],pilot_sha256=digest(ROOT/'summary.json'),
        code_sha256=digest(__file__),scope='All six independent validation crops. Published MVDR using all seven physical channels. Oracle per-slot activity conditions a six-update MC. Noise rows have no explicit loss. Zero-active target slots retain output RMS and are excluded from SI-SDR. No permutation rematching or transcript claims. Interval inference limited by three source scenes.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
