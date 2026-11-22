"""Post-execution grading and measured acoustic figure for one fixed QA fixture.

The inference artifacts are finalized before this module reads the answer key.
No re-inference, prompt selection, clean-reference invention or quality grading
of the extracted acoustics occurs here.
"""
import json
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import stft
import soundfile as sf
import matplotlib.pyplot as plt

from evaluation.io import digest,read_jsonl
from experiments.figures import save

AudioClip=importlib.import_module('baselines.raise.backends').AudioClip


def main():
    source=Path('results/metrics/raise_extraction_validation')
    receipt=json.loads(Path('results/logs/raise_extraction_validation_receipt.json').read_text())
    assert receipt['status']=='completed' and receipt['returncode']==0
    outcome=json.loads((source/'summary.json').read_text())
    protocol=json.loads((source/'protocol.json').read_text())
    assert outcome['protocol_sha256']==digest(source/'protocol.json')
    for name,expected in outcome['output_hashes'].items():
        assert digest(source/name)==expected
    # First answer-key access happens only after the completed-run checks above.
    labels=Path('results/metrics/mmar_direct_full/author_grader_input.jsonl')
    label=next(r for r in read_jsonl(labels) if r['id']==outcome['id'])
    direct=next(r for r in read_jsonl('results/metrics/mmar_direct_full/predictions.jsonl') if r['id']==outcome['id'])
    expected=label['answer']
    result=dict(status='completed_post_execution_single_fixture_analysis',id=outcome['id'],
        reference_answer=expected,
        direct_answer=direct['answer'],extract_answer=outcome['answer'],
        strict_direct_correct=bool(direct['answer']['valid'] and direct['answer']['text']==expected),
        strict_extract_correct=bool(outcome['answer']['valid'] and outcome['answer']['text']==expected),
        extraction_gate_passed=outcome['effective_branch']=='EXTRACT',extracted_rms=outcome['extracted_rms'],
        target_description=(source/'description.txt').read_text(),
        mixture_sum_relative_residual=outcome['mixture_sum_relative_residual'],
        total_stage_seconds=sum(r['seconds_including_model_load'] for r in outcome['stages']),
        audio_seconds=protocol['inference_input']['duration_seconds'],
        full_RAISE=False,dataset_accuracy=None,acoustic_hallucination=None,aligned_clean_reference=None,
        scope='One text-rule-selected software fixture with prior DIRECT exposure; no corpus rate, new held-out score or causal extraction-quality claim',
        source_hashes={str(p):digest(p) for p in [source/'summary.json',source/'protocol.json',labels,
            Path('results/metrics/mmar_direct_full/predictions.jsonl'),Path(__file__)]})
    out=Path('results/failure_analysis/raise_extraction_case');out.mkdir(exist_ok=True)
    (out/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    clips=[]
    for path in [protocol['inference_input']['audio_path'],source/'target.wav',source/'residual.wav']:
        audio,rate=sf.read(path,dtype='float32',always_2d=True)
        clips.append(AudioClip(audio,rate).mono(16000))
    if len({len(x) for x in clips})!=1:
        raise ValueError('Qualitative comparison requires aligned equal-length real outputs')
    np.savez_compressed(out/'plot_inputs.npz',original=clips[0],extracted=clips[1],residual=clips[2],sample_rate=16000)
    names=['Original input','SAM target','SAM residual']
    fig,axes=plt.subplots(2,3,figsize=(7.05,3.2),sharex=True,
        gridspec_kw={'height_ratios':[1,2]},layout='constrained')
    rows=[];maximum=max(float(np.abs(x).max()) for x in clips)
    for column,(name,x) in enumerate(zip(names,clips)):
        groups=np.array_split(np.arange(len(x)),1200)
        times=np.array([g.mean()/16000 for g in groups])
        lo=np.array([x[g].min() for g in groups]);hi=np.array([x[g].max() for g in groups])
        axes[0,column].fill_between(times,lo,hi,color=['#5F6B73','#0072B2','#D55E00'][column],lw=0)
        axes[0,column].set(title=name,ylim=(-maximum*1.05,maximum*1.05))
        axes[0,column].tick_params(labelsize=7)
        rows.extend(dict(signal=name,kind='waveform_envelope',time_seconds=float(t),low=float(l),high=float(h)) for t,l,h in zip(times,lo,hi))
        frequency,t,z=stft(x,fs=16000,nperseg=512,noverlap=384,boundary=None,padded=False)
        fgroups=np.array_split(np.arange(len(frequency)),64)
        tgroups=np.array_split(np.arange(len(t)),200)
        power=np.abs(z).astype(np.float64)**2
        reduced=np.array([[power[np.ix_(fg,tg)].mean() for tg in tgroups] for fg in fgroups])
        db=10*np.log10(np.maximum(reduced,1e-14))
        centers_f=np.array([frequency[g].mean() for g in fgroups])/1000
        centers_t=np.array([t[g].mean() for g in tgroups])
        artist=axes[1,column].pcolormesh(centers_t,centers_f,db,cmap='magma',vmin=-70,vmax=-10,
                                      shading='nearest',rasterized=False)
        axes[1,column].set(xlabel='Time (s)',ylim=(0,8),xlim=(0,len(x)/16000))
        for i,f in enumerate(centers_f):
            rows.extend(dict(signal=name,kind='mean_STFT_power',time_seconds=float(t),frequency_khz=float(f),power_db=float(v))
                        for t,v in zip(centers_t,db[i]))
    axes[0,0].set_ylabel('Amplitude')
    axes[1,0].set_ylabel('Frequency (kHz)')
    for ax in axes[:,1:].flat:ax.tick_params(labelleft=False)
    colorbar=fig.colorbar(artist,ax=axes[1,:],pad=.025,shrink=.9,aspect=25)
    # Matplotlib rasterizes dense colorbar solids by default, independently of
    # the spectrogram's rasterized=False setting. Keep this vector as requested.
    colorbar.solids.set_rasterized(False)
    colorbar.set_label('STFT power (dB re 1)',fontsize=7)
    colorbar.ax.tick_params(labelsize=7)
    caption=("Original input, original SAM-Audio-large target and residual for one fixed 16-second MMAR software fixture. "
        "Waveforms share a common amplitude scale; spectrograms share a fixed power scale. Display spectra average measured "
        "512-sample STFT power into 64 frequency and 200 time groups after shared 16 kHz analysis resampling; model extraction used 48 kHz. "
        f"The Qwen target description was {result['target_description']!r}. The RMS gate accepted the target ({result['extracted_rms']:.4f} > 0.01), "
        f"but final QA answered {outcome['answer']['text']!r} while the released reference is {expected!r}. "
        "This is a counterexample to treating an energy gate as a guarantee of task correctness, not an estimate of false-recovery rate. "
        "No aligned clean source or speaker timeline exists for this question; acoustic hallucination and separation quality are not labeled. "
        "The original DIRECT response was also incorrect. The GPT semantic router was not evaluated.")
    save(fig,'raise_extraction_single_case',caption,pd.DataFrame(rows))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
