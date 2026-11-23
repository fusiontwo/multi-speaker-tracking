"""Verify source objects and materialize the execution-specific equation index."""
import ast
import csv
import json
from pathlib import Path
import subprocess

import pandas as pd

from evaluation.io import digest
from experiments.reanalysis.census import OUT,read

ARCHIVE=Path('results/metrics/independent_audit')
TABLE=Path('results/tables/independent_paper_to_code.csv')
# Inclusive row ranges in the signed Section/Symbol index. Each formula names its operands.
OPERATIONS=[
(0,0,'X=STFT(x), Xn=X/scale(Xref); interleave real and imaginary parts'),
(1,1,'residual order frequency conv → full-band → frequency conv → temporal attention → temporal conv FFN'),
(2,3,'frequency-group convolution and squeeze → shared full-frequency matrix → expand'),
(4,5,'self-attention over time per frequency followed by temporal convolutional feed-forward residual'),
(6,6,'undo reference scaling, complex spectrum → iSTFT with original waveform length'),
(7,8,'two-stream PIT minimize negative source-aggregated SDR; restore exact architecture/state'),
(9,10,'convolve sources with simulated room responses, sum speaker images and noise; supervised mixture updates'),
(11,11,'choose overlap permutation minimizing waveform SSE; stitch at midpoint'),
(12,14,'select argmax_s sum_t y_s(t)^2 before locked original BLSTM/Kaldi decoding'),
(15,18,'SC enrollment → NSD(fbank, i-vectors, SC activity) → mean overlapping posteriors at fixed global IDs → threshold'),
(19,21,'concat broadcast activity, time-normalized |Xref| and arg(Xc conj(Xref)); 18-block Conformer → S speech masks + noise'),
(22,23,'WTA masks → weighted spatial covariance estimates → author MVDR weights → conjugate spatial filter'),
(24,25,'select ≤4 local identities from posterior mass; retain speaker IDs, sum and normalize overlapping estimates'),
(26,27,'predecessor tensor transfer; joint NSD and speech/noise mask supervision on validation-locked local branch'),
(28,28,'fixed estimated RTTM intervals → per-ID waveform and Whisper → time-constrained permutation WER'),
(29,30,'SI-SSD/cACGMM: threshold mean frequency posterior, suppress frames with multiple active NSD speakers'),
(31,32,'sum synchronized shifted segments; (1−α) BCE + α mean[w log(w/z)] with detached teacher w'),
(33,34,'adapt student only with declared RTM/teacher/student lineage; local adaptation checkpoints are separate'),
(35,35,'aligned channel scores: sum_c p_c(t,s)/C before thresholding'),
(36,37,'band-specific RI projections and shared TIGER recurrent band separator'),
(38,38,'h=mean_m T(z_m); fused=mean_m [F(z_m,h)+z_m]'),
(39,40,'IPD=arg(Xi conj(Xj)), TPD=2π f Δd/c; cos/sin(IPD) and sin/cos(TPD−IPD)'),
(41,43,'per-band DOA encoder → γ(spatial)·audio+β(spatial) → recurrent separator → single complex target estimate'),
(44,44,'α·10 log10(silent output energy+ε) −10 log10(active reference energy/(active error energy+ε))'),
(45,46,'same clock and joint gain on mic-zero image and target activity; 4 s target-conditioned extraction / 2 s hop'),
(47,48,'23-bin log filterbank; ground-truth speaker activation at frame centers'),
(49,50,'strided Conv1d, summary vector, six Conformers, transposed convolution back to input time'),
(51,52,'TA summary-conditioned learned queries / EDA shuffled encoder frames with LSTM decoder'),
(53,55,'L=U normalized(A)^T; K=first i with sigmoid(z_i)≤0.5 or all slots; threshold retained activity logits'),
(56,57,'Hungarian matching on mean time-wise BCE; ordered target existence for i<S'),
(58,59,'p=sigmoid(z)^α sigmoid(L)^β; speaker-wise balanced positive/negative BCE plus empty penalty; hybrid=diar+.1 exist+.5 gated'),
(60,64,'shared batch-normalization statistics on unpadded recordings; top-10 validation checkpoint average'),
(65,66,'STFT256/hop128 → magnitude and phase components; deserialize published OCDBT pytree'),
(67,68,'centroid-relative microphone geometry → spherical coordinates → sinusoidal geometry embedding'),
(69,71,'per-frame/per-mic projection + geometry + time embedding; CLS → five Transformer blocks → four outputs; diagnostic alternative MPE ordering'),
(72,73,'strict native leaves and published order; probabilities in 38/13/18 bins and 256-dimensional embedding'),
(74,77,'transform source to array frame; circular distance |wrap_deg(estimate−truth)|; explicit abstentions'),
(78,80,'restore released EMA at 8 kHz, pad mixture to a power of two; preserve upstream prior parameter graph'),
(81,82,'prior denoising score plus differentiated reconstruction/reference penalties; second-order posterior sampler'),
(83,84,'warm Gaussian IVA/T-ISS init; regularized multichannel delayed linear prediction; fit final FCP on unpadded estimates'),
(85,89,'score optimal source permutation at mic zero; distinguish scale-fit one-tap SDR, centered SI-SDR and 512-tap filtered SDR')]
TRAIN=set([7,9,10,26,27,44,45,56,57,58,59,60,61,62,63,64])
EXCLUDED=set(range(29,36))
DIAGNOSTIC={52,70,71,76,77,85,86,87,88,89}
EVIDENCE={'SpatialNet':'validation/spatial_parity.json; validation/spatialnet; libricss_asr.csv.gz',
          'MCA-DCF-DS':'validation/mca/mask_diagnosis.json; validation/mca_gradient.json; matched',
          'Beyond DER':'validation/beyond.json; validation/beyond_batch_fix.json; recordings.csv',
          'PATSE':'validation/spatial_equations.json; validation/patse.json; bearing_sweep.csv',
          'PhaseCoder':'validation/phasecoder; validation/phase_gradient.json; feature_turns.csv.gz',
          'ArrayDPS':'validation/arraydps/scene0/release_cli.json; array_sdr.csv; acoustics/paired.csv'}


def main():
    prior=read(ARCHIVE/'primary_sources.json')
    assert digest(TABLE)==prior['equations']
    for k,v in prior['papers'].items():
        assert digest(Path('docs/papers')/(k+'.pdf'))==v['pdf']
        assert digest(Path('docs/papers')/(k+'.txt'))==v['text']
    for name,repo in prior['upstream'].items():
        assert subprocess.check_output(['git','-C','vendor/'+name,'rev-parse','HEAD'],text=True).strip()==repo['commit']
    rows=list(csv.DictReader(TABLE.open()))
    assert len(rows)==90
    for i,r in enumerate(rows):
        path=Path(r['file'])
        body=ast.parse(path.read_text()).body
        for key in r['symbol'].split('.'):
            node=next(n for n in body if getattr(n,'name',None)==key)
            body=node.body
        assert isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))
        r['line']=node.lineno
        r['sha256']=digest(path)
        assert r['sha256']==prior['files'][str(path)] or str(path)=='baselines/mca_dcf_ds/infer_four_stream.py'
        r['operation']=next(op for a,b,op in OPERATIONS if a<=i<=b)
        r['path_role']=('excluded from final MC' if i in EXCLUDED else 'training or data preparation' if i in TRAIN else
                        'separate diagnostic or scoring' if i in DIAGNOSTIC else 'inference, loading or task scoring')
        r['new_evidence']=EVIDENCE[r['model']]
    pd.DataFrame(rows).to_csv(OUT/'equation_code.csv',index=False)
    checked=[]
    for r in csv.DictReader(open('results/tables/independent_qualification.csv')):
        path=Path(r['checkpoint'])
        h=digest(path) if path.is_file() else read(OUT/'validation/phasecoder/native_restore.json')['release_checkpoint_sha256']
        assert h==r['sha256']
        checked.append(dict(model=r['model'],checkpoint=str(path),sha256=h,config=r['config'],config_sha256=digest(r['config']),
                            source=r['primary'],entry=r['rerun']))
    pd.DataFrame(checked).to_csv(OUT/'weights.csv',index=False)
    (OUT/'sources.json').write_text(json.dumps(dict(audit_base='41b77abb9',preserved_scope='9d803d44c',papers=prior['papers'],
                                      upstream=prior['upstream'],manifest=digest('results/manifests_20261122/sessions.jsonl'),
                                      equations=digest(OUT/'equation_code.csv')),indent=2)+'\n')


if __name__=='__main__':
    main()
