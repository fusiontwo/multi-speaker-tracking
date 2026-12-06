"""Locate the source preference at the conditioned blocks and at the native spectral decoder."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run as equal
import numpy as np
import torch
dc = equal.dc
sys.path.insert(0,str(equal.BASE/'audit/spatex-full-pair-training/direction'))
import stages


def reconstruct(spec, model, mixture, mask):
    padded, rest = model.pad_signal(mixture)
    scale = model._masked_std(padded,mask).item()
    # PyTorch's default is a centered periodic Hann and FFT-normalized inverse.
    n, hop = model.win, model.hop
    frames = spec.detach().numpy()
    spectrum = frames[:,0] + 1j*frames[:,1]
    window = np.hanning(n+1)[:-1]
    blocks = np.fft.irfft(spectrum.astype(np.complex128),n=n,axis=-1)*window
    length = (blocks.shape[1]-1)*hop+n
    wave = np.zeros((len(blocks),length))
    den = np.zeros(length)
    for i in range(blocks.shape[1]):
        interval = slice(i*hop,i*hop+n)
        wave[:,interval] += blocks[:,i]
        den[interval] += window**2
    pos = slice(n//2,length-n//2)
    wave = wave[:,pos]/den[pos]
    return wave[None,:,hop:-(rest+hop)]*scale


def analyze(model, item, known, archive, name):
    mixture,images,mask,xyz,cues = item
    ref = images.numpy()
    saved = []
    decoder = []
    handles = [model.register_forward_hook(lambda m,a,y:saved.append(y.detach())),
               model.decoder.register_forward_hook(lambda m,a,z:decoder.append(z.detach()))]
    data = dict(batch=dict(mixture=mixture,mic_mask=mask,mic_xyz=xyz,enrollment=None),
                cues=torch.cat(cues),images=images)
    try:
        layers, source_scores = stages.probe(model,data)
    finally:
        for h in handles:
            h.remove()
    assert len(saved) == len(decoder) == 2 and model.output_refinement_head is None and model.global_gain_head is None
    rows = {}
    for j in (0,1):
        raw = saved[j].numpy()
        assert equal.digest(saved[j]) == known['cues'][j]['sha']
        from_spec = reconstruct(decoder[j], model, mixture, mask)
        error = float(np.linalg.norm(raw-from_spec)/np.linalg.norm(raw))
        assert error < 1e-5 and from_spec.shape == raw.shape
        scores = equal.np_scores(from_spec,ref)
        np.testing.assert_allclose(equal.np_scores(raw,ref),source_scores[j],rtol=0,atol=1e-7)
        assert (scores[0]>scores[1]) == (source_scores[j][0]>source_scores[j][1])
        rows[str(j)*2] = dict(si_snr=source_scores[j],reconstructed_si_snr=scores.tolist(),relative_wave_error=error)
    gate = model._gate
    try:
        for early,late in ((1,0),(0,1)):
            def change(i,az,activity,x):
                return gate(i,cues[early if i<3 else late],activity,x)
            model._gate = change
            with torch.inference_mode():
                wave = model(mixture,gt=None,enrollment=None,azim_vec=cues[0],mic_mask=mask,mic_xyz=xyz)
            values = equal.np_scores(wave.numpy(),ref)
            rows[f'{early}{late}'] = dict(si_snr=values.tolist(),wave_sha256=equal.digest(wave))
    finally:
        del model._gate
    margins = {k:r['si_snr'][1]-r['si_snr'][0] for k,r in rows.items()}
    early = (margins['10']-margins['00']+margins['11']-margins['01'])/2
    late = (margins['01']-margins['00']+margins['11']-margins['10'])/2
    assert abs(early+late-margins['11']+margins['00'])<1e-8
    return dict(model=name,mix=known['binding']['mix_sha'],checkpoint=known['binding']['checkpoint'],
        reference_sha=known['binding']['reference_sha'],archives_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        layers=layers,combinations=rows,early_margin_db=early,late_margin_db=late,
        interaction_db=margins['11']-margins['10']-margins['01']+margins['00'],
        joint=margins['00']<0<margins['11'])


def main():
    # stages.common fixes both thread counts before any model runs.
    torch.manual_seed(20261203)
    cfg=equal.read(dc.RUN/'run/config.json')
    ds=dc.LibriSpeechTSEDataset(**cfg['test_data'],random_seed=20261203,return_source_components=True)
    ds.set_epoch(0)
    scenes=dc.make_scenes(ds)
    assert len(scenes)==16 and torch.get_num_threads()==2
    folder=HERE/'block-results'
    folder.mkdir(exist_ok=True)
    design=dc.sha((HERE/'block-design.md').read_bytes())
    source=dc.sha(Path(__file__).read_bytes())
    native=equal.read(dc.OUT)
    models={'85.pt':dc.TREE/native['release']['checkpoint'],'corrected':HERE.parent/'corrected/endpoint.pt'}
    groups={}
    for name,path in models.items():
        expected=equal.read(HERE/f'{name}-00-0.json')['binding']['checkpoint']
        model,_=dc.load_model(path,expected,cfg['model_params'])
        out=[]
        for i,(raw,pristine,mask,xyz,_,cues,_) in enumerate(scenes):
            file=HERE/f'{name}-{i:02d}-0.json'
            known=equal.read(file)
            assert known['binding']['checkpoint']==expected
            receipt=folder/f'{name}-{i:02d}.json'
            if not receipt.exists():
                power=pristine[:,0].double().square().mean(dim=1)
                images=pristine.clone()
                images[1]*=float((power[0]/power[1]).sqrt())
                mix=((images[0]+images[1])+images[2])[None]
                assert equal.digest(mix)==known['binding']['mix_sha'] and [equal.digest(x) for x in images]==known['binding']['reference_sha']
                r=analyze(model,(mix,images,mask,xyz,cues),known,file,name)
                equal.write(receipt,dict(**r,design_sha256=design,observer_sha256=source))
            row=equal.read(receipt)
            assert row['observer_sha256']==source and row['design_sha256']==design and row['archives_sha256']==dc.sha(file.read_bytes())
            out.append(row)
        assert sum(r['joint'] for r in out)=={'85.pt':14,'corrected':2}[name]
        groups[name]=dict(n=len(out),joint=sum(r['joint'] for r in out),
            all_six_embeddings_vary=sum(all(r['layers'][f'embedding{i}']['rel_l2']>0 for i in range(6)) for r in out),
            all_six_gates_vary=sum(all(r['layers'][f'gate{i}']['rel_l2']>0 for i in range(6)) for r in out),
            decoder_varies=sum(r['layers']['decoder']['rel_l2']>0 for r in out),
            worst_relative_reconstruction_error=max(r['combinations'][k]['relative_wave_error'] for r in out for k in ('00','11')),
            positive_early_effect=sum(r['early_margin_db']>0 for r in out),positive_late_effect=sum(r['late_margin_db']>0 for r in out),
            median_early_db=float(np.median([r['early_margin_db'] for r in out])),
            median_late_db=float(np.median([r['late_margin_db'] for r in out])),
            median_interaction_db=float(np.median([r['interaction_db'] for r in out])))
    equal.write(folder/'summary.json',dict(groups=groups,design_sha256=design,observer_sha256=source))


if __name__=='__main__':
    main()
