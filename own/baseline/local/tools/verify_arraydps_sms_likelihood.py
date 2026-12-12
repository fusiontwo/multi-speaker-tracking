"""Compare reference-channel trial selection with the released multichannel residual on public demos."""
import argparse
import hashlib
import json

import numpy as np
import soundfile as sf
import torch

from verify_arraydps_sms_projection import FCP_V1, SMSWSJDataset, base, root, src, sha, read


def pcm(path, expected):
    assert sha(path)==expected
    data,sr=sf.read(str(path),dtype='int16')
    assert sr==8000 and data.ndim==1
    return data


def quantify(uid):
    evidence=base/'evidence/inputs'
    tag=uid.split('_')[0]
    baseline=evidence/('arraydps-sms-paired-projection-'+tag+'.json')
    trace=read(baseline)
    assert trace['example']==uid and sha(src/'src/FCP.py')==trace['projection_code_sha256']
    published=read(evidence/'arraydps-sms-author-trials.json')
    inputs=read(evidence/'arraydps-sms-author-ground-truth.json')
    assert inputs['revision']==published['revision']
    author=root/'data/arraydps/author-spatial'
    mixfile,=[k for k in inputs['files'] if k.startswith('demo_results/mixture/smswsj/') and uid in k]
    mix=pcm(author/mixfile,inputs['files'][mixfile]['file_sha256'])
    folder=root/'outputs/arraydps-sms-demo-renders'/uid
    native=SMSWSJDataset(str(folder/'native-input'),num_channels=3)[0][0].contiguous()
    expected=read(evidence/('arraydps-sms-native-input-'+tag+'-sox011.json'))
    assert hashlib.sha256(native.numpy().tobytes()).hexdigest()==expected['native_inputs']['3']['observation']['sha256']
    fcp=FCP_V1(n_fft=512,hop_length=128,win_length=512,lambda_reg=.002,n_frames_past=13,n_frames_future=0,fcp_epsilon=.001)
    rows=[]
    for trial in range(5):
        tracks={}
        for kind in ('arraydps_virtual','arraydps'):
            samples=[]
            for s in (1,2):
                key='demo_results/{}/3ch_smswsj/{}/trial_{}/s{}.wav'.format(kind,uid,trial,s)
                samples.append(pcm(author/key,published['files'][key]['file_sha256']))
            tracks[kind]=np.stack(samples)
        virtual=torch.from_numpy(tracks['arraydps_virtual'].astype('float32')/32768)
        with torch.inference_mode():
            _,images=fcp(virtual[None],native[None])
        ref=folder/'projected-author-trials'/('trial-{}-hop-128.npz'.format(trial))
        assert sha(ref)==trace['trials'][trial]['projections']['128']['waveform_archive_sha256']
        with np.load(ref,allow_pickle=False) as arr:
            assert np.array_equal(images[0,:,0].numpy(),arr['reference_channel'])
        residual=(native-images[0].sum(0)).to(torch.float64)
        sse=residual.square().sum(-1)
        signal=native.double().square().sum(-1)
        snrs=10*torch.log10(signal/sse)
        assert abs(float(snrs[0])-trace['trials'][trial]['projections']['128']['mix_snr_db'])<1e-4
        difference=np.abs(mix.astype('int64')-tracks['arraydps'].astype('int64').sum(0)).astype('float64')
        # One quantization unit per each of the three recorded source/mix playback signals.
        lower_bound=float((np.maximum(difference-3,0)**2).sum())
        upper_bound=float(((difference+3)**2).sum())
        rails=sum(int(np.isin(x,[-32768,32767]).sum()) for x in (mix,tracks['arraydps']))
        rows.append(dict(trial=trial,reference_snr_db=float(snrs[0]),per_microphone_snr_db=snrs.tolist(),
                         pooled_snr_db=float(10*torch.log10(signal.sum()/sse.sum())),residual_sse=sse.tolist(),
                         sse_quantization_bounds_pcm16=[lower_bound,upper_bound],pcm16_rail_samples=rails,
                         all_projected_images_sha256=hashlib.sha256(images[0].contiguous().numpy().tobytes()).hexdigest()))
    winner=trace['published_ml_trial']
    quantized=trace['published_waveforms_best_snr_trial']
    separated=rows[quantized]['sse_quantization_bounds_pcm16'][1] < rows[winner]['sse_quantization_bounds_pcm16'][0]
    result=dict(example=uid,published_ml_trial=winner,from_published_reference_waveforms=quantized,
                reference_channel_trial=max(range(5),key=lambda i:rows[i]['reference_snr_db']),
                pooled_channels_trial=max(range(5),key=lambda i:rows[i]['pooled_snr_db']),
                quantization_alone_excludes_published_trial_if_unscaled_and_unclipped=bool(separated and all(r['pcm16_rail_samples']==0 for r in rows)),
                projection_receipt_sha256=sha(baseline),rows=rows,
                scope='Pooled squared residual follows the unweighted multichannel term in the released sampler. '
                      'The released ranking uses only the reference microphone. Playback bounds assume unity gain and no clipping.')
    (evidence/('arraydps-sms-likelihood-'+tag+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(uid,winner,quantized,result['reference_channel_trial'],result['pooled_channels_trial'],
          result['quantization_alone_excludes_published_trial_if_unscaled_and_unclipped'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('example')
    torch.set_num_threads(1)
    quantify(p.parse_args().example)
