"""Project the authors' published virtual sources and compare with the paired reference-mic estimates."""
import argparse
import hashlib
import json
import re
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

from compare_arraydps_iva import align, sha
from verify_arraydps_sms_iva import base, root, src, read
from src.FCP import FCP_V1
from src.dataset_sms_wsj import SMSWSJDataset
from sdr import batch_SDR_torch


def verify(uid):
    evidence = base / 'evidence/inputs'
    public = evidence / 'arraydps-sms-author-trials.json'
    trials = read(public)
    proof = evidence / ('arraydps-sms-native-input-' + uid.split('_')[0] + '-sox011.json')
    prepared = read(proof)
    assert prepared['python']==sys.executable and prepared['example']==uid and uid in trials['examples']
    author = root/'data/arraydps/author-spatial'
    page = author/'index.html'
    assert sha(page)==trials['index_sha256']
    tags=[r for r in re.findall(r'<tr\b[^>]*>.*?</tr>',page.read_text(),re.S) if '<b>ArrayDPS-ML</b>' in r and '/3ch_smswsj/'+uid+'/' in r]
    tag,=tags
    listed = re.findall(r'/3ch_smswsj/'+uid+r'/trial_(\d)/s[12]\.wav',tag)
    assert len(listed)==4 and len(set(listed))==1
    target_trial = int(listed[0])
    for p in ('src/FCP.py','src/dataset_sms_wsj.py','sdr.py','separate.py','README.md'):
        subprocess.run(['git','-C',src,'diff','--quiet',prepared['source_commit'],'--',p],check=True)
    document = (src/'README.md').read_text()
    assert '--hop_length 128' in document and '--n_frames_past 13' in document and '--lambda_reg 0.002' in document
    article = root/'docs/arraydps.pdf'
    paper_files = read(base/'evidence/paper-files.json')
    assert [r['sha256'] for r in paper_files if r['file']==article.name]==[sha(article)]
    article_text = subprocess.check_output(['pdftotext','-layout',str(article),'-']).decode()
    assert 'hop size of 64 (8' in article_text and 'square root Hanning' in article_text
    restored = root/'outputs/arraydps-sms-demo-renders'/uid
    observation, early, tail = SMSWSJDataset(str(restored/'native-input'),num_channels=3)[0]
    for role, tensor in [('observation',observation),('early',early),('tail',tail)]:
        assert hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()==prepared['native_inputs']['3'][role]['sha256']
    reference=(early+tail)[:,0].unsqueeze(0)
    data=[]
    opts = dict(n_fft=512,win_length=512,lambda_reg=0.002,n_frames_past=13,n_frames_future=0,fcp_epsilon=0.001)
    fcps = {hop:FCP_V1(hop_length=hop,**opts) for hop in (64,128)}
    cache=restored/'projected-author-trials'
    cache.mkdir(exist_ok=True)
    for trial in range(5):
        tracks={}
        for role in ('arraydps_virtual','arraydps'):
            channels=[]
            for speaker in (1,2):
                key='demo_results/{}/3ch_smswsj/{}/trial_{}/s{}.wav'.format(role,uid,trial,speaker)
                file=author/key
                assert sha(file)==trials['files'][key]['file_sha256']
                wave, rate=sf.read(str(file),dtype='float32')
                assert rate==8000 and wave.shape==tuple(observation[0].shape)
                channels.append(wave)
            tracks[role]=torch.from_numpy(np.stack(channels))
        published=tracks['arraydps']
        virtual=tracks['arraydps_virtual'][None]
        row=dict(trial=trial,published_mix_snr_db=float(fcps[64].calc_snr(observation[0],published.sum(0))),
                 published_sdr_db=float(batch_SDR_torch(published[None],reference)),
                 virtual_pcm16_rails=int(((virtual>=32767./32768)|(virtual<=-1)).sum()),projections={})
        for hop, fcp in fcps.items():
            with torch.inference_mode():
                path=cache/('trial-{}-hop-{}.npz'.format(trial,hop))
                state=path.with_suffix('.json')
                context=dict(virtual_tracks_sha256=sha(public),input_receipt_sha256=sha(proof),fcp_sha256=sha(src/'src/FCP.py'),
                             torch_version=torch.__version__,hop=hop,parameters=opts,trial=trial)
                if state.exists():
                    saved=read(state)
                    assert saved['context']==context and saved['archive_sha256']==sha(path)
                else:
                    filt,mapped=fcp(virtual,observation.contiguous()[None])
                    assert tuple(mapped.shape)==(1,2,3,observation.shape[-1]) and torch.isfinite(mapped).all()
                    np.savez_compressed(path,reference_channel=mapped[0,:,0].contiguous().numpy(),filter_sha256=hashlib.sha256(filt.contiguous().numpy().tobytes()).hexdigest())
                    state.write_text(json.dumps(dict(context=context,archive_sha256=sha(path)),indent=2)+'\n')
                with np.load(path,allow_pickle=False) as arr:
                    channel=torch.from_numpy(arr['reference_channel'])
                row['projections'][str(hop)]=dict(waveform_archive_sha256=sha(path),
                    mix_snr_db=float(fcp.calc_snr(observation[0],channel.sum(0))),
                    sdr_db=float(batch_SDR_torch(channel[None],reference)),
                    matched_tracks=align(published.numpy(),channel.numpy()))
        data.append(row)
    best={key:max(range(5),key=lambda i:data[i]['projections'][key]['mix_snr_db']) for key in ('64','128')}
    result=dict(example=uid,published_ml_trial=target_trial,published_waveforms_best_snr_trial=max(range(5),key=lambda i:data[i]['published_mix_snr_db']),
                projection_best_snr_trial=best,author_trials_sha256=sha(public),input_sha256=sha(proof),paper_sha256=sha(article),
                source_commit=prepared['source_commit'],projection_code_sha256=sha(src/'src/FCP.py'),trials=data,
                scope='Comparing the published virtual and reference-channel playback pairs through the native FCP. '
                      'Both predeclared hop sizes are reported. This probes postprocessing, not an independent diffusion decode.')
    (evidence/('arraydps-sms-paired-projection-'+uid.split('_')[0]+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(uid,target_trial,best,{hop:min(m['correlation'] for r in data for m in r['projections'][hop]['matched_tracks']) for hop in ('64','128')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('example')
    torch.set_num_threads(1)
    verify(parser.parse_args().example)
