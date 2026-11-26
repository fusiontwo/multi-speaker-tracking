"""Change only the 16-to-8 kHz conversion on the shortest AMI dev recording."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

import h5py
import hyperpyyaml
import numpy as np
import soundfile as sf
import torch

from lseend_ami import BASE, ROOT, SOURCE, DiarizationErrorRate, gen_ref, load_model, prepare, validation_set

source_url = ('https://raw.githubusercontent.com/hitachi-speech/EEND/'
              'b851eecd8d7a966487ed3e4ff934a1581a73cc9e/eend/bin/make_mixture.py')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def compare(first,other):
    assert first.shape==other.shape and np.isfinite(first).all() and np.isfinite(other).all()
    return dict(shape=list(first.shape),sha256=[hashlib.sha256(a.tobytes()).hexdigest() for a in (first,other)],
                changed=int(np.count_nonzero(first!=other)),max_abs=float(np.max(np.abs(first.astype(float)-other))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    dataset=ROOT/'data/ami-dev'
    row=min((r for r in json.loads((dataset/'manifest.json').read_text()) if r['channel']=='ihm'),key=lambda r:r['frames'])
    uid=row['session']
    url=source_url
    with urllib.request.urlopen(url,timeout=30) as stream:
        source=stream.read()
    assert b'resample_cmd = "sox -R -t wav - -t wav - rate {}".format(args.rate)' in source
    upstream=ROOT/'src/lseend/LS-EEND/README.md'
    assert 'down-sampled to 8 kHz' in upstream.read_text()
    previous=ROOT/'outputs/ls-ami-dev'
    report=dict(recording=uid,selection='Shortest dev recording by raw frames',
                official_ami_preparation='8 kHz specified; exact LS-EEND conversion is unverified.',
                comparator='Upstream EEND simulation recipe. No evidence the authors used it on AMI.',
                source_url=url,upstream_file_sha256=hashlib.sha256(source).hexdigest(),ls_readme_sha256=sha(upstream),
                raw_sha256=row['sha256'],python=sys.executable,torch=torch.__version__,sox_version=subprocess.check_output(['sox','--version'],text=True).strip())
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    with (SOURCE/'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml').open() as stream:
        cfg=hyperpyyaml.load_hyperpyyaml(stream)
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        control,other=base/'control',base/'upstream'
        control.mkdir(); other.mkdir()
        prepare(control,[row],dataset,'dev')
        name=uid+'.wav'
        assert sha(control/name)==json.loads((previous/(name+'.sha256.json')).read_text())['original_sha256']
        cmd=['sox','-R','-t','wav','-','-t','wav','-','rate','8000']
        with (dataset/row['file']).open('rb') as src,(other/name).open('wb') as dest:
            subprocess.run(cmd,stdin=src,stdout=dest,check=True)
        for f in ('segments','utt2spk'):
            shutil.copyfile(control/f,other/f)
        info=sf.info(other/name)
        assert info.channels==1 and info.samplerate==8000 and info.frames==sf.info(control/name).frames
        (other/'reco2dur').write_text((control/'reco2dur').read_text())
        (other/'wav.scp').write_text(f'{uid} {other/name}\n')
        wavs=[sf.read(p/name,dtype='int16')[0] for p in (control,other)]
        report.update(command=cmd,pcm=compare(*wavs),wav_sha256=[sha(p/name) for p in (control,other)])
        common=[validation_set(p,cfg['data'])[0,cfg['training']['seed']] for p in (control,other)]
        assert all(x[2]==uid for x in common) and torch.equal(common[0][1],common[1][1])
        report['features']=compare(*(x[0].numpy() for x in common))
        net=load_model(cfg)
        feat=common[1][0]
        with torch.inference_mode():
            pred,_,_=net.test([feat],[len(feat)],cfg['data']['max_speakers']+2)
        baseline=np.load(previous/(uid+'.npy'),allow_pickle=False)
        new=pred[0][:,1:-1].numpy()
        np.save(out/(uid+'.npy'),new)
        report['logits']=compare(baseline,new)
        report['changed_speaker_decisions']=int(np.count_nonzero((baseline>0)!=(new>0)))
        report['scoring']=[]
        for p,logits in ((control,baseline),(other,new)):
            cfg['data']['val_data_dir']=str(p)
            with h5py.File(p/(uid+'.h5'),'w') as h:
                h['T_hat']=1/(1+np.exp(-logits))
            metric=DiarizationErrorRate(collar=0,skip_overlap=False)
            gen_ref(cfg,str(p),metric,threshold=.5,median=1)
            report['scoring'].append(dict(DER_percent=100*float(abs(metric)),components={k:float(v) for k,v in metric.accumulated_.items()}))
    (out/'resampling-control.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(uid,report['pcm']['changed'],report['changed_speaker_decisions'],report['scoring'],flush=True)


if __name__=='__main__':
    main()
