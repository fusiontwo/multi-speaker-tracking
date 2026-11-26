"""Compare the historical librosa STFT boundary default on the shortest original AMI dev recording."""
import functools
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile

import h5py
import librosa
import numpy as np
import torch
import yaml
from lseend_ami import BASE, ROOT, SOURCE, prepare, validation_set, load_model, gen_ref, DiarizationErrorRate
from lseend_ami_resampling_probe import compare, sha


def score(logits,work,posteriors,cfg,uid):
    with h5py.File(posteriors/(uid+'.h5'),'w') as archive:
        archive['T_hat']=1/(1+np.exp(-logits))
    cfg['data']['val_data_dir']=str(work)
    metric=DiarizationErrorRate(collar=0,skip_overlap=False)
    gen_ref(cfg,str(posteriors),metric,threshold=.5,median=1)
    return dict(DER_percent=100*float(abs(metric)),components={k:float(v) for k,v in metric.accumulated_.items()})


def main():
    inputs=BASE/'evidence/inputs'
    pilot=json.loads((inputs/'lseend-official-test-step.json').read_bytes())
    wheel=ROOT/'staging/lseend-frontend-versions/librosa-0.8.1-py3-none-any.whl'
    assert sha(wheel)=='fd381e2d7067d4d4cf7691f2ef3620ef62a8aa6445dcf407e3328254692f742a'
    assert librosa.__version__=='0.8.1' and inspect.signature(librosa.stft).parameters['pad_mode'].default=='reflect'
    with zipfile.ZipFile(wheel) as archive:
        for filename in ('core/spectrum.py','filters.py'):
            assert (Path(librosa.__file__).parent/filename).read_bytes()==archive.read('librosa/'+filename)
    data=ROOT/'data/ami-dev'
    row=min((r for r in json.loads((data/'manifest.json').read_bytes()) if r['channel']=='ihm'),key=lambda r:r['frames'])
    uid=row['session']
    assert uid==pilot['uid'] and sha(data/row['file'])==pilot['raw_sha256']
    cfg=yaml.safe_load((ROOT/'outputs/lseend-native-dev/evaluation.yaml').read_bytes())
    torch.set_num_threads(1)
    out=ROOT/'outputs/lseend-ami-librosa-padding'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        work=Path(folder)
        prepare(work,[row],data,'dev')
        assert sha(work/(uid+'.wav'))==pilot['pcm_8k_wav_sha256']
        ds=validation_set(work,cfg['data'])
        historical,labels,name=ds[0,cfg['training']['seed']]
        assert name==uid
        with patch.object(librosa,'stft',functools.partial(librosa.stft,pad_mode='constant')):
            fixed,other_labels,name=ds[0,cfg['training']['seed']]
        assert name==uid and torch.equal(labels,other_labels)
        ref=np.load(ROOT/'outputs/lseend-ami-backend-probe/features.npy',allow_pickle=False)
        assert hashlib.sha256(ref.tobytes()).hexdigest()==pilot['features_sha256']
        std=compare(ref,fixed.numpy())
        native=compare(ref,historical.numpy())
        assert native['changed']>0
        baseline=np.load(ROOT/'outputs/ls-ami-dev'/(uid+'.npy'),allow_pickle=False)
        assert sha(ROOT/'models/lseend/ami.ckpt')==pilot['checkpoint_sha256']
        model=load_model(cfg)
        with torch.inference_mode():
            pred,_,_=model.test([historical],[len(historical)],cfg['data']['max_speakers']+2)
        actual=pred[0][:,1:-1].numpy()
        delta=compare(baseline,actual)
        np.save(out/'historical-logits.npy',actual)
        scores=[]
        for logits in (baseline,actual):
            with tempfile.TemporaryDirectory() as storage:
                scores.append(score(logits,work,Path(storage),cfg,uid))
    report=dict(recording=uid,raw_sha256=row['sha256'],eight_khz_sha256=pilot['pcm_8k_wav_sha256'],
                checkpoint_sha256=pilot['checkpoint_sha256'],feature_source_sha256=sha(SOURCE/'datasets/feature.py'),
                requirements_sha256=sha(SOURCE/'requirements.txt'),torch=torch.__version__,baseline_librosa='0.9.2',
                comparison_wheel_sha256=sha(wheel),comparison_librosa=librosa.__version__,historical_defaults=native,
                historical_with_constant_padding=std,logits=delta,logit_file_sha256=sha(out/'historical-logits.npy'),
                changed_decisions=int(np.count_nonzero((baseline>0)!=(actual>0))),scores=scores,
                scope='Controlled diagnostic on one dev recording. The author requirements list librosa without its version.')
    dest=inputs/'lseend-ami-librosa-padding.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)
    print(uid,native,std,report['changed_decisions'],scores,flush=True)


if __name__=='__main__':
    main()
