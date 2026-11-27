"""Run the authors' complete SMS-WSJ command on one reconstructed public demonstration."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import runpy
import shlex
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
source=root/'src/arraydps-paper'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main(check_inputs,room,independent):
    evidence=base/'evidence/inputs'
    modern=evidence/f'arraydps-sms-native-input-{room}-modern.json'
    historical=evidence/f'arraydps-sms-native-input-{room}-sox011.json'
    prepared,prior=read(modern),read(historical)
    uid=prior['example']
    assert prepared['example']==uid and int(uid.split('_')[0])==room
    rendered=root/'outputs/arraydps-sms-demo-renders'/uid/'native-input-sox-011'
    for file,values in prior['float_wav_backend_comparison'].items():
        assert sha(rendered/file)==values['sox_reader_export_sha256']
    smoke_path=root/'outputs/arraydps-sms-demo-room0-release-smoke/recordings.json'
    pilot=read(smoke_path)
    assert pilot['steps']==2 and pilot['frames']==8192 and pilot['channels']==[1,3,5] and pilot['sigma_min']==.0001
    if room==0:assert pilot['mixture_sha256']==sha(rendered/'observation/test_eval92'/(uid+'.wav'))
    assert pilot['source_commit']==prepared['source_commit'] and pilot['churn']==5 and pilot['hop_length']==128
    assert subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()==prior['source_commit']==prepared['source_commit']
    assert subprocess.check_output(['git','-C',source,'diff'])==(base/'patches/arraydps-sampler-import.patch').read_bytes()
    environment='arraydps-independent' if independent else 'arraydps-gpu'
    assert sys.executable==str(root/'env'/environment/'bin/python') and torch.cuda.is_available()
    checkpoint=root/'models/arraydps/model_ckpt.pt'
    locked=read(base/'locks/direct.json')['arraydps/model_ckpt.pt']
    assert sha(checkpoint)==locked['sha256']
    doc=(source/'README.md').read_text()
    line=re.search(r'```bash\s*\n(python separate\.py .*?)\n```',doc,re.S)[1]
    tokens=shlex.split(line.replace('\\\n',' '))
    assert tokens[:2]==['python','separate.py'] and len(tokens)%2==0
    options=dict(zip(tokens[2::2],tokens[3::2],strict=True))
    assert [options[k] for k in ('--n_channels','--n_samples','--num_steps','--max_trials','--max_trials2','--max_trials3')]==['3','1332','400','5','5','5']
    if check_inputs:
        print(uid, locked['sha256'], options, flush=True)
        return
    suffix='-independent' if independent else ''
    dest=root/'outputs'/f'arraydps-sms-native-release-room{room}{suffix}'
    dest.mkdir(exist_ok=True)
    guard=(dest/'.writer.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX)
    attempts=sorted(dest.glob('attempt-*'))
    successful=[a for a in attempts if (a/'completed.json').is_file()]
    if successful:
        previous,=successful
        result=read(previous/'completed.json')
        assert sha(previous/'command.json')==result['command_sha256']
        assert read(previous/'command.json')['python']==sys.executable
        csv_file,=list(previous.rglob('sdr_mix_snr.csv'))
        assert sha(csv_file)==result['metrics_sha256'] and all(sha(previous/p)==h for p,h in result['outputs'].items())
        return
    attempt=dest/f'attempt-{len(attempts)+1:03}'
    attempt.mkdir()
    options.update({'--checkpoint':str(checkpoint),'--root_dir':str(rendered),'--n_samples':'1','--save_dir':str(attempt/'separation')})
    args=['separate.py']
    for key,val in options.items():
        args.extend((key,val))
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.set_num_threads(1)
    rec=dict(arguments=args,seed=0,seed_origin='Local reproducible initial state. The authors do not specify an inference seed.',
             input_evidence_sha256=sha(modern),sox_input_evidence_sha256=sha(historical),pilot_sha256=sha(smoke_path),
             checkpoint_sha256=locked['sha256'],entry_sha256=sha(source/'separate.py'),readme_sha256=sha(source/'README.md'),
             recipe_sha256=sha(Path(__file__).resolve()),source_commit=prepared['source_commit'],
             torch=torch.__version__,python=sys.executable,device=torch.cuda.get_device_name(0))
    (attempt/'command.json').write_text(json.dumps(rec,indent=2)+'\n')
    os.chdir(source)
    sys.path.insert(0,str(source))
    sys.argv=args
    import sdr
    native_score=sdr.batch_SDR_torch
    captured=[]
    def retain_projected(estimate,reference,*args,**kwargs):
        score=native_score(estimate,reference,*args,**kwargs)
        assert estimate.shape==reference.shape==(1,2,prior['native_inputs']['3']['observation']['shape'][1])
        ref=reference[0].detach().cpu().contiguous().numpy()
        wave=estimate[0].detach().cpu().contiguous().numpy()
        assert np.isfinite(wave).all() and np.isfinite(ref).all() and wave.dtype==ref.dtype==np.float32
        refhash=hashlib.sha256(ref.tobytes()).hexdigest()
        if captured:assert captured[0]['reference_sha256']==refhash
        else:np.save(attempt/'reference-channel.npy',ref,allow_pickle=False)
        filename=f'projected-trial-{len(captured)}.npy'
        np.save(attempt/filename,wave,allow_pickle=False)
        captured.append(dict(file=filename,file_sha256=sha(attempt/filename),reference_sha256=refhash,
                             native_score=float(score.item())))
        return score
    with patch.object(sdr,'batch_SDR_torch',retain_projected):
        runpy.run_path(str(source/'separate.py'),run_name='__main__')
    table,=list(attempt.rglob('sdr_mix_snr.csv'))
    with table.open() as stream:
        row,=csv.DictReader(stream)
    assert int(row['Sample Index'])==0
    trials=sum(math.isfinite(float(row[f'SDR{i}'])) for i in range(5))
    assert 1<=trials<=5 and trials==len(list((table.parent/'sample_0').glob('trial_*')))
    wavs=sorted((table.parent/'sample_0').glob('trial_*/*.wav'))
    assert len(wavs)==2*trials
    assert len(captured)==trials and all(r['native_score']==float(row[f'SDR{i}']) for i,r in enumerate(captured))
    report=dict(command_sha256=sha(attempt/'command.json'),metrics_sha256=sha(table),trials=trials,
                projected=captured,reference_file_sha256=sha(attempt/'reference-channel.npy'),
                recorded=row,outputs={str(w.relative_to(attempt)):sha(w) for w in wavs},scope='One reconstructed demonstration, one environment; original multichannel FLOAT reference unavailable.')
    (attempt/'completed.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--room',type=int,choices=(0,15,999,1015,1120),default=0)
    parser.add_argument('--independent',action='store_true')
    args=parser.parse_args()
    main(args.check_inputs,args.room,args.independent)
