"""Run the authors' complete SMS-WSJ command on one reconstructed public demonstration."""
import argparse
import csv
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


def main(check_inputs):
    uid='0_442c040o_443c040g'
    evidence=base/'evidence/inputs'
    prepared=read(evidence/'arraydps-sms-native-input-0-modern.json')
    prior=read(evidence/'arraydps-sms-native-input-0-sox011.json')
    assert prepared['example']==prior['example']==uid
    rendered=root/'outputs/arraydps-sms-demo-renders'/uid/'native-input-sox-011'
    for file,values in prior['float_wav_backend_comparison'].items():
        assert sha(rendered/file)==values['sox_reader_export_sha256']
    smoke_path=root/'outputs/arraydps-sms-demo-room0-release-smoke/recordings.json'
    pilot=read(smoke_path)
    assert pilot['steps']==2 and pilot['frames']==8192 and pilot['channels']==[1,3,5] and pilot['sigma_min']==.0001
    assert pilot['mixture_sha256']==sha(rendered/'observation/test_eval92'/(uid+'.wav'))
    assert pilot['source_commit']==prepared['source_commit'] and pilot['churn']==5 and pilot['hop_length']==128
    assert subprocess.check_output(['git','-C',source,'diff'])==(base/'patches/arraydps-sampler-import.patch').read_bytes()
    assert sys.executable==str(root/'env/arraydps-gpu/bin/python') and torch.cuda.is_available()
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
    dest=root/'outputs/arraydps-sms-native-release-room0'
    dest.mkdir(exist_ok=True)
    attempts=sorted(dest.glob('attempt-*'))
    if any((a/'completed.json').exists() for a in attempts):
        raise FileExistsError('A native render has already completed')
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
             input_evidence_sha256=sha(evidence/'arraydps-sms-native-input-0-modern.json'),pilot_sha256=sha(smoke_path),
             checkpoint_sha256=locked['sha256'],entry_sha256=sha(source/'separate.py'),readme_sha256=sha(source/'README.md'),
             torch=torch.__version__,python=sys.executable,device=torch.cuda.get_device_name(0))
    (attempt/'command.json').write_text(json.dumps(rec,indent=2)+'\n')
    os.chdir(source)
    sys.path.insert(0,str(source))
    sys.argv=args
    runpy.run_path(str(source/'separate.py'),run_name='__main__')
    table,=list(attempt.rglob('sdr_mix_snr.csv'))
    with table.open() as stream:
        row,=csv.DictReader(stream)
    assert int(row['Sample Index'])==0
    trials=sum(math.isfinite(float(row[f'SDR{i}'])) for i in range(5))
    assert 1<=trials<=5 and trials==len(list((table.parent/'sample_0').glob('trial_*')))
    wavs=sorted((table.parent/'sample_0').glob('trial_*/*.wav'))
    assert len(wavs)==2*trials
    report=dict(command_sha256=sha(attempt/'command.json'),metrics_sha256=sha(table),trials=trials,
                recorded=row,outputs={str(w.relative_to(attempt)):sha(w) for w in wavs},scope='One reconstructed demonstration, one environment; original multichannel FLOAT reference unavailable.')
    (attempt/'completed.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true')
    main(parser.parse_args().check_inputs)
