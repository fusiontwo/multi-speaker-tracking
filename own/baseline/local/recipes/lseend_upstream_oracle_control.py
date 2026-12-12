"""Measure the official oracle-SAD condition on the raw SoX-control logits."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import hyperpyyaml
import numpy as np
import soundfile as sf
import torch

from lseend_ami import BASE, ROOT, SOURCE, DiarizationErrorRate, gen_ref
from lseend_ami_resampling_probe import sha
from lseend_ami_upstream_split import read, write
from sad_post_process import sad_post_proposs


def components(config, hypothesis):
    metric=DiarizationErrorRate(collar=0,skip_overlap=False)
    gen_ref(config,str(hypothesis),metric,threshold=.5,median=1)
    return {k:float(v) for k,v in metric.accumulated_.items()}


def tensor(path):
    with h5py.File(path,'r') as handle:
        return handle['T_hat'][:]


def meeting(uid,item,raw,control,original,table,config,command,dest):
    record=read(raw/(uid+'.json'))
    assert sha(raw/(uid+'.npy'))==record['output_sha256']
    assert sha(original)==record['original_sha256']
    previous=control/(uid+'.h5')
    assert sha(previous)==item['output_sha256']
    with tempfile.TemporaryDirectory(prefix='.trial-',dir=dest) as tmp:
        scratch=Path(tmp)
        audio=scratch/(uid+'.wav')
        with original.open('rb') as source,audio.open('wb') as wave:
            subprocess.run(command,stdin=source,stdout=wave,check=True)
        assert sha(audio)==record['alternate_wav_sha256']
        info=sf.info(audio)
        duration=next(line for line in table['reco2dur'] if line.split()[0]==uid)
        assert info.samplerate==8000 and info.channels==1 and abs(float(duration.split()[1])-info.frames/8000)<1.e-8
        segments=[line for line in table['segments'] if line.split()[1]==uid]
        keys={line.split()[0] for line in segments}
        speakers=[line for line in table['utt2spk'] if line.split()[0] in keys]
        assert len(speakers)==len(segments)==len(keys)>0
        for name,lines in [('wav.scp',[f'{uid} {audio}']),('reco2dur',[duration]),('segments',segments),('utt2spk',speakers)]:
            (scratch/name).write_text('\n'.join(lines)+'\n')
        logits=np.load(raw/(uid+'.npy'),allow_pickle=False)
        assert hashlib.sha256(logits.tobytes()).hexdigest()==record['logits']['sha256'][1]
        post=1/(1+np.exp(-logits))
        with h5py.File(scratch/(uid+'.h5'),'w') as fp:
            fp['T_hat']=post
        config['data']['val_data_dir']=str(scratch)
        filtered=scratch/'filtered'
        filtered.mkdir()
        sad_post_proposs(config,str(scratch),str(filtered),threshold=.5,median=1)
        old=tensor(previous)
        changed=tensor(filtered/(uid+'.h5'))
        assert changed.shape==old.shape==logits.shape and np.isin(changed,[0,1]).all()
        assert np.array_equal(old.any(axis=1),changed.any(axis=1))
        before=components(config,control)
        after=components(config,filtered)
        assert record['components'][0]['total']==before['total']==after['total']
        saved=dest/(uid+'.h5')
        (filtered/saved.name).replace(saved)
        return dict(uid=uid,raw_receipt_sha256=sha(raw/(uid+'.json')),converted_wav_sha256=sha(audio),
                    original_sha256=sha(original),logits_sha256=record['output_sha256'],baseline_sha256=sha(previous),
                    output_sha256=sha(saved),frames=len(old),oracle_active=int(changed.any(axis=1).sum()),
                    changed_frames=int(np.count_nonzero(np.any(old!=changed,axis=1))),
                    changed_decisions=int(np.count_nonzero(old!=changed)),components=[before,after])


def run(split,first):
    torch.set_num_threads(1)
    inp=BASE/'evidence/inputs'
    origin=inp/('lseend-ami-upstream-sox-'+split+'.json')
    study=read(origin)
    context=study['configuration']
    assert context['environment']==sys.executable and sha(ROOT/'models/lseend/ami.ckpt')==context['model_sha256']
    raw=ROOT/'outputs'/('lseend-upstream-sox-'+split)
    reference=ROOT/'outputs'/('ls-ami-main' if split=='test' else 'ls-ami-dev')
    control=reference.with_name(reference.name+'-oracle-sad')
    baseline=read(control/'score.json')
    rows={row['uid']:row for row in baseline['inputs']}
    manifest=ROOT/'data'/('ami' if split=='test' else 'ami-dev')/'manifest.json'
    inputs={r['session']:manifest.parent/r['file'] for r in read(manifest) if r['channel']=='ihm'}
    assert inputs.keys()==rows.keys()==study['rows'].keys()
    table={k:(reference/k).read_text().splitlines() for k in ('segments','utt2spk','reco2dur')}
    config_file=SOURCE/'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
    assert sha(config_file)==context['config_sha256'] and sha(SOURCE/'metrics.py')==context['scorer_sha256']
    with config_file.open() as fp:
        config=hyperpyyaml.load_hyperpyyaml(fp)
    folder=raw.with_name(raw.name+'-oracle-sad')
    folder.mkdir(exist_ok=True)
    parameters=dict(raw_study_sha256=sha(origin),baseline_sha256=sha(control/'score.json'),script_sha256=sha(Path(__file__)),
                    sad_code_sha256=sha(SOURCE/'sad_post_process.py'),scorer_sha256=context['scorer_sha256'],python=sys.executable)
    with (folder/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/'configuration.json').exists():assert read(folder/'configuration.json')==parameters
        else:write(folder/'configuration.json',parameters)
        names=list(study['rows'])
        checked=[]
        for uid in names[:1] if first else names:
            assert sha(raw/(uid+'.json'))==study['rows'][uid]
            receipt=folder/(uid+'.json')
            if receipt.exists():
                row=read(receipt)
                assert row['raw_receipt_sha256']==study['rows'][uid] and sha(folder/(uid+'.h5'))==row['output_sha256']
            else:
                row=meeting(uid,rows[uid],raw,control,inputs[uid],table,config,context['resampling_command'],folder)
                write(receipt,row)
            checked.append(row)
        sums=[{k:sum(r['components'][i][k] for r in checked) for k in checked[0]['components'][i]} for i in (0,1)]
        if not first:assert sums[0]==baseline['components']
        ders=[100*sum(c[k] for k in ('missed detection','false alarm','confusion'))/c['total'] for c in sums]
        paper=16.66 if split=='test' else 16.74
        report=dict(configuration=parameters,recordings=len(checked),components=sums,DER=ders,
                    published=None if first else paper,delta_pp=None if first else ders[1]-paper,
                    frames=sum(r['frames'] for r in checked),changed_frames=sum(r['changed_frames'] for r in checked),
                    records={r['uid']:sha(folder/(r['uid']+'.json')) for r in checked},
                    scope='Official oracle-SAD on a comparator SoX conversion whose use for AMI is unconfirmed.')
        write(inp/('lseend-upstream-oracle-'+split+('-pilot' if first else '')+'.json'),report)
        print(split,len(checked),ders,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=('test','dev'))
    parser.add_argument('--first',action='store_true')
    args=parser.parse_args()
    run(args.split,args.first)
