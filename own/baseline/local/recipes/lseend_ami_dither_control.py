"""Isolate automatic 16-bit dither on the AMI development recording with the smallest PCM difference."""
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import h5py
import hyperpyyaml
import numpy as np
import soundfile as sf
import torch

from lseend_ami import BASE, ROOT, SOURCE, DiarizationErrorRate, gen_ref, load_model, prepare, validation_set
from lseend_ami_resampling_probe import compare, sha


def read(path):
    return json.loads(path.read_bytes())


def trace_decisions(uid, raw, dest, result):
    paths=[ROOT/'outputs/ls-ami-dev'/(uid+'.npy'),raw/(uid+'.npy'),dest/(uid+'.npy')]
    arrays=[np.load(p,allow_pickle=False) for p in paths]
    pairs=result['comparisons']
    for i,j,key in [(0,1,'baseline_vs_upstream'),(1,2,'upstream_vs_no_dither'),(0,2,'baseline_vs_no_dither')]:
        assert compare(arrays[i],arrays[j])==pairs[key]['logits']
    a,b,c=[v>0 for v in arrays]
    changed=a!=b
    reverted=changed & (a==c)
    added=(~changed) & (a!=c)
    assert int(changed.sum())==pairs['baseline_vs_upstream']['changed_decisions']
    evidence=BASE/'evidence/inputs'
    out=dict(recording=uid,source_measurement_sha256=sha(evidence/'lseend-ami-dither-control.json'),
             logits_file_sha256=[sha(p) for p in paths],decisions=a.size,changed_with_default_SoX=int(changed.sum()),
             restored_to_baseline_without_dither=int(reverted.sum()),unrestored=int((changed & ~reverted).sum()),
             newly_changed=int(added.sum()),restored_by_output_slot=reverted.sum(axis=0).tolist())
    (evidence/'lseend-ami-dither-decisions.json').write_text(json.dumps(out,indent=2)+'\n')


def main():
    torch.set_num_threads(1)
    evidence=BASE/'evidence/inputs'
    split=read(evidence/'lseend-ami-upstream-sox-dev.json')
    raw=ROOT/'outputs/lseend-upstream-sox-dev'
    dataset=ROOT/'data/ami-dev'
    rows=[r for r in read(dataset/'manifest.json') if r['channel']=='ihm']
    assert len(rows)==split['recordings']==18
    measured={r['session']:read(raw/(r['session']+'.json')) for r in rows}
    for uid,r in measured.items():
        assert sha(raw/(uid+'.json'))==split['rows'][uid]
    row=min(rows,key=lambda r:(measured[r['session']]['PCM']['max_abs'],r['frames'],r['session']))
    uid=row['session']
    old=measured[uid]
    dest=ROOT/'outputs/lseend-development-dither'
    dest.mkdir(exist_ok=True)
    report=evidence/'lseend-ami-dither-control.json'
    if report.exists():
        prior=read(report)
        assert prior['recording']==uid and prior['new_logits_file_sha256']==sha(dest/(uid+'.npy'))
        trace_decisions(uid,raw,dest,prior)
        return
    docs=ROOT/'tools/sox/usr/share/man/man1/sox.1.gz'
    manual=gzip.decompress(docs.read_bytes()).decode()
    assert 'automatic dithering' in manual.lower() and 'TPDF' in manual
    cfg_path=SOURCE/'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
    with cfg_path.open() as file:
        cfg=hyperpyyaml.load_hyperpyyaml(file)
    assert cfg['data']['feat_type']=='logmel23_cummn'
    original=dataset/row['file']
    assert sha(original)==old['original_sha256']==row['sha256']
    name=uid+'.wav'
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        a,b,c=[Path(tmp)/s for s in ('baseline','upstream','disabled')]
        for folder in (a,b,c):
            folder.mkdir()
        prepare(a,[row],dataset,'dev')
        cmd=split['configuration']['resampling_command']
        commands=[cmd[:1]+['-V3']+cmd[1:],cmd[:1]+['-V3','-D']+cmd[1:]]
        for folder,args in zip((b,c),commands,strict=True):
            with original.open('rb') as inp,(folder/name).open('wb') as wav,(dest/(folder.name+'.log')).open('w') as log:
                subprocess.run(args,stdin=inp,stdout=wav,stderr=log,check=True)
            for form in ('segments','utt2spk','reco2dur'):
                shutil.copyfile(a/form,folder/form)
            (folder/'wav.scp').write_text(f'{uid} {folder/name}\n')
        assert sha(b/name)==old['alternate_wav_sha256']
        chain=[(dest/(f+'.log')).read_text() for f in ('upstream','disabled')]
        assert 'effects chain: dither' in chain[0] and 'effects chain: dither' not in chain[1]
        pcms=[sf.read(folder/name,dtype='int16')[0] for folder in (a,b,c)]
        assert compare(*pcms[:2])==old['PCM']
        src,sr=sf.read(original,dtype='int16')
        assert src.ndim==1 and sr==16000
        # Non-overlapping 25 ms raw intervals, independent of the model's speech decisions.
        n=min(len(src)//400,*(len(p)//200 for p in pcms))
        quiet=~np.any(src[:n*400].reshape(n,400),axis=1)
        silence=[]
        for p in pcms:
            selected=p[:n*200].reshape(n,200)[quiet]
            silence.append(dict(samples=selected.size,nonzero_samples=int(np.count_nonzero(selected)),
                                entire_zero_tiles=int(np.sum(~np.any(selected,axis=1)))))
        features=[]
        for folder in (a,b,c):
            x,_,session=validation_set(folder,cfg['data'])[0,cfg['training']['seed']]
            assert session==uid
            features.append(x)
        first=compare(features[0].numpy(),features[1].numpy())
        assert first==old['features']
        model=load_model(cfg)
        with torch.inference_mode():
            prediction,_,_=model.test([features[2]],[len(features[2])],cfg['data']['max_speakers']+2)
        new=prediction[0][:,1:-1].numpy()
        logits=[np.load(ROOT/'outputs/ls-ami-dev'/(uid+'.npy'),allow_pickle=False),
                np.load(raw/(uid+'.npy'),allow_pickle=False),new]
        assert compare(*logits[:2])==old['logits']
        np.save(dest/(uid+'.npy'),new,allow_pickle=False)
        with h5py.File(c/(uid+'.h5'),'w') as h:
            h['T_hat']=1/(1+np.exp(-new))
        metric=DiarizationErrorRate(collar=0,skip_overlap=False)
        cfg['data']['val_data_dir']=str(c)
        gen_ref(cfg,str(c),metric,threshold=.5,median=1)
        paired={}
        for label,i,j in [('baseline_vs_upstream',0,1),('upstream_vs_no_dither',1,2),('baseline_vs_no_dither',0,2)]:
            paired[label]=dict(pcm=compare(pcms[i],pcms[j]),features=compare(features[i].numpy(),features[j].numpy()),
                               logits=compare(logits[i],logits[j]),changed_decisions=int(np.count_nonzero((logits[i]>0)!=(logits[j]>0))))
        result=dict(recording=uid,selection='Lowest maximum 8 kHz PCM difference on development, then shortest recording.',
                    source_sha256=sha(original),configuration_sha256=sha(cfg_path),checkpoint_sha256=sha(ROOT/'models/lseend/ami.ckpt'),
                    prior_sha256=sha(raw/(uid+'.json')),manual_sha256=sha(docs),sox_sha256=sha(Path(shutil.which('sox'))),
                    commands=commands,chain_logs=[sha(dest/(k+'.log')) for k in ('upstream','disabled')],
                    python=sys.executable,source_all_zero_25ms_tiles=int(quiet.sum()),total_25ms_tiles=n,
                    silence_by_path=dict(zip(('baseline','upstream','no_dither'),silence,strict=True)),comparisons=paired,
                    components=[*old['components'],{k:float(v) for k,v in metric.accumulated_.items()}],
                    new_logits_file_sha256=sha(dest/(uid+'.npy')),scope='Single development recording. Author AMI dither is unknown.')
        report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        trace_decisions(uid,raw,dest,result)
        print(uid,result['source_all_zero_25ms_tiles'],{k:v['changed_decisions'] for k,v in paired.items()},flush=True)


if __name__=='__main__':
    main()
