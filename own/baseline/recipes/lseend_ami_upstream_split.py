"""Measure the upstream EEND SoX resampling control on the complete AMI split."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import h5py
import hyperpyyaml
import numpy as np
import soundfile as sf
import torch

from lseend_ami import BASE, ROOT, SOURCE, DiarizationErrorRate, gen_ref, load_model, prepare, validation_set
from lseend_ami_resampling_probe import compare, sha


def read(path):
    return json.loads(path.read_bytes())


def write(path, row):
    pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    pending.replace(path)


def measure(row, dataset, split, cfg, model, folder, prior, pilot):
    uid=row['session']
    canonical=ROOT/'outputs'/('ls-ami-dev' if split=='dev' else 'ls-ami-main')
    control_logits=np.load(canonical/(uid+'.npy'),allow_pickle=False)
    clock=time.monotonic()
    with tempfile.TemporaryDirectory(dir=folder,prefix=uid+'-') as tmp:
        control,alternate=(Path(tmp)/name for name in ('soxr','upstream'))
        control.mkdir()
        alternate.mkdir()
        prepare(control,[row],dataset,split)
        name=uid+'.wav'
        assert row['sha256']==prior['edinburgh_wav_sha256'] and sha(control/name)==prior['wave_8k_sha256']
        with (dataset/row['file']).open('rb') as original,(alternate/name).open('wb') as output:
            subprocess.run(pilot['command'],stdin=original,stdout=output,check=True)
        for key in ('utt2spk','segments','reco2dur'):
            shutil.copyfile(control/key,alternate/key)
        (alternate/'wav.scp').write_text(f'{uid} {alternate/name}\n')
        audio=[sf.read(p/name,dtype='int16') for p in (control,alternate)]
        assert [a[1] for a in audio]==[8000,8000] and audio[0][0].ndim==1
        delta=compare(audio[0][0],audio[1][0])
        features=[validation_set(p,cfg['data'])[0,cfg['training']['seed']] for p in (control,alternate)]
        assert all(f[2]==uid for f in features) and torch.equal(features[0][1],features[1][1])
        input_delta=compare(*(f[0].numpy() for f in features))
        pilot_record=(split=='dev' and uid==pilot['recording'])
        if pilot_record:
            assert delta==pilot['pcm'] and input_delta==pilot['features']
            new=np.load(ROOT/'outputs/lseend-ami-sox-upstream-pilot'/(uid+'.npy'),allow_pickle=False)
            assert hashlib.sha256(new.tobytes()).hexdigest()==pilot['logits']['sha256'][1]
        else:
            x=features[1][0]
            with torch.inference_mode():
                prediction,_,_=model.test([x],[len(x)],cfg['data']['max_speakers']+2)
            new=prediction[0][:,1:-1].numpy()
        logits=compare(control_logits,new)
        scores=[]
        for directory,values in ((control,control_logits),(alternate,new)):
            cfg['data']['val_data_dir']=str(directory)
            with h5py.File(directory/(uid+'.h5'),'w') as h:
                h['T_hat']=1/(1+np.exp(-values))
            metric=DiarizationErrorRate(collar=0,skip_overlap=False)
            gen_ref(cfg,str(directory),metric,threshold=.5,median=1)
            scores.append({k:float(v) for k,v in metric.accumulated_.items()})
        if pilot_record:
            assert logits==pilot['logits'] and scores==[s['components'] for s in pilot['scoring']]
        stored=folder/(uid+'.npy')
        # Publish the receipt only after the complete output has reached disk.
        np.save(stored,new,allow_pickle=False)
        return dict(recording=uid,original_sha256=row['sha256'],alternate_wav_sha256=sha(alternate/name),
                    PCM=delta,features=input_delta,logits=logits,decisions=int(new.size),
                    changed_decisions=int(np.count_nonzero((new>0)!=(control_logits>0))),
                    components=scores,output_sha256=sha(stored),reused_verified_pilot=pilot_record,
                    elapsed_seconds=time.monotonic()-clock)


def main(split,one):
    torch.set_num_threads(1)
    dataset=ROOT/'data'/('ami-dev' if split=='dev' else 'ami')
    inputs=BASE/'evidence/inputs'
    pilot=read(inputs/'lseend-ami-sox-upstream-pilot.json')
    assert pilot['python']==sys.executable and pilot['command']==['sox','-R','-t','wav','-','-t','wav','-','rate','8000']
    assert subprocess.check_output(['sox','--version'],text=True).strip()==pilot['sox_version']
    prior={r['recording']:r for r in read(inputs/'lseend-ami-source-to-score.json')['records'] if r['split']==split}
    rows=sorted((r for r in read(dataset/'manifest.json') if r['channel']=='ihm'),key=lambda r:r['frames'])
    assert len(rows)==(16 if split=='test' else 18) and {r['session'] for r in rows}==prior.keys()
    out=ROOT/'outputs'/('lseend-upstream-sox-'+split)
    out.mkdir(exist_ok=True)
    config=SOURCE/'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
    with config.open() as stream:
        cfg=hyperpyyaml.load_hyperpyyaml(stream)
    context=dict(corpus=split,environment=sys.executable,model_sha256=sha(ROOT/'models/lseend/ami.ckpt'),
                 config_sha256=sha(config),scorer_sha256=sha(SOURCE/'metrics.py'),script_sha256=sha(Path(__file__)),
                 source_proof_sha256=sha(inputs/'lseend-ami-source-to-score.json'),pilot_sha256=sha(inputs/'lseend-ami-sox-upstream-pilot.json'),
                 resampling_command=pilot['command'],conversion_source=pilot['source_url'])
    with (out/'.run.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if (out/'configuration.json').exists():
            assert read(out/'configuration.json')==context
        else:
            write(out/'configuration.json',context)
        model=load_model(cfg)
        results=[]
        for row in rows[:1] if one else rows:
            name=row['session']
            receipt=out/(name+'.json')
            if receipt.exists():
                record=read(receipt)
                assert record['original_sha256']==prior[name]['edinburgh_wav_sha256'] and sha(out/(name+'.npy'))==record['output_sha256']
            else:
                record=measure(row,dataset,split,cfg,model,out,prior[name],pilot)
                write(receipt,record)
            print(split,name,record['changed_decisions'],record['components'][1]['total'],flush=True)
            results.append(record)
        if one:
            return
        sums=[{key:sum(r['components'][i][key] for r in results) for key in results[0]['components'][i]} for i in (0,1)]
        baseline=read(ROOT/'outputs'/('lseend-native-'+split)/'score.json')
        assert sums[0]==baseline['components']
        der=[100*sum(v[k] for k in ('false alarm','missed detection','confusion'))/v['total'] for v in sums]
        target=20.76 if split=='test' else 20.97
        report=dict(configuration=context,recordings=len(results),scored_components=sums,DER_percent=der,published=target,
                    deltas_percentage_points=[v-target for v in der],changed_decisions=sum(r['changed_decisions'] for r in results),
                    total_decisions=sum(r['decisions'] for r in results),rows={r['recording']:sha(out/(r['recording']+'.json')) for r in results},
                    scope='Single documented upstream EEND simulation conversion applied to AMI as a controlled diagnostic. '
                          'The LS-EEND authors did not specify that this command produced their AMI files.')
        write(inputs/('lseend-ami-upstream-sox-'+split+'.json'),report)
        print(der,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=['dev','test'])
    parser.add_argument('--first',action='store_true')
    args=parser.parse_args()
    main(args.split,args.first)
