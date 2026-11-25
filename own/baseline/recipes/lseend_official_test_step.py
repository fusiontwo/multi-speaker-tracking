"""Run the released Lightning test program and measure the difference from the model.test wrapper."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import h5py
import hyperpyyaml
import numpy as np
import pytorch_lightning as pl
import torch
import yaml

from lseend_ami import ROOT, SOURCE, prepare
from metrics import DiarizationErrorRate, gen_ref


def sha(path):
    with path.open('rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def save(path,value):
    temporary=path.with_suffix(path.suffix+'.pending')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


parser=argparse.ArgumentParser()
parser.add_argument('--split',choices=('dev','test'),default='dev')
parser.add_argument('--full',action='store_true')
parser.add_argument('--output',type=Path)
args=parser.parse_args()
base=Path(__file__).resolve().parents[1]
dataset=ROOT/('data/ami-dev' if args.split=='dev' else 'data/ami')
roster=[r for r in json.loads((dataset/'manifest.json').read_text()) if r['channel']=='ihm']
assert len(roster)==len({r['session'] for r in roster})==(18 if args.split=='dev' else 16)
rows=roster if args.full else [min(roster,key=lambda r:r['frames'])]
out=(args.output or ROOT/'outputs'/('lseend-native-'+args.split+('' if args.full else '-pilot'))).resolve()
out.mkdir(parents=True,exist_ok=False)
official=SOURCE/'train/oln_tfm_enc_dec_spk_pit_on_the_fly.py'
revision=json.loads((base/'locks/sources.json').read_text())['lseend']['commit']
assert official.read_bytes()==subprocess.check_output(
    ['git','-C',SOURCE,'show',revision+':LS-EEND/train/oln_tfm_enc_dec_spk_pit_on_the_fly.py'])
with (SOURCE/'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml').open() as stream:
    cfg=hyperpyyaml.load_hyperpyyaml(stream)

scratch=os.getenv('LSEEND_WORK_DIR',os.getenv('XDG_RUNTIME_DIR'))
with tempfile.TemporaryDirectory(dir=scratch) as name:
    work=Path(name)
    prepare(work,rows,dataset,args.split)
    empty=work/'empty-train'
    empty.mkdir()
    for name in ('wav.scp','utt2spk','segments','reco2dur'):
        (empty/name).write_text('')
        shutil.copyfile(work/name,out/name)
    cfg['data'].update(train_data_dir=str(empty),val_data_dir=str(work))
    cfg['training'].update(n_workers=0,init_ckpt=str(ROOT/'models/lseend/ami.ckpt'))
    cfg['log']['log_dir']=str(out/'logs/model')
    config_path=out/'evaluation.yaml'
    config_path.write_text(yaml.safe_dump(cfg))
    check=work/'checkpoint'
    check.mkdir()
    (check/'ami.ckpt').symlink_to(ROOT/'models/lseend/ami.ckpt')
    script=SOURCE/'train_dia_fintun_real.py'
    command=[sys.executable,str(script),'--configs',str(config_path),'--test_from_folder',str(check)]
    save(out/'command.json',command)
    save(out/'configuration.json',dict(split=args.split,pilot=not args.full,python=sys.executable,
        lightning_version=pl.__version__,torch_version=torch.__version__,source_commit=revision,
        native_test_step_sha256=sha(official),patched_entry_sha256=sha(script),
        patch_sha256=sha(base/'patches/lseend-real-checkpoint.patch'),
        checkpoint_sha256=sha(ROOT/'models/lseend/ami.ckpt'),scorer_sha256=sha(SOURCE/'metrics.py')))
    subprocess.run(command,cwd=out,check=True)
    previous=ROOT/('outputs/ls-ami-dev' if args.split=='dev' else 'outputs/ls-ami-main')
    records=[]
    for row in rows:
        uid=row['session']
        produced,=(out/'outputs').rglob('preds/'+uid+'.npy')
        native=np.load(produced,allow_pickle=False)
        assert native.ndim==2 and native.shape[1]==4 and np.isfinite(native).all()
        record=dict(uid=uid,raw_sha256=row['sha256'],pcm_8k_wav_sha256=sha(work/(uid+'.wav')),
                    native_npy=str(produced.relative_to(out)),native_npy_sha256=sha(produced),native_shape=list(native.shape))
        first_file=previous/(uid+'.npy')
        if first_file.is_file():
            first=np.load(first_file,allow_pickle=False)
            assert native.shape==first.shape
            record.update(wrapper_npy_sha256=sha(first_file),max_abs_logit_difference=float(np.abs(first-native).max()),
                          bit_identical_logits=int((first.view('uint32')==native.view('uint32')).sum()),
                          differing_binary_predictions=int(np.count_nonzero((first>0)!=(native>0))))
        with h5py.File(out/(uid+'.h5'),'w') as dest:
            dest['T_hat']=1/(1+np.exp(-native))
        record['h5_sha256']=sha(out/(uid+'.h5'))
        records.append(record)
    save(out/'recordings.json',records)
    metric=DiarizationErrorRate(collar=0,skip_overlap=False)
    gen_ref(cfg,str(out),metric,threshold=.5,median=1)
    score=dict(DER_percent=100*float(abs(metric)),records=len(records),pilot=not args.full,
               components={k:float(v) for k,v in metric.accumulated_.items()})
    save(out/'score.json',score)
    print(score,flush=True)
