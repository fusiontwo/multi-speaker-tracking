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
from decimal import Decimal

import h5py
import hyperpyyaml
import numpy as np
import pytorch_lightning as pl
import soundfile as sf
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


def trim_to_prefix(work, rows, seconds, original):
    """Clip audio and its Kaldi labels at the same point after the verified full-file resample."""
    sources = {}
    for row in rows:
        uid = row['session']
        path = work/(uid+'.wav')
        assert sha(path)==original[uid]['pcm_8k_wav_sha256']
        samples, rate = sf.read(path, frames=seconds*8000, dtype='int16')
        assert rate==8000 and samples.shape==(seconds*rate,)
        sources[uid] = dict(full_resampled_sha256=original[uid]['pcm_8k_wav_sha256'],
                            prefix_pcm_sha256=hashlib.sha256(samples.astype('<i2').tobytes()).hexdigest())
        sf.write(path,samples,rate,subtype='PCM_16')
    (work/'reco2dur').write_text(''.join(f'{uid} {seconds}\n' for uid in sources))
    kept = {}
    for line in (work/'segments').read_text().splitlines():
        key,uid,start,end=line.split()
        if Decimal(start)<seconds:
            kept[key]=f'{key} {uid} {start} {min(Decimal(end),Decimal(seconds))}\n'
    assert kept
    (work/'segments').write_text(''.join(kept.values()))
    speakers=[s for s in (work/'utt2spk').read_text().splitlines() if s.split()[0] in kept]
    assert len(speakers)==len(kept)
    (work/'utt2spk').write_text('\n'.join(speakers)+'\n')
    return sources


parser=argparse.ArgumentParser()
parser.add_argument('--split',choices=('dev','test','dihard3-sample'),default='dev')
parser.add_argument('--full',action='store_true')
parser.add_argument('--channel',choices=('ihm','sdm'),default='ihm',help='AMI input: ihm is the headset mix of the paper; sdm (Array1-01) is used only by the common research benchmark')
parser.add_argument('--output',type=Path)
parser.add_argument('--figure3-prefix',choices=('pilot','remaining'),help='Decode the AMI development prefixes at the earliest published Figure 3 time.')
args=parser.parse_args()
if args.figure3_prefix and (args.split!='dev' or args.full or not args.output):
    parser.error('--figure3-prefix requires --split dev, an explicit output directory and prefix-only evaluation')
base=Path(__file__).resolve().parents[1]
if args.split == 'dihard3-sample':
    if args.full:
        parser.error('The LDC catalog publishes one of 259 evaluation recordings.')
    dataset = ROOT/'data/diarization-benchmarks/dihard3-sample'
    roster = json.loads((dataset/'manifest.json').read_text())
    assert len(roster) == 1 and roster[0]['uid'] == 'DH_EVAL_0002'
    corpus, name = 'dihard3', 'dih3.ckpt'
else:
    dataset=ROOT/('data/ami-dev' if args.split=='dev' else 'data/ami')
    roster=[r for r in json.loads((dataset/'manifest.json').read_text()) if r['channel']==args.channel]
    assert len(roster)==len({r['session'] for r in roster})==(18 if args.split=='dev' else 16)
    corpus, name = 'ami', 'ami.ckpt'
checkpoint = ROOT/'models/lseend'/name
expected = json.loads((base/'locks/direct.json').read_text())[f'lseend/{name}']['sha256']
assert sha(checkpoint) == expected
rows=roster if args.full else [min(roster,key=lambda r:r['frames'])]
if args.figure3_prefix:
    pilot_uid=rows[0]['session']
    if args.figure3_prefix=='remaining':
        rows=[r for r in roster if r['session']!=pilot_uid]
    curve=json.loads((base/'evidence/inputs/lseend-ami-figure3-curve.json').read_bytes())
    seconds=curve['vertices'][0]['seconds']
    full_directory=ROOT/'outputs/lseend-native-dev'
    original={r['uid']:r for r in json.loads((full_directory/'recordings.json').read_bytes())}
out=(args.output or ROOT/'outputs'/('lseend-native-'+args.split+('' if args.full else '-pilot'))).resolve()
out.mkdir(parents=True,exist_ok=False)
official=SOURCE/'train/oln_tfm_enc_dec_spk_pit_on_the_fly.py'
revision=json.loads((base/'locks/sources.json').read_text())['lseend']['commit']
assert official.read_bytes()==subprocess.check_output(
    ['git','-C',SOURCE,'show',revision+':LS-EEND/train/oln_tfm_enc_dec_spk_pit_on_the_fly.py'])
with (SOURCE/f'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_{corpus}_infer.yaml').open() as stream:
    cfg=hyperpyyaml.load_hyperpyyaml(stream)

scratch=os.getenv('LSEEND_WORK_DIR',os.getenv('XDG_RUNTIME_DIR'))
with tempfile.TemporaryDirectory(dir=scratch) as name:
    work=Path(name)
    prepare(work,rows,dataset,args.split)
    if args.figure3_prefix:
        prefix_sources=trim_to_prefix(work,rows,seconds,original)
    empty=work/'empty-train'
    empty.mkdir()
    for name in ('wav.scp','utt2spk','segments','reco2dur'):
        (empty/name).write_text('')
        shutil.copyfile(work/name,out/name)
    cfg['data'].update(train_data_dir=str(empty),val_data_dir=str(work))
    cfg['training'].update(n_workers=0,init_ckpt=str(checkpoint))
    cfg['log']['log_dir']=str(out/'logs/model')
    config_path=out/'evaluation.yaml'
    config_path.write_text(yaml.safe_dump(cfg))
    check=work/'checkpoint'
    check.mkdir()
    (check/checkpoint.name).symlink_to(checkpoint)
    script=SOURCE/'train_dia_fintun_real.py'
    command=[sys.executable,str(script),'--configs',str(config_path),'--test_from_folder',str(check)]
    save(out/'command.json',command)
    save(out/'configuration.json',dict(split=args.split,pilot=not args.full,python=sys.executable,
        lightning_version=pl.__version__,torch_version=torch.__version__,source_commit=revision,
        native_test_step_sha256=sha(official),patched_entry_sha256=sha(script),
        patch_sha256=sha(base/'patches/lseend-real-checkpoint.patch'),
        checkpoint_sha256=expected,scorer_sha256=sha(SOURCE/'metrics.py')))
    subprocess.run(command,cwd=out,check=True)
    previous=ROOT/('outputs/ls-ami-dev' if args.split=='dev' else 'outputs/ls-ami-main')
    records=[]
    for row in rows:
        uid=row['session']
        produced,=(out/'outputs').rglob('preds/'+uid+'.npy')
        native=np.load(produced,allow_pickle=False)
        assert native.ndim==2 and native.shape[1]==cfg['data']['max_speakers'] and np.isfinite(native).all()
        record=dict(uid=uid,raw_sha256=row['sha256'],pcm_8k_wav_sha256=sha(work/(uid+'.wav')),
                    native_npy=str(produced.relative_to(out)),native_npy_sha256=sha(produced),native_shape=list(native.shape))
        first_file=previous/(uid+'.npy')
        if args.figure3_prefix:
            record.update(prefix_seconds=seconds,**prefix_sources[uid])
            full=full_directory/original[uid]['native_npy']
            assert sha(full)==original[uid]['native_npy_sha256']
            reference=np.load(full,allow_pickle=False)[:len(native)]
            assert native.shape==reference.shape==(seconds*10,cfg['data']['max_speakers'])
            changes=np.nonzero(np.any((native>0)!=(reference>0),axis=1))[0].tolist()
            record.update(full_inference_logits_sha256=sha(full),changed_decision_frames=changes,
                          changed_decisions=int(np.count_nonzero((native>0)!=(reference>0))))
        elif corpus == 'ami' and args.channel == 'ihm' and first_file.is_file():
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
    if args.figure3_prefix:
        score.update(prefix_seconds=seconds,scope='Original-audio prefix diagnostic on the published Figure 3 clock')
    save(out/'score.json',score)
    print(score,flush=True)
