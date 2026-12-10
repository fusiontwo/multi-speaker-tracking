"""AMI headset mix evaluation using LS-EEND's validation loader, model.test and gen_ref."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import h5py
import hyperpyyaml
import numpy as np
import soundfile as sf
import torch

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
SOURCE = ROOT / 'src/lseend/LS-EEND'
sys.path.insert(0, str(SOURCE))
from datasets.diarization_dataset_on_the_fly import KaldiDiarizationDataset
from metrics import gen_ref, DiarizationErrorRate
from streaming_infer_dia import OnlineConformerRetentionDADiarization


def prepare(folder, rows, dataset, split):
    tables = {name: [] for name in ('segments','utt2spk','wav.scp','reco2dur')}
    for row in rows:
        uri = row['session']
        audio = dataset / row['file']
        assert hashlib.sha256(audio.read_bytes()).hexdigest() == row['sha256']
        wav = folder / (uri + '.wav')
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-i',str(audio),
                        '-af','aresample=8000:resampler=soxr','-c:a','pcm_s16le',str(wav)],check=True)
        info = sf.info(wav)
        assert info.channels == 1 and info.samplerate == 8000
        tables['wav.scp'].append(f'{uri} {wav}')
        tables['reco2dur'].append(f'{uri} {info.frames/8000:.8f}')
        ref = Path(row['ref']) if 'ref' in row else ROOT / 'src/ami/only_words/rttms' / split / (uri+'.rttm')
        if 'reference_sha256' in row:
            assert hashlib.sha256(ref.read_bytes()).hexdigest() == row['reference_sha256']
        for idx,line in enumerate(ref.read_text().splitlines()):
            fields = line.split()
            key = f'{uri}-{idx}'
            end = Decimal(fields[3]) + Decimal(fields[4])
            tables['segments'].append(f'{key} {uri} {fields[3]} {end}')
            tables['utt2spk'].append(f'{key} {fields[7]}')
    for name, lines in tables.items():
        (folder / name).write_text('\n'.join(lines)+'\n')


def validation_set(folder, d):
    feat = d['feat']
    return KaldiDiarizationDataset(data_dir=str(folder),data_type='val',chunk_size=d['val_chunk_size'],
        chunk_step=d['val_chunk_step'],context_size=d['context_recp'],input_transform=d['feat_type'],
        frame_size=feat['win_length'],frame_shift=feat['hop_length'],subsampling=d['subsampling'],
        rate=feat['sample_rate'],label_delay=d['label_delay'],n_speakers=d['num_speakers'],
        use_last_samples=d['use_last_samples'],shuffle=d['shuffle'])


def load_model(cfg):
    d = cfg['data']
    net = OnlineConformerRetentionDADiarization(n_speakers=d['num_speakers'],
        in_size=(2*d['context_recp']+1)*d['feat']['n_mels'],**cfg['model']['params']).eval()
    raw = torch.load(ROOT/'models/lseend/ami.ckpt',map_location='cpu')
    params = {k.removeprefix('model.').replace('dec.attractor_decoder.layers.','dec.layers.'):v for k,v in raw.items()}
    net.load_state_dict(params,strict=True)
    return net


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--split',choices=['test','dev'],default='test')
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    dataset=ROOT/'data'/('ami' if args.split=='test' else 'ami-dev')
    rows = [r for r in json.loads((dataset/'manifest.json').read_text()) if r['channel']=='ihm']
    assert len(rows)==(16 if args.split=='test' else 18)
    assert {r['session'] for r in rows}==set((ROOT/'src/ami/lists'/(args.split+'.meetings.txt')).read_text().split())
    if args.pilot:
        rows = [min(rows, key=lambda r:r['frames'])]
    prepare(dest, rows, dataset, args.split)
    with (SOURCE/'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml').open() as f:
        cfg = hyperpyyaml.load_hyperpyyaml(f)
    d = cfg['data']
    d['val_data_dir'] = str(dest)
    test = validation_set(dest, d)
    assert len(test)==len(rows) and d['label_delay']==0
    net = load_model(cfg)
    for i in range(len(test)):
        x,_,uri = test[i, cfg['training']['seed']]
        print('inference',uri,tuple(x.shape),flush=True)
        with torch.inference_mode():
            pred,_,_ = net.test([x],[len(x)],d['max_speakers']+2)
        scores = pred[0][:,1:-1].numpy()
        np.save(dest/(uri+'.npy'),scores)
        with h5py.File(dest/(uri+'.h5'),'w') as h:
            h['T_hat'] = 1 / (1 + np.exp(-scores))
    metric = DiarizationErrorRate(collar=0,skip_overlap=False)
    gen_ref(cfg,str(dest),metric,threshold=0.5,median=1)
    (dest/'score.json').write_text(json.dumps({'DER_percent':float(abs(metric))*100,
        'components':{k:float(v) for k,v in metric.accumulated_.items()}},indent=2)+'\n')


if __name__ == '__main__':
    run()
