"""Check all five released WAV pairs for a matched MERL demo and its published ML choice when available."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
sys.path.insert(0,str(BASE/'recipes'))
from arraydps_spatial_score import audio, compare, digest
sys.path.insert(0,str(ROOT/'src/arraydps'))
from src.FCP import FCP_V1

REVISION = '11473a599130de39069f90e99d326e3cce560686'
REPO = 'ArrayDPS/ArrayDPSDemo'


def fetch(url):
    return subprocess.check_output(['curl', '--fail', '--silent', '--show-error', '--location', '--compressed',
                                    '--retry', '3', '--retry-all-errors', '--connect-timeout', '15',
                                    '--max-time', '60', url])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--channels',type=int,choices=(3,4),default=4)
    parser.add_argument('--author-index',type=int,choices=range(5),default=0)
    parser.add_argument('--with-local-trials', type=Path, help='Read the five newly inferred trial receipts for this MERL observation.')
    args = parser.parse_args()
    url = f'https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1'
    tree = json.loads(fetch(url))
    assert tree['sha'] == REVISION and not tree['truncated']
    blobs = {v['path']:v['sha'] for v in tree['tree'] if v['type']=='blob'}
    directory = ROOT/'data/arraydps/author-spatial'
    def get(rel):
        dest = directory/rel
        if not dest.exists():
            data = fetch(f'https://raw.githubusercontent.com/{REPO}/{REVISION}/{rel}')
            assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==blobs[rel]
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(data)
        data = dest.read_bytes()
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==blobs[rel]
        return dest
    page = get('index.html').read_text()
    prefix = f'demo_results/arraydps/{args.channels}ch_spatialwsj/sample_{args.author_index}/'
    linked = set()
    for row in re.findall(r'<tr\b[^>]*>(.*?)</tr>',page,re.I|re.S):
        if re.search(r'<b>\s*ArrayDPS-ML\s*</b>',row):
            linked.update(re.findall(re.escape(prefix)+r'trial_(\d)/s[12]\.wav',row))
    assert len(linked) <= 1
    if args.author_index == 0:
        assert len(linked) == (1 if args.channels==4 else 0)
    selected = int(linked.pop()) if linked else None
    roles = [(i,s) for i in range(5) for s in (1,2)]
    relative = [prefix+f'trial_{i}/s{s}.wav' for i,s in roles]
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = dict(zip(roles,pool.map(get,relative)))
    match = next(v for v in json.loads((BASE/'evidence/inputs/arraydps-spatial-controls.json').read_text())['demos']
                 if v['speakers']==2 and v['author_index']==args.author_index)
    idx = match['merl_index']
    data = ROOT/'data/arraydps/merl-2mix-test'/f'{idx:04d}'
    manifest = json.loads((data/'manifest.json').read_text())
    assert manifest['index']==idx and manifest['id']==match['merl_id'] and match['mix']['max_abs_pcm16']==0
    mix = audio(data,manifest['files']['mix'])
    mixture, rate = sf.read(data/manifest['files']['mix']['file'], dtype='float32', always_2d=True)
    assert rate == 8000 and mixture.shape[1] >= args.channels
    observation = torch.from_numpy(mixture[:,:args.channels].T.copy())[None]
    fcp = FCP_V1(n_fft=512, hop_length=64, win_length=512, lambda_reg=0.002,
                 n_frames_past=13, n_frames_future=0, fcp_epsilon=0.001)
    reference = np.stack([audio(data,manifest['files'][f's{s}']) for s in (1,2)])
    authors, local = [], []
    for i in range(5):
        waves = []
        for s in (1,2):
            wav,rate=sf.read(paths[i,s],dtype='float64')
            assert rate==8000 and wav.shape==mix.shape
            waves.append(wav)
        waves = np.stack(waves)
        snr = 10*np.log10((mix@mix+1e-12)/(np.sum((mix-waves.sum(axis=0))**2)+1e-12))
        # separate.py exports virtual sources and selects by SNR after FCP.
        with torch.no_grad():
            _, images = fcp(torch.from_numpy(waves.astype('float32'))[None], observation)
            rendered = images[0,:,0,:]
            fcp_snr = float(fcp.calc_snr(observation[0,0], rendered.sum(0)))
        authors.append(dict(trial=i,wav_sha256=[digest(paths[i,s]) for s in (1,2)],subtype=sf.info(paths[i,1]).subtype,
                            reconstruction_snr_dB=float(snr),peaks=np.abs(waves).max(axis=1).tolist(),
                            after_fcp=dict(reconstruction_snr_dB=fcp_snr, **compare(reference,rendered.numpy().astype('float64'))),
                            **compare(reference,waves)))
        if args.with_local_trials:
            folder = args.with_local_trials/f'{idx:04d}'/f'trial{i}'
            row = json.loads((folder/'recordings.json').read_text())
            with np.load(folder/'reference_channel.npz') as archive:
                estimates = archive['estimates']
            assert hashlib.sha256(estimates.tobytes()).hexdigest()==row['estimates_sha256']
            assert row['steps']==400 and row['mixture_sha256']==manifest['files']['mix']['sha256']
            assert row['channels']==list(range(1,args.channels+1))
            local.append(dict(trial=i,receipt_sha256=digest(folder/'recordings.json'),seed=row['seed'],
                              reconstruction_snr_dB=row['reconstruction_snr'],**compare(reference,estimates.astype('float64'))))
    result = dict(channels=list(range(1,args.channels+1)),author_revision=REVISION,author_page_sha256=digest(directory/'index.html'),
        merl_index=idx,merl_id=manifest['id'],mixture_manifest_sha256=digest(data/'manifest.json'),
        published_ml_trial=selected,highest_reconstruction_snr_from_author_wavs=int(np.argmax([v['reconstruction_snr_dB'] for v in authors])),
        highest_reconstruction_snr_after_fcp=int(np.argmax([v['after_fcp']['reconstruction_snr_dB'] for v in authors])),
        fcp_sha256=digest(ROOT/'src/arraydps/src/FCP.py'),
        author_trials=authors,local_trials=local)
    if local:
        result['local_ml_trial']=int(np.argmax([v['reconstruction_snr_dB'] for v in local]))
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k not in ('author_trials','local_trials')},flush=True)


if __name__=='__main__':
    main()
