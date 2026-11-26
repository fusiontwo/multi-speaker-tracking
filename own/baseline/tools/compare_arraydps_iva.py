"""Compare the released Gaussian IVA initialization with the authors' spatial IVA demos."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
from omegaconf import OmegaConf
import soundfile as sf
import torch

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
SRC = ROOT / 'src/arraydps-equations'

REV = '11473a599130de39069f90e99d326e3cce560686'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def align(ref, estimates):
    pairs = {}
    for i, a in enumerate(ref.astype(np.float64)):
        for j, b in enumerate(estimates.astype(np.float64)):
            gain = float(a @ b / (b @ b))
            pairs[i, j] = dict(author_source=i+1, estimated_source=j+1, gain=gain,
                               correlation=float(np.corrcoef(a, b)[0, 1]),
                               relative_rms_after_gain=float(np.linalg.norm(a-gain*b)/np.linalg.norm(a)))
    order = min(permutations(range(len(ref))), key=lambda p: sum(pairs[i,j]['relative_rms_after_gain'] for i,j in enumerate(p)))
    return [pairs[i,j] for i,j in enumerate(order)]


def main():
    sys.path.insert(0, str(SRC))
    from src.sampler_spatial_v1_reverb_iva_8kHz import Sampler
    p = argparse.ArgumentParser()
    p.add_argument('--count', type=int, choices=range(1,6), default=5, help='Number of released examples per speaker count.')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    author = ROOT/'data/arraydps/author-spatial'
    with urlopen(f'https://api.github.com/repos/ArrayDPS/ArrayDPSDemo/git/trees/{REV}?recursive=1', timeout=30) as stream:
        tree = json.load(stream)
    assert not tree['truncated']
    blobs = {e['path']: e for e in tree['tree'] if e['type']=='blob'}
    matches = json.loads((BASE/'evidence/inputs/arraydps-spatial-controls.json').read_text())['demos']
    torch.set_num_threads(1)
    items = []
    for row in matches:
        speakers, index = row['speakers'], row['author_index']
        if index >= args.count:
            continue
        folder = ROOT/f'data/arraydps/merl-{speakers}mix-test'/f"{row['merl_index']:04d}"
        spec = json.loads((folder/'manifest.json').read_text())
        source = folder/'mix.flac'
        assert spec['id']==row['merl_id'] and sha(source)==spec['files']['mix']['sha256']
        audio, sr = sf.read(str(source), dtype='float32', always_2d=True)
        assert audio.shape==(row['length'],4) and sr==8000
        directory = 'demo_results/IVA/4ch_spatialwsj' if speakers==2 else 'demo_results_3spk/IVA'
        gold, paths = [], []
        for k in range(1,speakers+1):
            rel = f'{directory}/sample_{index}/s{k}.wav'
            path = author/rel
            if not path.is_file():
                with urlopen(f'https://raw.githubusercontent.com/ArrayDPS/ArrayDPSDemo/{REV}/{rel}',timeout=30) as stream:
                    data = stream.read()
                assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==blobs[rel]['sha']
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(data)
            data = path.read_bytes()
            assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==blobs[rel]['sha']
            a, rate = sf.read(str(path),dtype='float32')
            assert a.shape==(len(audio),) and rate==sr
            gold.append(a)
            paths.append(dict(file=rel, git_blob=blobs[rel]['sha'], sha256=sha(path)))
        cfg = OmegaConf.load(SRC/'conf/conf_libritts_unet1d_attention_8k.yaml')
        iva = Sampler(None,None,cfg,n_spks=speakers,n_ch=4).IVA
        waveform = torch.from_numpy(audio.T.copy())[None]
        results = {}
        for name, pad in [('standalone',0), ('diffusion_input',(1<<(len(audio)-1).bit_length())-len(audio))]:
            with torch.no_grad():
                out = iva(torch.nn.functional.pad(waveform,(0,pad)))[0,:,:len(audio)].numpy()
            assert np.isfinite(out).all()
            results[name] = dict(pad_frames=pad, output_sha256=hashlib.sha256(out.tobytes()).hexdigest(),
                                 matched=align(np.stack(gold),out))
        items.append(dict(merl_index=row['merl_index'], author_index=index, speakers=speakers,
                          mixture_sha256=sha(source), author_files=paths, comparisons=results))
        print(speakers,index,{k:[round(s['correlation'],6) for s in v['matched']] for k,v in results.items()},flush=True)
    args.output.write_text(json.dumps(dict(author_revision=REV, iva_source_sha256=sha(SRC/'src/IVA.py'),
        torch_version=torch.__version__, notes="Publisher labels the outputs as the IVA baseline. The diffusion input additionally uses power-of-two padding.",
        items=items),indent=2)+'\n')


if __name__=='__main__':
    main()
