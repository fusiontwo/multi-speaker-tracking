"""Compare the resumed on-demand transport and native local-file mixing on identical seeds."""
import json
from pathlib import Path
import tempfile
import time
import torch
from baselines.spatialnet.verified_source import recovered_datasets
from baselines.spatialnet.system import SpatialSystem,paper_config
from baselines.spatialnet.training import train_batch
from scripts.validate_spatialnet_streaming import LocalFiles
from data_loaders.libricss import LibriCSSDataset
from evaluation.io import digest

CFG=Path('configs/spatialnet_recovered_original.json')


def main():
    start=time.monotonic()
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train,dev,audit=recovered_datasets(json.loads(CFG.read_text()))
    previous=json.loads(Path('results/metrics/spatialnet_full_source_local/asset_audit.json').read_text())
    for key in ['train_source_files','dev_source_files','train_speakers','dev_speakers','speech_inventory_sha256','noise_files','rir_settings','epoch_mixtures','validation_mixtures']:
        if audit[key]!=previous[key]:
            raise ValueError('Changed training/evaluation source '+key)
    records=[]
    mixtures=[]
    targets=[]
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        local=LibriCSSDataset.__new__(LibriCSSDataset)
        local.__dict__.update(train.__dict__)
        local.uttrs=LocalFiles(train.uttrs,tmp,'.flac')
        local.rirs=LocalFiles(train.rirs,tmp,'.npz')
        for i in range(3):
            seed=next(s for s in range(2026,2200) if len(train.uttrs.selected_indices(s))==i+1)
            x,y,meta=train[(i,seed)]
            xx,yy,other=local[(i,seed)]
            if not torch.equal(x,xx) or not torch.equal(y,yy) or meta!=other or x.shape!=(7,64000):
                raise ValueError('Mixture or source supervision changed')
            records.append(dict(seed=seed,speakers=i+1,mixture_shape=list(x.shape),targets_shape=list(y.shape),equal=True))
            mixtures.append(x);targets.append(y[:,0])
    net=SpatialSystem(paper_config('small',True)).cuda()
    optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    step=train_batch(net,optimizer,torch.stack(mixtures[:2]),torch.stack(targets[:2]),'cuda')
    result=dict(status='verified_full_source_streaming_transport_and_original_mixer',config_sha256=digest(CFG),mixtures=records,
        source_hashes={p:digest(p) for p in ['baselines/spatialnet/verified_source.py','baselines/spatialnet/streaming_data.py',
            'scripts/validate_recovered_mixer.py','scripts/validate_spatialnet_streaming.py','vendor/nbss/data_loaders/libricss.py','vendor/nbss/generate_rirs.py']},
        reads=train.uttrs.read_counts,step=step,seconds=time.monotonic()-start,
        original_paper_reproduction=False,full_training_completed=False)
    Path('results/logs/spatialnet_recovered_mixer_parity.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
