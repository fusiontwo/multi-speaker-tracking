"""Test the placement of gradient averaging from the common fixed-four Adam 750 checkpoint."""
import json
import os
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = json.loads((HERE.parent/'resolution-20261207/spatex-source.json').read_bytes())
TREE = Path(SOURCE['source'])
os.environ['SPATEX_OFFICIAL_ROOT'] = str(TREE)
sys.path[:0] = [str(TREE),str(HERE),str(ROOT/'tools/spatex_fixed4_compat')]
from src.training import dataset, network_TACDeFTAN2, train
from replica_accumulation import InterleavedRanks, ReplicaState
from spatex_transfer import evaluate, f, s

ARMS = ('loss_first','gradient_mean')
STEPS = 8
EPOCH = 2


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for rel, digest in SOURCE['source_after'].items():
        assert s.sha(TREE/rel) == digest
    assert Path(dataset.__file__).resolve().is_relative_to(TREE.resolve())
    assert Path(network_TACDeFTAN2.__file__).resolve().is_relative_to(TREE.resolve())
    cfg = s.read(s.CFG)
    weights = s.read(HERE.parent/'completion-20261203/resources/training-costs.json')['fixed4']['epochs'][1]['checkpoint']
    parent = s.get_pt(Path(weights['path']),weights['sha256'])
    assert set(int(v['step']) for v in parent['optim_state_dict']['state'].values()) == {750}
    data = dataset.LibriSpeechTSEDataset(**cfg['train_data'], random_seed=cfg['random_seed'])
    data.set_epoch(EPOCH)
    sampler = InterleavedRanks(data,8,cfg['random_seed'])
    sampler.set_epoch(EPOCH)
    order = list(sampler)[:8*STEPS]
    assert len(set(order)) == 8*STEPS
    tmp = f.OUT.parent/'sprint-ddp-gradients'
    tmp.mkdir(exist_ok=True)
    f.overlay.apply_block_checkpointing()
    runs = {}
    epoch_seed = train._epoch_seed(cfg['random_seed'],EPOCH)
    rank_seeds = [train._process_seed(epoch_seed,i) for i in range(8)]
    binding = dict(checkpoint=weights['sha256'], config=s.sha(s.CFG), source=SOURCE['source_after'],
                   rank_replay=s.sha(ROOT/'tools/spatex_fixed4_compat/replica_accumulation.py'),
                   code=s.sha(Path(__file__)), epoch=EPOCH, order=order, dtype='float32', torch=str(torch.__version__))
    for arm in ARMS:
        net = network_TACDeFTAN2.Net(**cfg['model_params']).cpu().train()
        optimizer = network_TACDeFTAN2.optimizer(net,**cfg['optim'])
        replica = ReplicaState('cpu',rank_seeds,net)
        path = tmp/f'{arm}.pt'
        history = []
        if path.exists():
            saved = torch.load(path,weights_only=True,map_location='cpu')
            assert saved['binding'] == binding and saved['arm'] == arm
            net.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            replica.generators = saved['streams']
            history = saved['history']
            del saved
        else:
            net.load_state_dict(parent['model_state_dict'])
            # load_state_dict may retain CPU storage from the source dictionary.
            import copy
            optimizer.load_state_dict(copy.deepcopy(parent['optim_state_dict']))
        assert set(int(v['step']) for v in optimizer.state.values()) == {750+len(history)}
        runs[arm]=(net, optimizer, replica, path, history)
    del parent
    for step in range(min(len(runs[a][-1]) for a in ARMS), STEPS):
        ids = order[step*8:step*8+8]
        items = [dataset.array_agnostic_collate_fn([data[sid]]) for sid in ids]
        waveform_hashes = [s.tensor_hash(item['mixture']) for item in items]
        for arm, (net, opt, replica, path, history) in runs.items():
            if len(history)>step:
                assert history[step]['ids']==ids and history[step]['mixture_sha256']==waveform_hashes
                continue
            start = time.monotonic()
            opt.zero_grad(set_to_none=True)
            losses=[]
            for rank,item in enumerate(items):
                replica.begin(rank)
                mix,target,en,az,mask,xyz,_ = dataset.unpack_batch(item,'cpu')
                _,loss=net(mix,target,en,az,mic_mask=mask,mic_xyz=xyz,**dataset.model_auxiliary_kwargs(item,'cpu'))
                loss = loss.mean()
                losses.append(float(loss.detach()))
                (loss/8 if arm=='loss_first' else loss).backward()
                replica.finish(rank)
            if arm == 'gradient_mean':
                for p in net.parameters():
                    if p.grad is not None:
                        p.grad.div_(8)
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['grad_clip_norm'],error_if_nonfinite=True)
            opt.step()
            adam = 751+step
            assert {int(v['step']) for v in opt.state.values()} == {adam}
            history.append(dict(adam=adam, ids=ids, mixture_sha256=waveform_hashes, loss=losses,
                                preclip_l2=float(norm), seconds=time.monotonic()-start))
            opt.zero_grad(set_to_none=True)
            s.save_pt(path,dict(arm=arm,binding=binding,model=net.state_dict(),optimizer=opt.state_dict(),
                               streams=replica.generators,history=history))
            print(arm,adam,round(history[-1]['seconds'],2),flush=True)
    scenes=f.scene_table('validation',s.read(s.HERE/'preflight.json'))
    results={}
    for arm,(net,_,_,path,history) in runs.items():
        rows=evaluate(net,scenes)
        results[arm]=dict(checkpoint_sha256=s.sha(path),cpu_training_seconds=sum(r['seconds'] for r in history),
                          history=history,quiet=sum(r['quiet'] for r in rows if r['level'] is not None),
                          natural_joint=sum(r['joint'] for r in rows if r['level'] is None),rows=rows)
    assert not torch.cuda.is_initialized()
    s.dump(HERE/'spatex-rank-continuation.json',dict(binding=binding,development_scene_manifest=s.sha(s.HERE/'preflight.json'),
           results=results,official_training_steps=0))


if __name__=='__main__':
    main()
