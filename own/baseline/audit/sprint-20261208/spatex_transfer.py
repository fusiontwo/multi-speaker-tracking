"""Measure retention of released direction selectivity during fixed-array single-target training."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / 'resolution-20261207'))
from spatex_crossed_scenes import ds, f, s


@torch.inference_mode()
def evaluate(model, scenes):
    model.eval()
    results = []
    for index, scene in enumerate(scenes):
        for level in (None, -9, 9):
            batch, images = f.batch(scene, 0, level or 0, level is None, False)
            mix, _, en, _, mask, xyz, _ = ds.unpack_batch(batch, 'cpu')
            # Both target queries run on precisely the same physical mixture.
            score = []
            for cue in scene['cues'][:2]:
                out = model(mix, None, en, cue[None], mic_mask=mask, mic_xyz=xyz)
                wave = out[0, 0].double().numpy()
                score.append([float(f.si_snr(wave, ref)) for ref in images[:,0].double().numpy()])
            assert np.isfinite(score).all()
            chosen = np.argmax(score, axis=1)
            quiet = int(images[:2,0].double().square().mean(1).argmin())
            results.append(dict(scene=index, level=level, score=score, quiet=bool(chosen[quiet] == quiet),
                                joint=chosen.tolist() == [0,1]))
    return results


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(230)
    cfg = s.read(s.CFG)
    assert cfg['train_data']['n_mics']==4 and not cfg['train_data']['variable_n_mics']
    assert cfg['train_data']['subsets']==['train-clean-100'] and cfg['val_data']['subsets']==['dev-clean']
    f.overlay.apply_block_checkpointing()
    net = f.net.Net(**cfg['model_params']).cpu()
    weights = s.get_pt(s.TREE / 'checkpoints/spatex_variable.pt', s.RELEASE)['model_state_dict']
    net.load_state_dict(weights)
    train = ds.LibriSpeechTSEDataset(**cfg['train_data'], random_seed=cfg['random_seed'])
    train.set_epoch(1)
    opt = f.net.optimizer(net, **cfg['optim'])
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    losses = []
    tick = time.monotonic()
    for step in range(8):
        batches = [ds.array_agnostic_collate_fn([train[100+step*8+i]]) for i in range(8)]
        result = f.train.train_epoch_accumulated(net, torch.device('cpu'), opt, batches, None, None,
                    scaler=scaler, use_amp=False, accumulation_steps=8, grad_clip_norm=cfg['grad_clip_norm'],
                    is_main_process=False, fail_on_nonfinite=True)
        assert {int(v['step']) for v in opt.state.values()} == {step+1}
        losses.append(result['loss'])
    elapsed = time.monotonic()-tick
    path = f.OUT.parent/'sprint-transfer-8.pt'
    s.save_pt(path, dict(release=s.RELEASE, model=net.state_dict(), optimizer=opt.state_dict(),
                         updates=8, next_index=164, epoch=1, rng=torch.get_rng_state()))
    scenes = f.scene_table('validation', s.read(s.HERE/'preflight.json'))
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    trained = evaluate(net, scenes)
    net.load_state_dict(weights)
    release = evaluate(net, scenes)
    s.dump(HERE/'spatex-transfer.json', dict(cpu_train_seconds=elapsed, release_sha256=s.RELEASE,
           config_sha256=s.sha(s.CFG), checkpoint_sha256=s.sha(path), modified_updates=8, loss=losses,
           training_ids=list(range(100,164)), training_epoch=1, released=release, trained=trained))


if __name__=='__main__':
    main()
