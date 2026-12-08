"""Check the single-device fixed-four recipe against native CPU DDP and a forced restart."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'audit/spatex-resume-followup'))
import verify as recovery
sys.path[:0] = [str(recovery.OVERLAY), str(recovery.ROOT)]


def retain_first_gradient(folder):
    original = torch.optim.Adam.step
    def measured(optimizer, *args, **kwargs):
        path = folder/'first-gradients.pt'
        if not path.exists():
            grad = {i:p.grad.detach().clone() for i,p in enumerate(optimizer.param_groups[0]['params'])
                    if p.grad is not None}
            torch.save(grad, path)
        return original(optimizer, *args, **kwargs)
    torch.optim.Adam.step = measured


def skip_epoch_plot():
    from src.helpers import utils
    utils.save_graph = lambda *args, **kwargs: None


def native(rank, folder, rendezvous):
    skip_epoch_plot()
    from src.training import train
    from src.training import network_TACDeFTAN2 as net
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    import overlay
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + str(rendezvous), rank=rank, world_size=8)
    # The source only initializes distributed CUDA itself. Use its normal sampler, DDP training and reductions on CPU.
    def cpu_device(args):
        return False, True, rank, rank, 8, torch.device('cpu'), [], True, rank == 0
    def cpu_ddp(model, **kw):
        return DistributedDataParallel(model, find_unused_parameters=kw['find_unused_parameters'])
    overlay.apply_block_checkpointing()
    if rank == 0:
        retain_first_gradient(folder)
    forward = net.Net.forward
    def observed(model, *args, **kwargs):
        rng = hashlib.sha256(torch.get_rng_state().numpy()).hexdigest()
        out = forward(model, *args, **kwargs)
        if model.training:
            with (folder/f'rank-{rank}.jsonl').open('a') as stream:
                print(json.dumps(dict(rng=rng, output=hashlib.sha256(
                    out[0].detach().contiguous().numpy()).hexdigest(), loss=float(out[1].detach()))), file=stream)
        return out
    net.Net.forward = observed
    sys.argv = ['train.py', str(folder)]
    path = Path(train.__file__)
    source = path.read_text()
    for before, after in [('= setup_distributed(args)', '= cpu_device(args)'), ('model = DDP(', 'model = cpu_ddp(')]:
        assert source.count(before) == 1
        source = source.replace(before, after)
    exec(compile(source, str(path), 'exec'), dict(__name__='__main__', __file__=str(path),
                                                  cpu_device=cpu_device, cpu_ddp=cpu_ddp))


def single(folder, interrupt, every='1'):
    skip_epoch_plot()
    retain_first_gradient(folder)
    publish = os.replace
    def after_first_save(src, dst):
        publish(src, dst)
        if interrupt and Path(dst) == folder/'mid-epoch.pt':
            os.kill(os.getpid(), signal.SIGKILL)
    os.replace = after_first_save
    os.environ.update(SPATEX_CHECKPOINT_EVERY_STEPS=every, SPATEX_SEGMENT_EPOCHS='0')
    recovery.train(folder, 0, '', 0, '', 1)


def main():
    cfg = recovery.config()
    # Nine real recordings exercise the native eight-rank sampler's padded second group.
    cfg.update(epochs=0, eval_batch_size=8, gradient_accumulation_steps=8, batch_size=8, single_device_ddp_ranks=8)
    cfg['val_data']['num_samples'] = 8
    result = dict(world_size=8, training_recordings=9, validation_recordings=8,
                  seconds_per_scene=cfg['train_data']['segment_len'])
    with tempfile.TemporaryDirectory(prefix='spatex-ddp-') as directory:
        work = Path(directory)
        normal, resumed, distributed = (work/k for k in ('normal','resumed','distributed'))
        for p in (normal,resumed,distributed):
            p.mkdir()
            params = dict(cfg)
            if p == distributed:
                params.pop('single_device_ddp_ranks')
                params['gradient_accumulation_steps'] = 1
            (p/'config.json').write_text(json.dumps(params))
        def run(args, code=0):
            path = work/'last.log'
            with path.open('w') as log:
                rc = subprocess.run([sys.executable, '-IB', __file__, *map(str,args)], stdout=log,
                                    stderr=subprocess.STDOUT).returncode
            if rc != code:
                raise RuntimeError(f'Child returned {rc}, expected {code}\n' + path.read_text()[-5000:])
        run(['single',normal])
        run(['interrupt',resumed], -signal.SIGKILL)
        partial = recovery.read_ckpt(resumed/'mid-epoch.pt')
        assert (partial['next_batch'], partial['global_step'], len(partial['replica_rng'])) == (8,1,8)
        result['saved_order'] = partial['order']
        del partial
        run(['single',resumed])
        original = recovery.read_ckpt(normal/'0.pt')
        restarted = recovery.read_ckpt(resumed/'0.pt')
        sections = recovery.compare(original,restarted)
        assert all(v['different_leaves'] == 0 for v in sections.values())
        result['restart_sections'] = sections
        del restarted
        traces = [list(map(json.loads,(folder/'trace.jsonl').read_text().splitlines())) for folder in (normal,resumed)]
        assert traces[0] == traces[1] and len(traces[0]) == 24
        result['bit_identical_train_and_val_calls_after_restart'] = len(traces[0])
        train_rows = [r for r in traces[0] if r['train']]
        assert len(train_rows) == 16
        run(['ddp',distributed,work/'rendezvous'])
        by_rank = [list(map(json.loads,(distributed/f'rank-{rank}.jsonl').read_text().splitlines())) for rank in range(8)]
        ddp_rows = [r for group in zip(*by_rank,strict=True) for r in group]
        assert len(ddp_rows) == len(train_rows)
        result['matching_dropout_states'] = sum(r['torch_rng_sha256'] == d['rng'] for r,d in zip(train_rows,ddp_rows))
        result['first_group_exact_outputs'] = sum(r['output_sha256'] == d['output'] for r,d in zip(train_rows[:8],ddp_rows[:8]))
        result['max_loss_difference'] = max(abs(r['loss']-d['loss']) for r,d in zip(train_rows,ddp_rows))
        assert result['first_group_exact_outputs'] == 8 and result['matching_dropout_states'] == 16
        ddp = recovery.read_ckpt(distributed/'0.pt')
        a, b = original['model_state_dict'], ddp['model_state_dict']
        assert a.keys() == b.keys()
        counts = [k for k in a if k.endswith('num_batches_tracked')]
        assert len(counts) == 4 and all(int(a[k]) == int(b[k]) == 2 for k in counts)
        result['batchnorm_updates'] = {k:int(a[k]) for k in counts}
        diff = sum((a[k].double()-b[k].double()).square().sum() for k in a)
        scale = sum(b[k].double().square().sum() for k in b)
        result['weights_relative_l2'] = float((diff/scale).sqrt())
        ga,gb = [recovery.read_ckpt(folder/'first-gradients.pt') for folder in (normal,distributed)]
        assert ga.keys() == gb.keys()
        err = sum((ga[k].double()-gb[k].double()).square().sum() for k in ga)
        denom = sum(gb[k].double().square().sum() for k in gb)
        result['first_gradient_relative_l2'] = float((err/denom).sqrt())
        assert result['first_gradient_relative_l2'] < 1e-6
        assert result['weights_relative_l2'] < 1e-4 and result['max_loss_difference'] < 1e-4, result
        assert set(int(v['step']) for v in ddp['optim_state_dict']['state'].values()) == {2}
        result['local_and_ddp_optimizer_steps'] = 2
    (HERE/'spatex-replica-resume.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='restart_sections'}))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == 'ddp':
        import torch.multiprocessing as mp
        torch.set_num_threads(1)
        mp.start_processes(native, args=(Path(sys.argv[2]),Path(sys.argv[3])), nprocs=8, start_method='fork')
    else:
        single(Path(sys.argv[2]), sys.argv[1] == 'interrupt', sys.argv[3] if len(sys.argv)>3 else '1')
