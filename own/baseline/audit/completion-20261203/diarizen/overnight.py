"""Resume native AISHELL4 workers with recording-, input- and environment-bound batch receipts."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[1] / 'diarizen-v2-followup'
sys.path.insert(0, str(NATIVE))
import full_meeting as suite


def cached_infer(regfile, uid, side, attempt):
    import numpy as np
    import torch
    from diarizen.pipelines.inference import DiariZenPipeline
    import full_infer

    reg = suite.load(regfile)
    row, = [r for r in reg['rows'] if r['uri'] == uid]
    cache = attempt.parent / 'batch-cache'
    cache.mkdir(exist_ok=True)
    signature = dict(reg=suite.sha(regfile), python=sys.executable, torch=str(torch.__version__),
                     pcm=row['pcm_float32_sha256'], uid=uid, side=side, wrapper=suite.sha(__file__),
                     native=suite.sha(NATIVE / 'full_infer.py'))
    identity = cache / 'identity.json'
    if identity.exists():
        assert suite.load(identity) == signature
    else:
        suite.save(identity, signature)
    prior = attempt.parent / 'attempt-1796308049707069802'
    historic = []
    if uid == 'L_R003S03C02' and side == 'release':
        runtime = suite.load(prior / 'runtime.json')
        assert runtime['reg_sha256'] == signature['reg'] and runtime['decoded_float32_sha256'] == signature['pcm']
        assert runtime['uri'] == uid and runtime['side'] == side and runtime['torch_runtime'] == signature['torch']
        assert suite.load(prior / 'progress.json')['stage'] == 'embeddings'
        historic = sorted(prior.glob('powerset-*.npy'))
        assert len(historic) == 45
        assert [p.name for p in historic] == [f'powerset-{i:04d}.npy' for i in range(len(historic))]
    counts = dict(seg=0, emb=0)
    restored = dict(seg=0, emb=0)
    verified = set()

    def memo(stage, args, fn):
        index = counts[stage]
        counts[stage] += 1
        signatures = []
        for t in args:
            arr = t.detach().cpu().contiguous().numpy()
            signatures.append([list(arr.shape), str(arr.dtype), hashlib.sha256(arr.tobytes()).hexdigest()])
        path = cache / f'{stage}-{index:04d}.npy'
        meta = path.with_suffix('.json')
        if meta.exists():
            record = suite.load(meta)
            assert record['inputs'] == signatures and record['sha256'] == suite.sha(path)
            value = np.load(path, allow_pickle=False)
            restored[stage] += 1
        else:
            if stage == 'seg' and historic:
                value = np.load(historic[index], allow_pickle=False)
                assert value.shape[0] == args[0].shape[0]
                if index in (0, len(historic)-1):
                    np.testing.assert_array_equal(fn().detach().numpy(), value)
                    verified.add(index)
            else:
                result = fn()
                value = result.detach().cpu().numpy() if stage == 'seg' else np.asarray(result)
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
                np.save(f, value, allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name, path)
            suite.save(meta, dict(inputs=signatures, sha256=suite.sha(path)))
        return torch.from_numpy(value) if stage == 'seg' else value

    original_init = DiariZenPipeline.__init__
    def attach(p, *args, **kwargs):
        original_init(p, *args, **kwargs)
        model = p._segmentation.model
        forward = model.forward
        def seg(wave, *args, **kwargs):
            assert not args and not kwargs
            return memo('seg', [wave], lambda: forward(wave))
        model.forward = seg
        typ = type(p._embedding)
        original_emb = typ.__call__
        def emb(instance, waveform, masks):
            return memo('emb', [waveform, masks], lambda: original_emb(instance, waveform, masks=masks))
        typ.__call__ = emb
    DiariZenPipeline.__init__ = attach
    full_infer.infer(regfile, uid, side, attempt)
    if historic:
        assert counts['seg'] == len(historic)
        for p in [*historic, prior/'hard_activity.npy', prior/'filtered_activity.npy']:
            assert suite.sha(p) == suite.sha(attempt / p.name)
    suite.save(attempt/'batch-origin.json', dict(identity=signature, counts=counts, restored=restored,
               historical_segmentation=len(historic), boundary_checks_this_attempt=sorted(verified),
               historical_embeddings_restored=0))


def main():
    if sys.argv[1] == 'run':
        suite.WORKER = Path(__file__).resolve()
        with (suite.OUT/'job.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            suite.run()
    elif sys.argv[1] == 'compare':
        import full_infer
        full_infer.compare(Path(sys.argv[2]))
    else:
        cached_infer(Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]))


if __name__ == '__main__':
    main()
