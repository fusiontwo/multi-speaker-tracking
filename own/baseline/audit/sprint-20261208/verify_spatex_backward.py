"""Check both native backward runs against the earlier Adam 750 data loader and the repeat control."""
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def render_inputs():
    import pyroomacoustics as pra
    import torch
    sys.path.insert(0,str(HERE))
    from spatex_rank_continuation import dataset, s

    reference = s.read(HERE/'spatex-rank-continuation.json')
    cfg = s.read(s.CFG)
    data = dataset.LibriSpeechTSEDataset(**cfg['train_data'],random_seed=cfg['random_seed'])
    data.set_epoch(reference['binding']['epoch'])
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    scene = reference['binding']['order'][0]
    def render(i):
        return dataset.array_agnostic_collate_fn([data[i]])['mixture']
    single = render(scene)
    control = s.read(HERE/'spatex-backward-scale-cpu.json')
    assert s.tensor_hash(single) == control['input_sha256']
    single_room_threads = pra.constants.get('num_threads')
    pra.constants.set('num_threads',1)
    torch.set_num_threads(2)
    original = render(scene)
    rows = []
    for batch in reference['results']['loss_first']['history']:
        for i,digest in zip(batch['ids'],batch['mixture_sha256'],strict=True):
            wave = original if i==scene else render(i)
            assert s.tensor_hash(wave)==digest
            rows.append(dict(scene=i,sha256=digest))
    delta = original.double()-single.double()
    assert [r['scene'] for r in rows]==reference['binding']['order']
    s.dump(HERE/'spatex-render-inputs.json',dict(single_room_threads=single_room_threads,single_torch_threads=1,
           archived_room_threads=1,archived_torch_threads=2,control_input=s.tensor_hash(single),
           first_scene=scene,max_abs_difference=float(delta.abs().max()),difference_l2_relative=float(
               delta.norm()/original.double().norm()),elements=original.numel(),different=int((delta!=0).sum()),
           reference_sha256=s.sha(HERE/'spatex-rank-continuation.json'),archived=rows))


def main():
    earlier = json.loads((HERE/'spatex-rank-continuation.json').read_bytes())
    rendered = json.loads((HERE/'spatex-render-inputs.json').read_bytes())
    assert rendered['reference_sha256'] == hashlib.sha256((HERE/'spatex-rank-continuation.json').read_bytes()).hexdigest()
    assert [(r['scene'],r['sha256']) for r in rendered['archived']] == [
        pair for b in earlier['results']['loss_first']['history'] for pair in zip(b['ids'],b['mixture_sha256'],strict=True)]
    refs = [v['history'][0] for v in earlier['results'].values()]
    checked = {}
    for receipt in ('cpu','cuda-first','cuda'):
        device = receipt.split('-')[0]
        current = json.loads((HERE/f'spatex-backward-scale-{receipt}.json').read_bytes())
        assert current['device'] == device and current['checkpoint'] == earlier['binding']['checkpoint']
        assert current['source'] == earlier['binding']['source']
        assert all(ref['ids'][0] == current['scene'] == rendered['first_scene'] for ref in refs)
        assert current['input_sha256'] == rendered['control_input']
        first,repeat,scaled = current['runs']
        assert [v['loss_divisor'] for v in (first,repeat,scaled)] == [1,1,8]
        assert current['amp_scale'] >= 1 and current['epoch'] == 2
        assert first['gradient_tensors'] > 0
        if device == 'cpu':
            assert all(first['loss'] == ref['loss'][0] for ref in refs)
        for row in (first,repeat,scaled):
            assert row['gradient_tensors'] == first['gradient_tensors']
            assert row['waveform_sha256'] == first['waveform_sha256']
            assert row['loss'] == first['loss']
            for v in row['relative_gradient_l2'].values():
                assert v is None or math.isfinite(v) and v >= 0
        assert all(v == 0 for v in repeat['relative_gradient_l2'].values())
        checked[receipt] = dict(checkpoint=current['checkpoint'],input_sha256=current['input_sha256'],
            loss=first['loss'], previous_cpu_loss=refs[0]['loss'][0], scale=current['amp_scale'],
            repeat_gradient_l2=repeat['relative_gradient_l2'], divided_gradient_l2=scaled['relative_gradient_l2'],
            nonfinite=[len(v['nonfinite_gradients']) for v in (first,repeat,scaled)],
            gradient_tensors=first['gradient_tensors'])
    print(json.dumps(checked,indent=2))


if __name__=='__main__':
    if sys.argv[1:] == ['--render']:
        render_inputs()
    else:
        main()
