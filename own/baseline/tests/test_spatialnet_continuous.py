import torch

from baselines.spatialnet.continuous import stitch
from baselines.spatialnet.system import SpatialSystem,paper_config


def test_dev_separator_thread_count_after_skip(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    import soundfile as sf
    from evaluation.io import digest
    from experiments import spatialnet_intermediate_dev as dev

    path = tmp_path / 'input.wav'
    sf.write(path, np.zeros((160, 7), dtype='float32'), 16000)
    example = dict(path=path, audio_sha256=digest(path), frames=160)
    observed = []

    class ReachedSeparator(Exception):
        pass

    def inspect_threads(*args, **kwargs):
        observed.append(torch.get_num_threads())
        raise ReachedSeparator

    monkeypatch.setattr(dev, 'stitch', inspect_threads)
    previous = torch.get_num_threads()
    try:
        for start in (0, 32):
            torch.set_num_threads(1)
            with pytest.raises(ReachedSeparator):
                dev.evaluate(None, [example], {}, tmp_path / 'group.json', start)
        assert observed == [3, 4]
    finally:
        torch.set_num_threads(previous)


def test_estimate_only_permutation_and_uneven_tail():
    t=torch.arange(97,dtype=torch.float32)
    audio=torch.stack([t+1,3*t+7])
    calls=[]
    def infer(x):
        calls.append(1)
        return x if len(calls)%2 else x.flip(1)
    output,chunks=stitch(audio,infer,sample_rate=10)
    torch.testing.assert_close(output,audio,rtol=0,atol=0)
    assert chunks[1]['permutation']==[1,0]
    assert chunks[-1]['right_padding_samples']==3


def test_short_input_and_silent_stream_are_preserved():
    audio=torch.stack([torch.arange(17,dtype=torch.float32),torch.zeros(17)])
    result,rows=stitch(audio,lambda x:x,sample_rate=10)
    assert torch.equal(result,audio) and len(rows)==1


def test_source_aggregated_loss_handles_one_real_empty_stream():
    from models.io.loss import Loss,neg_sa_sdr
    loss=Loss(neg_sa_sdr,pit=True)
    ref=torch.tensor([[[1.,-2.,3.,-4.],[0.,0.,0.,0.]]])
    estimate=torch.tensor([[[.1,.2,.3,.4],[.9,-1.8,3.2,-3.8]]],requires_grad=True)
    measured,permutation,_=loss(estimate,ref)
    matched=estimate[:,[1,0]]
    eps=torch.finfo(ref.dtype).eps
    expected=-10*torch.log10((ref.square().sum((-1,-2))+eps)/((matched-ref).square().sum((-1,-2))+eps))
    torch.testing.assert_close(measured,expected.mean())
    assert permutation.tolist()==[[1,0]]
    measured.backward();assert torch.isfinite(estimate.grad).all()


def test_paper_frequency_time_kernel_order_and_full_large_size():
    config=paper_config('large')
    assert config['architecture']['kernel_size']==[3,5]
    assert config['architecture']['num_layers']==12
    with torch.device('meta'):
        model=SpatialSystem(config)
    assert sum(p.numel() for p in model.parameters())>7_000_000
