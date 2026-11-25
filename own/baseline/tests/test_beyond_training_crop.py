import pytest
import torch
from baselines.beyond_der.data import training_crop


def test_empty_draw_stays_in_recording_and_preserves_future_random_draws():
    x = torch.arange(100)
    y = torch.zeros(100, 2)
    y[0, 1] = 1
    rng = torch.Generator().manual_seed(42)
    old = torch.Generator().manual_seed(42)
    offset = int(torch.randint(91, (), generator=old))
    assert offset > 0
    new_x, new_y, drawn, selected = training_crop(x, y, 10, rng, 'meeting')
    assert drawn == offset and selected == 0
    assert torch.equal(new_x, x[:10]) and torch.equal(new_y, y[:10])
    assert torch.equal(old.get_state(), rng.get_state())


@pytest.mark.parametrize('length', [50, 100, 200])
def test_valid_draw_keeps_original_window_and_rng(length):
    x = torch.arange(100)
    y = torch.ones(100, 2)
    rng = torch.Generator().manual_seed(40)
    old = torch.Generator().manual_seed(40)
    expected = int(torch.randint(101-length, (), generator=old)) if length<100 else 0
    xc, yc, drawn, selected = training_crop(x, y, length, rng, 'control')
    assert drawn == selected == expected
    assert torch.equal(xc, x[expected:expected+length]) and torch.equal(yc, y[expected:expected+length])
    assert torch.equal(rng.get_state(),old.get_state())


def test_entirely_unlabeled_recording_is_identified():
    with pytest.raises(ValueError, match='training recording: silent'):
        training_crop(torch.arange(50),torch.zeros(50,0),100,torch.Generator(),'silent')
