import pytest
import torch

from baselines.patse.session_inference import chunk_plan,extract_session


def test_patse_midpoint_plan_covers_real_samples_once():
    for length in [1,63999,64000,64001,87200,160000,160001]:
        plan=chunk_plan(length,64000,32000)
        coverage=torch.zeros(length,dtype=torch.int32)
        for row in plan:
            assert row['start']<=row['keep_start']<row['keep_end']<=row['real_end']
            coverage[row['keep_start']:row['keep_end']]+=1
        assert torch.all(coverage==1)


def test_patse_target_order_and_tail_are_preserved_by_direct_concatenation():
    class Probe(torch.nn.Module):
        sample_rate=10
        def forward(self,x,phase):
            return x[:,0]*phase[:,0,0,None]
    model=Probe().eval()
    x=torch.stack([torch.arange(107.),-torch.arange(107.)])
    phases=torch.tensor([[[2.]],[[3.]]])
    output,metadata=extract_session(model,x,phases,seam_policy='midpoint_cut_with_zero_tail_padding')
    torch.testing.assert_close(output,torch.stack([2*x[0],3*x[0]]),rtol=0,atol=0)
    assert not metadata['permutation_alignment']
    assert metadata['chunks'][-1]['right_padding']>0
    with pytest.raises(ValueError,match='explicit'):
        extract_session(model,x,phases,seam_policy='unspecified')


def test_dialogue_loss_gradient_uses_pure_silence_and_pure_speech_windows():
    from baselines.patse.components import activity_aware_loss
    from scripts.train_patse_dialogue_loss import estimate_dialogue

    class Gain(torch.nn.Module):
        sample_rate = 10

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.75))

        def forward(self, wave, phase):
            return self.weight * wave[:, 0] * phase[:, 0, 0, None]

    model = Gain()
    x = torch.ones((2, 105))
    phase = torch.ones(1, 1)
    silence = torch.arange(x.shape[-1]) < 48
    ref = (~silence).float()
    direct = model(x[None], phase[None])[0]
    expected = activity_aware_loss(direct, ref, silence, 1e-8)
    expected_gradient, = torch.autograd.grad(expected, model.weight)
    windowed = estimate_dialogue(model, x, phase)
    actual = activity_aware_loss(windowed, ref, silence, 1e-8)
    gradient, = torch.autograd.grad(actual, model.weight)
    torch.testing.assert_close(windowed, direct, rtol=0, atol=0)
    torch.testing.assert_close(gradient, expected_gradient)


def test_full_dialogue_pass_preserves_adam_rng_and_room_order_on_resume(tmp_path, monkeypatch):
    import json
    import sys
    import types
    from scripts import train_patse_dialogue_loss as training
    from baselines.patse import deterministic_pool
    from common.file_hash import sha256_file

    class Gain(torch.nn.Module):
        sample_rate = 10
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.75))

        def forward(self, wave, phase):
            return self.weight * wave[:, 0] * (1 + torch.rand_like(wave[:, 0]) * 0.01)

    class Audio:
        def render(self, scene, commit, cache):
            audio = torch.ones(2, 75)
            mask = torch.arange(75) < 25
            return audio, (~mask).float()[None], mask[None], torch.ones(1, 1, 1), {}

    fake = types.ModuleType("experiments.patse_recovered_training")
    fake.SceneAudio = Audio
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setattr(training, "configure", torch.manual_seed)
    monkeypatch.setattr(training, "rng_state", torch.get_rng_state)
    monkeypatch.setattr(training, "restore_rng", torch.set_rng_state)
    monkeypatch.setattr(training, "pretrained_backbone_model", lambda device: (Gain(), None))
    monkeypatch.setattr(training, "tensors", lambda scene, raw, model, device: raw)
    monkeypatch.setattr(deterministic_pool, "install", lambda: None)
    monkeypatch.setattr(training, "ROOT", tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(dns_commit="probe")))
    monkeypatch.setattr(training, "CONFIG", config)
    scenes = tmp_path / "scenes.jsonl"
    scenes.write_text("\n".join(json.dumps(dict(split=split, session=name))
                                for split, name in [("train", "t0"), ("dev", "d"), ("train", "t1"), ("test", "e")]))
    (tmp_path / "plan.json").write_text(json.dumps(dict(plan_sha256=sha256_file(scenes))))
    model = Gain()
    parent = tmp_path / "milestone_71.pt"
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    torch.save(dict(state_dict=model.state_dict(), optimizer=opt.state_dict(), rooms=[dict(session="t0")]), parent)
    (tmp_path / "milestone_71.json").write_text(json.dumps(dict(checkpoint_sha256=sha256_file(parent))))

    def run(name, count):
        folder = tmp_path / name
        state = folder / "latest.pt"
        monkeypatch.setattr(sys, "argv", ["train", str(tmp_path), str(state), str(folder),
                                          "--train-rooms", str(count), "--strict-determinism", "--resumable-pass"])
        training.main()
        return torch.load(state, weights_only=True)

    both = run("continuous", 2)
    first = run("resumed", 1)
    # Recover the missing export if the process died after replacing the checkpoint.
    (tmp_path / "resumed/rooms_0001.json").unlink()
    resumed = run("resumed", 1)
    assert (tmp_path / "resumed/rooms_0001.json").is_file()
    assert (tmp_path / "resumed/completion.json").is_file()
    assert both["train_rooms"] == resumed["train_rooms"] == ["t0", "t1"]
    assert first["block"]["training"] + resumed["block"]["training"] == both["block"]["training"]
    assert torch.equal(both["state_dict"]["weight"], resumed["state_dict"]["weight"])
    assert torch.equal(both["rng"], resumed["rng"])
    for key, tensor in both["optimizer"]["state"][0].items():
        assert torch.equal(tensor, resumed["optimizer"]["state"][0][key])
