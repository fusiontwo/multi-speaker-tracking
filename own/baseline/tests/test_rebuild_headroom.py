import json
from pathlib import Path
import sys

from scripts import gpu_headroom


def test_native_interpreter_and_nemo_child_keep_their_arguments():
    argv = ["env", "HF_HUB_OFFLINE=1", "/bin/python3", "-u", "-m", "baselines.diarizen.run", "--flag"]
    expected = [*argv[:4], str(Path(gpu_headroom.__file__).with_name("capped_torch.py").resolve()), *argv[4:]]
    assert gpu_headroom.capped_command(argv) == expected
    coordinator = [sys.executable, "-m", "baselines.nemotron3_diarization.evaluate_nemo", "model"]
    assert gpu_headroom.capped_command(coordinator) == coordinator


def test_patse_training_uses_admitted_allocator_in_both_bootstrap_forms():
    cap = str(Path(gpu_headroom.__file__).with_name("capped_torch.py").resolve())
    interp = ["env", "CUBLAS_WORKSPACE_CONFIG=:4096:8", "env", "PYTHONPATH=deps", sys.executable, "-u"]
    calls = [
        ["-c", "import runpy;runpy.run_module('scripts.train_patse_dialogue_loss')", "weights"],
        ["-c", "import runpy,sys;runpy.run_module(sys.argv.pop(1))", "scripts.patse_offline_sources", "index"],
        ["-m", "scripts.patse_offline_sources", "index"],
    ]
    for call in calls:
        assert gpu_headroom.capped_command([*interp, *call]) == [*interp, cap, *call]


def test_low_disk_defers_a_cpu_job_before_start(monkeypatch, tmp_path):
    marker = tmp_path / "started"
    def low_disk():
        return {"ram": 16 * gpu_headroom.GIB, "disk": gpu_headroom.DISK_RESERVE - 1}
    monkeypatch.setattr(gpu_headroom, "host_headroom", low_disk)
    assert gpu_headroom.main(["--cpu", "/usr/bin/touch", str(marker)]) == 75
    assert not marker.exists()


def test_running_job_stops_if_memory_drops(monkeypatch, capsys):
    states = iter([16, 11])
    def changing_memory():
        return {"ram": next(states) * gpu_headroom.GIB, "disk": gpu_headroom.DISK_RESERVE + 1}
    monkeypatch.setattr(gpu_headroom, "host_headroom", changing_memory)
    assert gpu_headroom.main(["--cpu", "/usr/bin/sleep", "20"]) == 75
    result = json.loads(capsys.readouterr().err)
    assert result["stopped_for"] == "ram available below reserve"
    assert result["child_exit"] < 0


def test_whisper_defers_before_model_load_if_allocator_cannot_hold_weights(monkeypatch, capsys):
    class GPU:
        driver = type("Driver", (), {"nvmlShutdown": lambda self: 0})()
        def sample(self):
            return 8258 * gpu_headroom.MIB, 0
    monkeypatch.setattr(gpu_headroom, "Gpu", GPU)
    monkeypatch.setattr(gpu_headroom, "experiment_pressure", lambda: (0, 18*gpu_headroom.GIB))
    status = gpu_headroom.main([sys.executable, "-m", "scripts.mca_whisper_loader", "original", "output"])
    assert status == 75
    assert json.loads(capsys.readouterr().err)["required_torch_budget_MiB"] == 8192


def test_full_user_pressure_defers_memory_heavy_inference_before_import(monkeypatch, capsys):
    monkeypatch.setattr(gpu_headroom, "experiment_pressure", lambda: (20, 20*gpu_headroom.GIB))
    status = gpu_headroom.main(["--cpu", sys.executable, "-m", "baselines.spatiospectral_diarization.paper_libriwasn"])
    assert status == 75
    assert json.loads(capsys.readouterr().err)["user_full_psi_avg10"] == 20


def test_bounded_moss_defers_under_aggregate_load_before_cuda(monkeypatch, capsys):
    monkeypatch.setattr(gpu_headroom, "experiment_pressure", lambda: (0, 19*gpu_headroom.GIB))
    status = gpu_headroom.main([sys.executable, "-m", "evaluation.rebuild.aishell_long", "--audio-chunk-batch", "2"])
    assert status == 75
    assert json.loads(capsys.readouterr().err)["experiment_GiB"] == 19
