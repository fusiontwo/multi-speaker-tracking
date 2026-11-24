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
