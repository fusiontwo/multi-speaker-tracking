"""Compare complete-recording RTTMs with and without the local minibatch override."""
import hashlib
import json
from pathlib import Path
import tomllib
import wave


BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / ".artifacts").resolve()
UID = "00066"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_run(folder, model, expected_batch, audio_sha):
    command = json.loads((folder / "command.json").read_text())
    assert command[1:3] == ["recipes/ami.py", model]
    if expected_batch == 32:
        assert command[3] == "smoke" and "--diarizen-batch" not in command
        assert digest(Path(command[command.index("--smoke-file") + 1])) == audio_sha
        log = ROOT / "logs" / (folder.name + ".log")
        assert "'batch_size': 32" in log.read_text()
    else:
        assert command[3] == "msdwild" and command[command.index("--diarizen-batch") + 1] == "4"
    records = [r for r in json.loads((folder / "recordings.json").read_text()) if r["uri"] == UID]
    assert len(records) == 1 and records[0]["input_sha256"] == audio_sha
    output = folder / (UID + ".rttm")
    assert output.stat().st_size and digest(output) == records[0]["output_sha256"]
    return dict(command=command, batch_size=expected_batch, recording=records[0], rttm=str(output))


def main():
    audio = ROOT / "data/msdwild/raw_wav" / (UID + ".wav")
    audio_sha = digest(audio)
    with wave.open(str(audio)) as wav:
        frames, rate = wav.getnframes(), wav.getframerate()
    result = dict(uri=UID, input_sha256=audio_sha, frames=frames, sample_rate=rate,
                  duration_seconds=frames / rate, scope="One complete recording. No split score.", checkpoints={})
    for model in ("diarizen", "diarizen-v2"):
        config = ROOT / "models" / model / "config.toml"
        with config.open("rb") as source:
            assert tomllib.load(source)["inference"]["args"]["batch_size"] == 32
        names = [(model + "-release-batch-msdwild-control", 32),
                 (model + "-msdwild", 4), (model + "-independent-msdwild", 4)]
        runs = [read_run(ROOT / "outputs" / name, model, batch, audio_sha) for name, batch in names]
        assert len({r["recording"]["output_sha256"] for r in runs}) == 1
        provenance = json.loads((BASE / "evidence/inputs" / (model + "-msdwild-pair.json")).read_text())
        result["checkpoints"][model] = dict(revision=provenance["revision"], config_sha256=digest(config),
                                             rttm_sha256=runs[0]["recording"]["output_sha256"], runs=runs)
    (BASE / "evidence/inputs/diarizen-native-minibatch-msdwild.json").write_text(
        json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
