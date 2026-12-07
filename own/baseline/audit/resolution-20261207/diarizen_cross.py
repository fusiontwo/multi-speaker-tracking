"""Replay the historical A/B AISHELL-4 waveforms on a single installation at the registered batch size."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import toml
import torch

here = Path(__file__).resolve().parent
art = (here.parents[1] / ".artifacts").resolve()
sys.path.insert(0, str(art / "src/diarizen"))
from diarizen.pipelines.inference import DiariZenPipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def partitions(path):
    tracks = {}
    for line in path.read_text().splitlines():
        kind, uid, channel, start, duration, _, _, speaker, _, _ = line.split()
        assert kind == "SPEAKER" and channel == "1"
        tracks.setdefault(speaker, []).append((uid, start, duration))
    return sorted(sorted(turns) for turns in tracks.values())


def evaluate(model, all_meetings):
    historical = [art / "outputs" / (model + tail) for tail in ("-aishell4-sox", "-independent-aishell4")]
    rosters = [{row["uri"]:row for row in json.loads((path/"recordings.json").read_bytes())} for path in historical]
    assert rosters[0].keys() == rosters[1].keys() and len(rosters[0]) == 20
    options = toml.load(art / "models" / model / "config.toml")
    options["inference"]["args"]["batch_size"] = 4
    pipeline = None
    uids = sorted(rosters[0]) if all_meetings else ["L_R004S02C01"]
    for uid in uids:
        for side, src, roster in zip(("A","B"), historical, rosters, strict=True):
            folder = here / "diarizen-cross" / model / side
            folder.mkdir(parents=True, exist_ok=True)
            waveform = src / (uid + ".flac")
            native = [path / (uid + ".rttm") for path in historical]
            assert digest(waveform) == roster[uid]["input_sha256"]
            assert all(digest(path) == rs[uid]["output_sha256"] for path,rs in zip(native,rosters,strict=True))
            receipt = folder / (uid + ".json")
            out = folder / (uid + ".rttm")
            if receipt.exists():
                assert digest(out) == json.loads(receipt.read_bytes())["output_sha256"]
                continue
            if pipeline is None:
                with torch.serialization.safe_globals([Problem,Resolution,Specifications,torch.torch_version.TorchVersion]):
                    pipeline = DiariZenPipeline(art/"models"/model, str(art/"models/embedding/pytorch_model.bin"), config_parse=options)
            annotation = pipeline(str(waveform), sess_name=uid)
            annotation.uri = uid
            pending = out.with_suffix(".pending")
            with pending.open("w") as stream:
                annotation.write_rttm(stream)
            pending.replace(out)
            observed = partitions(out)
            data = dict(installation=sys.executable, torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                        uid=uid, input_side=side, input_sha256=roster[uid]["input_sha256"], output_sha256=digest(out),
                        historical_devices=[r[uid].get("device") for r in rosters],
                        historical_sha256=[digest(p) for p in native], byte_equal=[digest(out)==digest(p) for p in native],
                        partition_equal=[observed==partitions(p) for p in native], speakers=len(observed))
            pending = receipt.with_suffix(".pending")
            pending.write_text(json.dumps(data,indent=2)+"\n")
            pending.replace(receipt)
    for side in ("A","B"):
        folder = here/"diarizen-cross"/model/side
        outputs = sorted(folder.glob("*.rttm"))
        if {p.stem for p in outputs} == set(rosters[0]):
            scorer = art/"src/diarizen/dscore/score.py"
            ref = art/"src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AISHELL4/rttm"
            cmd = [sys.executable,str(scorer),"-r",str(ref),"-s",*map(str, outputs),"--collar","0","--n_digits","15"]
            result = subprocess.check_output(cmd,text=True)
            assert "*** OVERALL ***" in result
            pending = folder/"dscore.pending"
            pending.write_text(result)
            pending.replace(folder/"dscore.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for model in ("diarizen","diarizen-v2"):
        evaluate(model, args.all)
