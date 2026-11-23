"""Same-decoder diagnostic with privileged timing and separately observed target microphone."""

import hashlib
import sys
import subprocess
from pathlib import Path

cpu_python = Path(__file__).resolve().parents[3] / ".venv/bin/python"
sys.path.append(
    subprocess.check_output(
        [str(cpu_python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
    ).strip()
)
from tempfile import TemporaryDirectory
import importlib.util
import numpy as np
import pandas as pd
import soundfile as sf
from rapidfuzz.distance import Levenshtein
from common import MAN, MET, OUT, SEED, read, lines, save, sha
from experiments.notsofar_adapted_separation import native_asr
from experiments.mca_rttm_error_audit import NORMALIZE
from baselines.mca_dcf_ds.segment_exports import WRITER


def main():
    d = (
        pd.read_csv(OUT / "01_failure_landscape/estimated_path_words.csv.gz")
        .query("stage_word=='separated'")
        .copy()
    )
    d["priority"] = d.utterance_id.map(lambda x: hashlib.sha256(f"{SEED}/{x}".encode()).hexdigest())
    sample = d.sort_values("priority").groupby(["session", "adequate"]).head(8)
    ss = {x["session"]: x for x in lines(MAN) if x["dataset"] == "notsofar"}
    spec = importlib.util.spec_from_file_location("author_writer", WRITER)
    writer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(writer)
    files = []
    records = []
    with TemporaryDirectory(dir="/dev/shm") as work:
        temp = Path(work)
        for r in sample.itertuples():
            s = ss[r.session]
            u = next(u for u in s["utterances"] if u["utterance_id"] == r.utterance_id)
            root = MET / "baseline_qualification/mca_spatial_repair" / r.session
            paths = {
                "raw": next(v for v in s["recordings"] if v["recording"] == "mc_plaza_0")["audio_paths"][0],
                "wearable": u["close_talk_path"],
            }
            paths.update({str(x["speaker"]): x["file"] for x in read(root / "complete.json")["streams"]})
            for action, path in paths.items():
                a, b = [round(v * 16000) for v in (r.start, r.end)]
                y, sr = sf.read(path, start=a, stop=b, dtype="float32")
                assert sr == 16000 and len(y) == b - a
                job = None
                pcm = None
                if np.max(np.abs(y)) > 0:
                    job = len(files)
                    file = temp / f"clip_{job}.wav"
                    writer.write_wav(str(file), y, sr)
                    files.append(file)
                    pcm = sha(file)
                records.append(
                    dict(
                        session=r.session,
                        group=r.group,
                        utterance_id=r.utterance_id,
                        adequate=r.adequate,
                        reference=r.reference,
                        action=action,
                        mapped_slot=str(int(float(r.slot))) if pd.notna(r.slot) else "",
                        current_edits=r.edits,
                        priority=r.priority,
                        start_sample=a,
                        end_sample=b,
                        source=path,
                        crop_sha256=pcm,
                        job=job,
                    )
                )
        _, load, times = native_asr(
            files,
            [str(i) for i in range(len(files))],
            temp,
            "timing_target_probe",
            dict(seed=2026, device="cuda"),
        )
        for row in records:
            i = row["job"]
            hyp = (
                ""
                if i is None
                else NORMALIZE(" ".join(v["word"] for v in read(temp / f"recognized_{i}.json")["words"]))
            )
            row.update(
                hypothesis=hyp,
                edits=Levenshtein.distance(row["reference"].split(), hyp.split()),
                seconds=times[i] if i is not None else 0,
                load_seconds=load,
            )
        save(pd.DataFrame(records), "06_recoverability/target_probe.csv.gz")


if __name__ == "__main__":
    main()
