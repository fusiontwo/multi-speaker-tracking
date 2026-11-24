"""Repeat PhaseCoder on all 80 RSL test recordings, reconstructing exact RIFF bytes in scratch."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from baselines.phasecoder.extractor import PhaseCoderExtractor
from common.file_hash import sha256_file
from experiments import rsl_test_localization as native
from scripts.rsl_lossless_cache import reconstruct


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    archive = json.loads((native.RELEASE/"complete.json").read_text())
    prior = native.ROOT
    if (sha256_file(native.RELEASE/"members.jsonl") != archive["inventory_sha256"]
            or args.work.resolve() == prior.resolve() or args.output.exists()):
        raise ValueError("Expected original archive index and a separate result destination")
    roster = native.inventory()
    if len(roster) != 80 or len({r["path"] for r in roster}) != 80:
        raise ValueError("Incomplete RSL original test directory")
    layout = json.loads((native.GEOM/"protocol.json").read_text())
    verified = json.loads((native.GEOM/"summary.json").read_text())
    if not verified["ordering_accepted"] or verified["labels_by_wav"] != [1,2,3,4]:
        raise ValueError("Invalid physical channel mapping")
    network = PhaseCoderExtractor()
    from phasecoder_jax import phasecoder_model
    coordinates = phasecoder_model.arbitrary_mic_geometry_embeddings(np.asarray(layout["physical_xyz_m"],dtype="float32"))
    spec = dict(checkpoint_sha256=network.checkpoint_sha256, source_sha256=sha256_file(native.__file__),
                prior_protocol_sha256=sha256_file(prior/"protocol.json"), archive_sha256=archive["archive_sha256"],
                scope="Complete 80-member RSL2019 test directory, reverse order, native 16-item batches. "
                      "Raw and common-peak gain. Previously declared signed azimuth bins and WebRTC VAD.")
    args.work.mkdir(parents=True,exist_ok=True)
    protocol = args.work/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != spec:
        raise ValueError("Changed independent replay")
    protocol.write_text(json.dumps(spec,indent=2)+"\n")
    comparisons = {mode: Counter() for mode in ("raw","common_peak")}
    evidence = {}
    with patch.object(native, "ROOT", args.work), tempfile.TemporaryDirectory(dir=args.work) as tmp:
        for row in reversed(roster):
            source = Path("data_external/rsl2019")/row["path"]
            wave = source
            if not wave.is_file():
                wave = Path(tmp)/source.name
                metadata = json.loads(source.with_suffix(".riff.json").read_text())
                wave.write_bytes(reconstruct(metadata,source.with_suffix(".flac")))
            if sha256_file(wave) != row["sha256"]:
                raise ValueError("Native RSL original byte identity changed")
            native.evaluate(dict(row,path=str(wave.resolve())),network.model,coordinates)
            if wave != source:
                wave.unlink()
            old, new = prior/source.stem, args.work/source.stem
            files = {}
            for folder in (old,new):
                receipt = json.loads((folder/"complete.json").read_text())
                if receipt["input_sha256"] != row["sha256"]:
                    raise ValueError("Independent RSL recording identity changed")
                files[folder] = {r["mode"]:r["sha256"] for r in receipt["outputs"]}
            for mode, stats in comparisons.items():
                paths = [folder/(mode+".npz") for folder in (old,new)]
                if any(sha256_file(path) != files[path.parent][mode] for path in paths):
                    raise ValueError("Changed model output")
                with np.load(paths[0]) as left, np.load(paths[1]) as right:
                    if set(left.files) != set(right.files) or not np.array_equal(left["vad_fraction"],right["vad_fraction"]):
                        raise ValueError("Different output fields or VAD time grid")
                    stats["frames"] += len(left["vad_fraction"])
                    for head in ("azimuth","distance","elevation","embedding"):
                        a,b = left[head],right[head]
                        if a.shape != b.shape or not np.isfinite(b).all():
                            raise ValueError("Nonfinite or incomplete PhaseCoder output")
                        stats[head+"_max_abs"] = max(stats[head+"_max_abs"],float(abs(a-b).max()))
                        if head != "embedding":
                            stats[head+"_changed_argmax"] += int(np.count_nonzero(a.argmax(1)!=b.argmax(1)))
            evidence[source.name] = dict(original_sha256=row["sha256"], prior=files[old], repeat=files[new])
        native.summarize(roster,True)
    result = json.loads((args.work/"whole_test_directory.json").read_text())
    result.update(comparison=comparisons, inputs=evidence, **spec)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
