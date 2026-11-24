"""Extract speech from verified LibriWASN devices using blind diarization and the released switching GSS."""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines.spatiospectral_diarization.paper_libricss import local_paths
from evaluation.io import digest
from evaluation.rebuild.libricss_gss import separate_recording


def observations(audio, diar):
    devices = ["asnupb7"] if diar["setup"] == "compact" else ["Pixel6a", "Pixel6b", "Pixel7", "Xiaomi"]
    if diar["devices"] != devices or not diar["blind"]:
        raise ValueError("Unexpected LibriWASN diarization input")
    files = {}
    for device in devices:
        source = json.loads((audio / (device + ".json")).read_text())
        flac = audio / (device + ".flac")
        if source["original_sha256"] != diar["inputs"][device] or digest(flac) != source["local_sha256"]:
            raise ValueError(f"Different source recording for {device}")
        files[device] = flac
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("audio", "diarization", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    diar = json.loads((args.diarization / "complete.json").read_text())
    if (args.audio.name, "libriwasn"+args.audio.parent.name) != (diar["meeting"], diar["dataset"]):
        raise ValueError("Different original LibriWASN room/meeting")
    files = observations(args.audio, diar)
    mask = args.diarization / f"diarization_estimates_mm_{diar['dataset']}.rttm"
    if digest(mask) != diar["outputs"][mask.name]:
        raise ValueError("Changed estimated activity")
    local_paths()
    import paderbox as pb
    from spatiospectral_diarization.interspeech_25_final import estimate_sros, compensate_for_sros
    if diar["setup"] == "compact":
        array = pb.io.load_audio(files["asnupb7"])
    else:
        signals = [pb.io.load_audio(f) for f in files.values()]
        common = min(map(len, signals))
        array = np.stack([s[:common] for s in signals])
        array[3] *= -1
        array = compensate_for_sros(array, estimate_sros(array))
    if array.ndim != 2 or array.shape[0] != 4:
        raise ValueError("Unexpected synchronized four-channel recording")
    segments, seconds, _ = separate_recording(array.T, 16000, mask, args.output, "switching", "time")
    if not segments:
        raise ValueError("Original GSS produced no segments")
    receipt = dict(dataset=diar["dataset"], session=diar["meeting"], setup=diar["setup"],
                   inputs=diar["inputs"], input_files={k:digest(f) for k,f in files.items()},
                   mask_sha256=digest(mask), diarization_receipt_sha256=digest(args.diarization / "complete.json"),
                   beamformer="switching", initialization="time", seconds=seconds, segments=segments,
                   scope="Native switching GSS from estimated four-channel activity; time-only initialization; the paper masks are unavailable.")
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    main()
