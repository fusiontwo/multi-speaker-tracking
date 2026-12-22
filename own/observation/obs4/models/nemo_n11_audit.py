"""Cross-check the WOLF proxy manifest, source FLACs and label alignment in isolation."""

from models.nemo_n11_ref import night, program, read, out
import numpy as np
import soundfile as sf
import json
import hashlib


def run():
    prog = read(program / "program.json")
    qc = read(night / "episodes/A3/qc.json")
    digest = hashlib.sha256()
    for p in prog["participants"]:
        with sf.SoundFile(program / (p["id"] + ".flac")) as src:
            assert (
                src.channels == 1
                and src.samplerate == 48000
                and len(src) == prog["frames"]
            )
            for samples in src.blocks(blocksize=480000, dtype="int16"):
                digest.update(samples.astype("<i2", copy=False).tobytes())
    assert digest.hexdigest() == prog["sha256"]
    # Rebuild by inverting the clock at each scored frame centre rather than rounding labels.
    check = np.load(out / "nemo_N11_ref.npz")
    ids = check["ids"]
    center = 160 * np.flatnonzero(check["mask"]) + 80
    for slot in qc["slots"]:
        k = int(slot["slot"][1:]) - 1
        assert ids[k] == slot["participant"]
        p = next(p for p in prog["participants"] if p["id"] == ids[k])
        time = (
            np.interp(
                center, [slot["start"]["frame"], slot["end"]["frame"]], p["markers_s"]
            )
            - prog["content_start_s"]
        )
        assert time.min() >= 0 and time.max() < prog["content_len_s"]
        a, b, active = np.array(p["segments_s"]).T
        assert np.all(active)
        y = np.searchsorted(a, time, side="right") > np.searchsorted(
            b, time, side="right"
        )
        assert np.array_equal(y, check["y"][:, k])
    print(
        json.dumps(
            dict(
                samples_sha256=digest.hexdigest(),
                labels_verified=check["y"].size,
                ids=ids.tolist(),
            )
        )
    )


if __name__ == "__main__":
    run()
