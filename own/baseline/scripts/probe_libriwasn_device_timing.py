"""Measure waveform lags against the LibriWASN soundcard without using hypotheses or annotations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import numpy as np
from scipy.signal import correlate
import soundfile as sf

from common.file_hash import sha256_file
from scripts.acquire_spatiospectral_libriwasn import DEVICES, ParallelArchiveReader


def window_lag(reference, device, radius):
    reference = np.asarray(reference, dtype=np.float64)
    device = np.asarray(device, dtype=np.float64)
    ref = reference - reference.mean()
    n = len(ref)
    if len(device) != n+2*radius:
        raise ValueError("Incomplete search window")
    sums = np.r_[0., np.cumsum(device)]
    squares = np.r_[0., np.cumsum(device**2)]
    power = squares[n:]-squares[:-n]-(sums[n:]-sums[:-n])**2/n
    denom = np.sqrt(np.maximum(power, 0))*np.linalg.norm(ref)
    corr = np.divide(correlate(device, ref, mode="valid", method="fft"), denom,
                     out=np.zeros_like(denom), where=denom>0)
    if not np.any(denom>0):
        return None
    best = int(np.argmax(np.abs(corr)))
    return dict(lag_samples=best-radius, signed_correlation=float(corr[best]), at_search_limit=best in (0,2*radius))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive_index","recording","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--retain-soundcard", type=Path, help="Save the verified original WAV for independent verification")
    args = p.parse_args()
    index = json.loads(args.archive_index.read_text())
    sid = args.recording.name
    for path in (args.output, args.retain_soundcard):
        if path is not None and path.exists():
            raise FileExistsError(path)
    local = {}
    for device in DEVICES:
        wave = args.recording/(device+".flac")
        row = json.loads((args.recording/(device+".json")).read_text())
        if (row["archive"] != index["archive"] or row["sample_rate"] != 16000
                or row["channels"] != DEVICES[device] or sha256_file(wave) != row["local_sha256"]):
            raise ValueError(f"Changed native waveform for {device}")
        local[device] = row
    result = dict(archive_index_sha256=sha256_file(args.archive_index), archive=index["archive"], recording=sid,
                  rate=16000, channel=0, window_seconds=4, search_radius_samples=8000,
                  scope="Audio-only correlation with original soundcard channel zero. Positive lag means later arrival on the device. Acoustic propagation and recording clock both contribute.",
                  devices={d:dict(local_sha256=v["local_sha256"], original_sha256=v["original_sha256"],
                                  frames=v["frames"], windows={}) for d,v in local.items()})
    with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(4) as pool:
        raw = Path(temp)/"Soundcard.wav"
        remote = ParallelArchiveReader(index["url"], index["bytes"], pool)
        with ZipFile(remote) as archive:
            member, = [m for m in archive.infolist() if Path(m.filename).parts[-3:]==(sid, "record", "Soundcard_ntlab_ID_0.wav")]
            with archive.open(member) as src, raw.open("wb") as dst:
                shutil.copyfileobj(src, dst, 4 << 20)
        if raw.stat().st_size != member.file_size:
            raise ValueError("Incomplete original soundcard")
        with sf.SoundFile(raw) as ref:
            if ref.samplerate != 16000 or ref.channels != 8:
                raise ValueError("Unexpected original soundcard format")
            result["soundcard"] = dict(member=member.filename, crc32=member.CRC, bytes=member.file_size,
                                       sha256=sha256_file(raw), frames=len(ref), channels=ref.channels)
            for start_s in range(30,600,60):
                start = start_s*16000
                ref.seek(start)
                reference = ref.read(64000, dtype="float32", always_2d=True)[:,0]
                for device in local:
                    with sf.SoundFile(args.recording/(device+".flac")) as wav:
                        wav.seek(start-8000)
                        data = wav.read(80000,dtype="float32",always_2d=True)[:,0]
                    result["devices"][device]["windows"][start_s] = window_lag(reference, data, 8000)
        if args.retain_soundcard:
            with raw.open("rb") as src, tempfile.NamedTemporaryFile(dir=args.retain_soundcard.parent) as dst:
                shutil.copyfileobj(src, dst, 4 << 20)
                dst.flush()
                if sha256_file(dst.name) != result["soundcard"]["sha256"]:
                    raise IOError("Retained WAV differs from the verified archive member")
                os.link(dst.name, args.retain_soundcard)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
