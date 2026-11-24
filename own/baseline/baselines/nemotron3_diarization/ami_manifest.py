"""Make the native NeMo AMI SDM evaluation manifest from verified local releases."""

import argparse
import hashlib
import json
from pathlib import Path
import soundfile as sf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("receipt", "reference", "uem", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False, parents=True)
    records = []
    for row in json.loads(a.receipt.read_text()):
        sid = row["session"]
        source = Path(row["local"] if "local" in row else row["file"])
        if hashlib.sha256(source.read_bytes()).hexdigest() != row.get(
            "local_sha256", row.get("flac_sha256")
        ):
            raise ValueError(sid)
        signal, sr = sf.read(source, dtype="int16")
        if sr != 16000 or signal.shape != (row["frames"],):
            raise ValueError(sid)
        wav = a.output / (sid + ".wav")
        sf.write(wav, signal, sr, subtype="PCM_16")
        rttm = (a.reference / (sid + ".rttm")).resolve()
        uem = (a.uem / (sid + ".uem")).resolve()
        if not rttm.is_file() or not uem.is_file():
            raise ValueError(sid)
        records.append(
            dict(
                audio_filepath=str(wav.resolve()),
                offset=0,
                duration=row["frames"] / sr,
                text="-",
                label="infer",
                rttm_filepath=str(rttm),
                uem_filepath=str(uem),
            )
        )
    (a.output / "manifest.json").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )


if __name__ == "__main__":
    main()
