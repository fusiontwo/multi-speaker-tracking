"""Verify the 160 original NOTSOFAR SC challenge waveforms and the forced-alignment reference."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from urllib.parse import unquote

import requests
import soundfile as sf
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from scripts.notsofar_challenge_roster import API, PREFIX, REV

MFA_SHA = "1a33dd7562144bbbc765ef81cd0ed044ca7f36223227eabaf44b83afe8214b0c"
MAPPING_SHA = "0fce2a69dffe93b90b12ecb78d0e4337bbeaa675c9ae32bb660567a68bfa8e54"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "data", "output", "receipt"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    clients = requests.Session()
    clients.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503)
            )
        ),
    )
    url = API + "?recursive=true&limit=1000"
    remote = {}
    while url:
        if unquote(url.split("?")[0]) != API:
            raise ValueError("Unexpected repository pagination")
        resp = clients.get(url, timeout=45)
        resp.raise_for_status()
        for part in resp.json():
            if part["type"] == "file" and part["path"].endswith(".wav"):
                rel = PurePosixPath(part["path"]).relative_to(PREFIX)
                if rel.parts[1].startswith("sc_"):
                    remote[str(rel)] = part["lfs"]["oid"]
        url = resp.links.get("next", {}).get("url")
    mapping = a.data / "c8map.json"
    archive = a.data / "notsofar1-channels_mfa_rttms.tar.gz"
    if (
        hashlib.sha256(mapping.read_bytes()).hexdigest() != MAPPING_SHA
        or hashlib.sha256(archive.read_bytes()).hexdigest() != MFA_SHA
    ):
        raise ValueError("Unexpected challenge resources")
    ids = {
        v: k
        for k, v in json.loads(mapping.read_text())["sessions_map"]["notsofar1"].items()
    }
    sessions = {
        r["session"]: r
        for r in map(json.loads, a.manifest.open())
        if r["dataset"] == "notsofar" and r["split"] == "test"
    }
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    evidence = {}
    with tarfile.open(archive) as tf:
        for member in sorted(tf.getmembers(), key=lambda x: x.name):
            path = PurePosixPath(member.name)
            if path.parent != PurePosixPath("eval") or path.suffix != ".rttm":
                continue
            sid = path.stem
            prefix, num, device, index, kind = ids[sid].split("_")
            if kind != "sc":
                raise ValueError(sid)
            meeting = f"{prefix}_{num}"
            device = f"sc_{device}_{index}"
            rec = next(
                r for r in sessions[meeting]["recordings"] if r["recording"] == device
            )
            if len(rec["audio_paths"]) != 1:
                raise ValueError(rec["recording"])
            source = Path(rec["audio_paths"][0])
            key = f"{meeting}/{device}/{source.name}"
            sha = hashlib.sha256(source.read_bytes()).hexdigest()
            if sha != remote[key]:
                raise ValueError(key)
            info = sf.info(source)
            if info.samplerate != 16000 or info.channels != 1:
                raise ValueError(key)
            clip = a.output / (sid + ".wav")
            if clip.exists():
                if clip.resolve() != source.resolve():
                    raise FileExistsError(clip)
            else:
                clip.symlink_to(source.resolve())
            target = (a.output / (sid + ".rttm")).resolve()
            raw = tf.extractfile(member).read()
            if target.exists() and target.read_bytes() != raw:
                raise FileExistsError(target)
            target.write_bytes(raw)
            uem = (a.output / (sid + ".uem")).resolve()
            region = f"{sid} 1 0.000 {info.duration:.3f}\n"
            if uem.exists() and uem.read_text() != region:
                raise FileExistsError(uem)
            uem.write_text(region)
            rows.append(
                dict(
                    audio_filepath=str(clip.absolute()),
                    offset=0,
                    duration=info.duration,
                    label="infer",
                    text="-",
                    rttm_filepath=str(target),
                    uem_filepath=str(uem),
                )
            )
            evidence[sid] = dict(
                meeting=meeting,
                device=device,
                audio_sha256=sha,
                reference_sha256=hashlib.sha256(raw).hexdigest(),
                frames=info.frames,
                speakers=len(
                    {r.split()[7] for r in raw.decode().splitlines() if r.strip()}
                ),
            )
    if (
        len(rows) != 160
        or len(evidence) != len(remote)
        or len({r["meeting"] for r in evidence.values()}) != 80
    ):
        raise ValueError("Incomplete SC benchmark")
    (a.output / "manifest.json").write_text("".join(json.dumps(r) + "\n" for r in rows))
    a.receipt.write_text(
        json.dumps(
            dict(
                release_revision=REV,
                mfa_source="https://github.com/popcornell/FastMSS/blob/e3d6c157d5e02c41ba409e3c032e467158b11100/resources/notsofar1-channels_mfa_rttms.tar.gz",
                mfa_sha256=MFA_SHA,
                mapping_source="https://github.com/chimechallenge/chime-utils/blob/152882404f572d40769ef02bf91c5a9a9cfc9c78/chime_utils/dgen/c8map.json",
                mapping_sha256=MAPPING_SHA,
                count=len(evidence),
                records=evidence,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
