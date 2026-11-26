"""Infer the released PhaseCoder on RSL development utterances in archive order."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import sys
import tarfile
import zlib

import numpy as np
from scipy.io import wavfile
from phasecoder_jax import checkpoint_utils, phasecoder_model
from phasecoder_frames import azimuth_probabilities
from phasecoder_rsl_geometry import microphone_positions
from phasecoder_rsl_calibration import compare_delays
from phasecoder_rsl_vad import masks

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "tools"))
from verify_audio_archive import OrderedRanges, SOURCES

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--odas-frame", action="store_true")
parser.add_argument("--fractional-pcm", action="store_true")
parser.add_argument("--restore-test-inputs", action="store_true", help="Recover previously verified test WAVs during the development archive transfer.")
args = parser.parse_args()
args.output.mkdir(exist_ok=True, parents=True)
url, size, expected_md5 = SOURCES["rsl2019"]
coords = microphone_positions(args.output, args.odas_frame)
geometry = phasecoder_model.arbitrary_mic_geometry_embeddings(coords)
model = checkpoint_utils.load_model()
stream = OrderedRanges(url, size, block_bytes=1<<20, workers=1) if args.pilot else OrderedRanges(url, size)
test_dir = (base/'.artifacts').resolve()/'data/rsl2019-origin'
test_files = {}
if args.restore_test_inputs:
    test_manifest = json.loads((test_dir/'manifest.json').read_text())
    assert not args.pilot and test_manifest['archive_md5']==expected_md5
    test_files = {r['member']:r for r in test_manifest['files']}
    assert len(test_files)==80 and all(Path(k).name.startswith('test_') for k in test_files)
recovered = set()
counts = Counter()
seen = set()
database = args.output / "probabilities.sqlite3"
with sqlite3.connect(database) as db:
    db.execute("""CREATE TABLE IF NOT EXISTS recordings (
        member TEXT PRIMARY KEY, raw_sha TEXT, frames INTEGER, azimuth INTEGER,
        probability_sha TEXT, probabilities BLOB, webrtc_center_masks BLOB)""")
    db.execute("""CREATE TABLE IF NOT EXISTS unavailable (
        member TEXT PRIMARY KEY, raw_sha TEXT, rate INTEGER, samples INTEGER, channels INTEGER)""")
    identity = {v: hashlib.sha256(Path(src.__file__).read_bytes()).hexdigest()
                for v, src in [("model", phasecoder_model), ("loader", checkpoint_utils)]}
    identity.update(archive_md5=expected_md5, pilot=args.pilot,
                    recipe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    raw_channels={"4": [0, 1, 2, 3], "6": [1, 2, 3, 4]}, coords=coords.tolist())
    if args.fractional_pcm:
        identity['fractional_pcm']=True
    config = args.output / "configuration.json"
    if config.exists():
        previous = json.loads(config.read_text())
        if previous != identity:
            compatible = {"7b1132999c46326ae16d504e14e11b62329cf7188a9b0a1055071c30f1fc3429",
                          "785fe5fe10e301e8ac23cf50aca49eb991600d50afa92913bada7cd34b3adc23"}
            old_development_recipes = {"6c549dfa43df34946049fd2fe924c68af298ea8e92c016e9c11d5bcedcf3270c",
                                       "772f3bc89e4b2af28ec79588990f589e764c50e60a4ba59e57c41042027b9c1d"}
            assert previous['recipe_sha256'] in old_development_recipes or (
                not args.fractional_pcm and previous['recipe_sha256'] in compatible)
            assert previous==dict(identity,recipe_sha256=previous['recipe_sha256'])
            # Only manifest coverage handling and an opt-in frontend changed since these releases.
            resumed_config=args.output/('resume-'+identity['recipe_sha256'][:12]+'.json')
            resumed_config.write_text(json.dumps(identity,indent=2)+'\n')
    else:
        config.write_text(json.dumps(identity, indent=2) + "\n")
    with io.BufferedReader(stream, buffer_size=1 << 20) as buf:
        with tarfile.open(fileobj=buf, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = Path(member.name)
                if member.name in test_files:
                    info = test_files[member.name]
                    raw = tar.extractfile(member).read()
                    assert len(raw)==info['bytes'] and hashlib.sha256(raw).hexdigest()==info['sha256']
                    target=test_dir/name.name
                    if target.exists():
                        assert hashlib.sha256(target.read_bytes()).hexdigest()==info['sha256']
                    else:
                        partial=target.with_suffix('.wav.pending')
                        partial.write_bytes(raw)
                        partial.replace(target)
                    recovered.add(member.name)
                calibration = re.fullmatch(r"RSL_(100|150)_(0|90|180|270)_NOISE\.wav", name.name)
                if calibration:
                    raw = tar.extractfile(member).read()
                    sr, pcm = wavfile.read(io.BytesIO(raw))
                    delays = compare_delays(pcm, sr, coords, int(calibration[1]), int(calibration[2]))
                    delays.update(member=member.name, raw_sha256=hashlib.sha256(raw).hexdigest())
                    target=args.output/("calibration-"+name.stem+".json")
                    target.write_text(json.dumps(delays, indent=2)+"\n")
                match = re.fullmatch(r"RSL_(100|150)_(\d+)_([FM]\d+)_(\d+)\.wav", name.name)
                if not match:
                    counts[name.suffix + ":" + name.name.rsplit("_", 1)[-1].split(".")[0]
                           if name.name.endswith(("NOISE.wav", "TSP.wav")) else name.suffix + ":other"] += 1
                    continue
                assert member.name not in seen
                seen.add(member.name)
                raw = tar.extractfile(member).read()
                digest = hashlib.sha256(raw).hexdigest()
                old = db.execute("SELECT raw_sha FROM recordings WHERE member=?", (member.name,)).fetchone()
                if old:
                    assert old[0] == digest
                    continue
                sr, pcm = wavfile.read(io.BytesIO(raw))
                channels = pcm.shape[1] if pcm.ndim == 2 else 1
                if str(channels) not in identity["raw_channels"]:
                    coverage = (member.name, digest, sr, len(pcm), channels)
                    previous = db.execute("SELECT * FROM unavailable WHERE member=?", (member.name,)).fetchone()
                    if previous:
                        assert previous == coverage
                    else:
                        db.execute("INSERT INTO unavailable VALUES(?,?,?,?,?)", coverage)
                        db.commit()
                    example = args.output / f"unavailable-{channels}ch.wav"
                    if not example.exists():
                        example.write_bytes(raw)
                    if args.pilot:
                        break
                    continue
                raw_mics = pcm[:, identity["raw_channels"][str(pcm.shape[1])]]
                prob = azimuth_probabilities(model, geometry, raw_mics, sr,fractional_pcm=args.fractional_pcm)
                assert prob.shape[1] == 38
                audio_mask = masks(raw_mics, sr, len(prob))
                packed = prob.astype("<f4", copy=False).tobytes()
                db.execute("INSERT INTO recordings VALUES(?,?,?,?,?,?,?)",
                           (member.name, digest, len(prob), int(match[2]), hashlib.sha256(packed).hexdigest(),
                            zlib.compress(packed), np.packbits(audio_mask, axis=1).tobytes()))
                db.commit()
                if len(seen) % 32 == 0 or args.pilot:
                    print("raw speech recordings", len(seen), flush=True)
                if args.pilot:
                    break
        if not args.pilot:
            while buf.read(1 << 20):
                pass
            assert stream.md5.hexdigest() == expected_md5
            assert stream.sha.hexdigest() == "068678d948cc71eb98fb5ffa2e750ababa3c38ab6a4a64f2d68720d67323a762"
    db.commit()
    inferred = db.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
    missing = [dict(member=m, raw_sha256=h, sample_rate=sr, samples=n, channels=c)
               for m,h,sr,n,c in db.execute("SELECT * FROM unavailable ORDER BY member")]
    assert len(seen) == inferred + len(missing)
    if args.restore_test_inputs:
        assert recovered==test_files.keys() and stream.sha.hexdigest()==test_manifest['archive_sha256']
    summary = dict(pilot=args.pilot, recordings=inferred, source_speech_members=len(seen),
                   missing_four_channel_inputs=missing, other_members=dict(counts),
                   frames=db.execute("SELECT SUM(frames) FROM recordings").fetchone()[0],
                   archive_verified=not args.pilot)
    (args.output / "recordings.json").write_text(json.dumps(summary, indent=2) + "\n")
stream.pool.shutdown(cancel_futures=True)
