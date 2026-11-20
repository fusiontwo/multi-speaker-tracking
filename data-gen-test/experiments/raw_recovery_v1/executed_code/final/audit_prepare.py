"""Reaudit saved PCM and declare the protocol before running recognition."""
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
import wave

import numpy as np
import soundfile as sf

from common import *


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(version=1, source_run=str(RUN), asr=signature(),
                    e1="19 complete original turns, dry replay source and all 16 recorded microphones; GT-timed diagnostic",
                    primary_reference="15 turns without inaudible/crosstalk tags; all 19 also reported descriptively",
                    e2="Fixed 16-channel GSS/cACGMM+MVDR guided by predicted diarization; separate GT-activity diagnostic and delay-and-sum",
                    e3=dict(kind="synthetic linear addition of recorded 16-channel source images",
                            presenter_outputs=[1,2], audience_outputs=list(range(3,11)),
                            levels_db_B_relative_A=[-3,-9,-15], onset_seconds=[2,5],
                            target_duration="Natural complete clause/phrase 0.6..3 seconds, exact GT match to source-ASR words",
                            background_duration="At least 8 seconds; complete clause where possible",
                            amplitude_rule="one alpha for all 16 channels; common peak scale; never per-channel normalization",
                            controls=["A only", "B only", "A plus matched-level recorded room noise"],
                            split="Disjoint same-session calibration and test windows; not an independent-room evaluation"),
                    success_threshold_wer=.20, target_recall_threshold=.80,
                    oracle_policy="GT timing/identity, best-channel WER and calibrated target filters are labelled diagnostic; not deployment claims",
                    cost_policy="Actual preprocessing, enhancement, VAD and ASR times; lazy decoding consumed; model load separate",
                    unsupported=["30 cm physical distance", "measured microphone geometry/azimuth",
                                 "physical simultaneous-source recordings", "new-model training", "room/general-speaker generalization"])
    protocol_path = OUT/"protocol.json"
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise RuntimeError("Protocol changed; create a new experiment directory")
    dump(protocol_path, protocol)
    rec = read(RUN/"run.json")
    folder = Path(rec["stages"]["main"]["recording_folder"])
    meta = read(folder/"metadata.json")
    validity = read(Path(rec["stages"]["main"]["validation"]))
    for t in refs():
        assert t["alignment"]["accepted"]
    pcm_hash = hashlib.sha256()
    channel_hashes = [hashlib.sha256() for _ in range(16)]
    sums = np.zeros(16); maxes = np.zeros(16); clipped = np.zeros(16, dtype=np.int64)
    frames = 0
    with ExitStack() as stack:
        raw = stack.enter_context(wave.open(str(raw_path()), "rb"))
        mono = [stack.enter_context(wave.open(str(folder/name), "rb")) for name in meta["files"]["channels"]]
        assert (raw.getnchannels(),raw.getsampwidth(),raw.getframerate()) == (16,4,SR)
        for w in mono:
            assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes()) == (1,4,SR,raw.getnframes())
        while True:
            payload = raw.readframes(SR*10)
            if not payload: break
            pcm_hash.update(payload)
            x = np.frombuffer(payload, dtype="<i4").reshape(-1,16)
            for i,w in enumerate(mono):
                b = w.readframes(len(x));channel_hashes[i].update(b)
                if not np.array_equal(np.frombuffer(b,dtype="<i4"),x[:,i]):
                    raise RuntimeError(f"Channel {i+1} differs from interleaved raw")
            z = x.astype(np.float64)/(2**31)
            sums += np.sum(z*z,axis=0);maxes=np.maximum(maxes,np.max(np.abs(z),axis=0))
            clipped += np.sum(np.abs(z)>=.999,axis=0);frames+=len(x)
    assert pcm_hash.hexdigest() == meta["verification"]["raw_pcm_sha256"]
    assert len(set(h.hexdigest() for h in channel_hashes)) == 16
    env = dict(python=sys.executable, platform=platform.platform(), packages={})
    for name in ["torch","numpy","scipy","soundfile","faster-whisper","ctranslate2","silero-vad","gss","cupy-cuda13x","jiwer"]:
        try:env["packages"][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    model_files = {str(p.relative_to(MODEL)):sha(p) for p in MODEL.rglob("*") if p.is_file() and ".cache" not in p.parts}
    audit = dict(passed=True, frames=frames, duration=frames/SR, channels=16, sample_rate=SR,
                 all_mono_samples_equal_raw=True, duplicated_full_channel_hashes=False,
                 rms_dbfs=(10*np.log10(sums/frames)).tolist(),peak_dbfs=(20*np.log10(maxes)).tolist(),
                 clipping_samples=clipped.tolist(),input_gain_db=rec["input_gain_db"],
                 physical_playback=dict(all_19_turns_correlated=validity["turn_receipt"]["passed"],
                                        minimum_correlation=min(t["correlation"] for t in validity["turn_receipt"]["turns"]),
                                        evidence=str(Path(rec["stages"]["main"]["validation"]))),
                 synchronization="Same interleaved UMA USB capture clock; independent playback clocks. Per-turn acoustic lag is estimated, not phase calibration.",
                 output_mapping="Saved USB-port routing; user-confirmed presenter/audience listening tests in original session",
                 microphone_coordinate_mapping="Not measured; no assumed 30 cm distance or azimuth used",
                 raw_pcm_sha256=pcm_hash.hexdigest(), channel_pcm_sha256=[h.hexdigest() for h in channel_hashes],
                 model_sha256=model_files, environment=env)
    dump(OUT/"audit.json",audit)
    dump(OUT/"references.json",refs())
    # A single fixed reference microphone for continuous, GT-free diarization.
    path = OUT/"inputs/mic01_full.wav";path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with sf.SoundFile(raw_path()) as src, sf.SoundFile(path,"w",samplerate=SR,channels=1,subtype="FLOAT") as dst:
            for x in src.blocks(blocksize=SR*30,dtype="float32",always_2d=True):dst.write(x[:,0])
    # The continuous dry control uses exactly the scheduled tracks, including gaps and overlaps.
    source_path=OUT/'inputs/source_mix.wav'
    if not source_path.exists():
        session=Path(rec['playback_session'])
        source=sum(audio(session/f'speaker_{i:02d}.wav')[:,0] for i in range(1,11))
        sf.write(source_path,source,SR,subtype='FLOAT')
    print(json.dumps({k:audit[k] for k in ('passed','duration','channels','all_mono_samples_equal_raw','physical_playback')}),flush=True)


if __name__ == "__main__":main()
