"""Evaluate fixed compact predictions with the dataset authors' soundcard-to-microphone time mapping."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

from baselines.spatiospectral_diarization.paper_libriwasn import organizer_intervals
from common.file_hash import sha256_file
from evaluation.io import read_rttm_recording
from evaluation.metrics import diarization
from scripts.score_libriwasn_diarization import scorer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clock_trial","soundcard","recording","hypotheses","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    trial = json.loads(a.clock_trial.read_text())
    sid = a.recording.name
    mic = a.recording/"asnupb7.flac"
    if (a.output.exists() or trial["recording"] != sid or sha256_file(a.soundcard) != trial["soundcard"]["sha256"]
            or sha256_file(mic) != trial["devices"]["asnupb7"]["local_sha256"]):
        raise ValueError("Changed inputs or existing clock diagnostic")
    for root in ("libriwasn","paderwasn"):
        sys.path.insert(0,str(Path("vendor",root).resolve()))
    from libriwasn.synchronization.sro import estimate_sros
    from libriwasn.synchronization.utils import ref_time_to_mic_time
    # The reference-system estimator reads only the two recorded waveforms.
    signals = []
    for path in (a.soundcard,mic):
        with sf.SoundFile(path) as f:
            if f.samplerate != 16000:
                raise ValueError("Expected original sampling rate")
            signals.append(np.concatenate([block[:,0].copy() for block in f.blocks(blocksize=65536,dtype="float64",always_2d=True)]))
    frames = len(signals[1])
    trajectory, = estimate_sros(signals)
    trajectory = np.asarray(trajectory)
    if trajectory.ndim != 1 or not trajectory.size or not np.isfinite(trajectory).all():
        raise ValueError("No finite native sampling-rate trajectory")
    del signals
    folder = a.hypotheses/sid
    completed = json.loads((folder/"complete.json").read_text())
    tag = "libriwasn"+a.recording.parent.name
    path = folder/f"diarization_estimates_mm_{tag}.rttm"
    if (not completed["blind"] or completed["setup"]!="compact" or completed["meeting"]!=sid
            or completed["outputs"][path.name]!=sha256_file(path)
            or completed["annotation_sha256"]!=sha256_file(a.recording/"vad.csv")):
        raise ValueError("Fixed hypothesis or reference changed")
    original, mapped = [], []
    for speaker, begin, end in organizer_intervals(a.recording/"vad.csv"):
        lo, hi = (ref_time_to_mic_time(t,trajectory) for t in (begin,end))
        if not lo < hi:
            raise ValueError("Non-monotonic native time conversion")
        for container, a0, a1 in ((original, begin,end), (mapped,lo,hi)):
            container.append(dict(speaker=speaker, start=a0/16000, end=a1/16000))
    hyp = read_rttm_recording(path,sid)
    scores = [diarization(turns,hyp,[(0,frames/16000)]) for turns in (original,mapped)]
    raw_logs = a.output.with_suffix("")
    raw_logs.mkdir()
    # md-eval strips a dotted suffix from UEM identifiers but leaves RTTM identifiers intact.
    nist_id = "recording_000"
    def rttm(turns):
        return [f"SPEAKER {nist_id} 1 {turn['start']:.9f} {turn['end']-turn['start']:.9f} <NA> <NA> {turn['speaker']} <NA> <NA>"
                for turn in turns]
    native = {}
    for label, turns, measured in zip(("original","mapped"),(original,mapped),scores,strict=True):
        verified = scorer(raw_logs,label,rttm(turns),rttm(hyp),[f"{nist_id} 1 0 {frames/16000:.9f}"],
                          round(16000*measured["reference_speaker_seconds"]))
        pairs = (("MISSED SPEAKER TIME","miss_seconds"),("FALARM SPEAKER TIME","false_alarm_seconds"),
                 ("SPEAKER ERROR TIME","confusion_seconds"))
        if any(abs(verified["error_seconds"][term]-measured[key])>1e-6 for term,key in pairs):
            raise ValueError(f"Independent NIST error times disagree for {label}")
        native[label] = verified
    terms = ("DER","miss_seconds","false_alarm_seconds","confusion_seconds","reference_speaker_seconds")
    shifts = {str(t):ref_time_to_mic_time(16000*t,trajectory)-16000*t for t in range(30,600,60)}
    result = dict(recording=sid, clock_trial_sha256=sha256_file(a.clock_trial), hypothesis_sha256=sha256_file(path),
                  native_source_sha256={str(p):sha256_file(p) for p in (
                      Path("vendor/libriwasn/libriwasn/synchronization/sro.py"),
                      Path("vendor/libriwasn/libriwasn/synchronization/utils.py"),
                      Path("vendor/paderwasn/paderwasn/synchronization/sro_estimation.py"))},
                  trajectory_blocks=len(trajectory), trajectory_sha256=hashlib.sha256(trajectory.astype("<f8").tobytes()).hexdigest(),
                  predicted_shift_samples=shifts, reference_intervals=len(original),
                  native_scores=native, nist_file_id=nist_id,
                  scores={label:{k:v[k] for k in terms} for label,v in zip(("original","mapped"),scores,strict=True)},
                  paper_comparison_eligible=False, scope="One recording, unchanged predictions. Extra soundcard used only for diagnostic reference conversion. Native estimator defaults, zero collar and no timing margin.")
    with a.output.open("x") as file:
        json.dump(result,file,indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
