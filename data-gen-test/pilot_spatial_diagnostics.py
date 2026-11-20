#!/usr/bin/env python3
"""Exploratory acoustic diagnostics; no ASR, separation or generalization claims.

Uses eight disjoint 1 s windows per output, selected by mapped speech annotations.
GCC-PHAT lag is a signal feature, not a calibrated azimuth measurement.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, default=Path("analysis/yeti_motivation_pilot"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.run / "completion_summary.json").read_text())
    rows = [json.loads(line) for line in (args.run / "ground_truth/utterances_recording_estimated.jsonl").read_text().splitlines()]
    speech = []
    for line in (args.run / "ground_truth/reference_recording_estimated.rttm").read_text().splitlines():
        v = line.split()
        speech.append((v[7], float(v[3]), float(v[3]) + float(v[4])))
    pairs = [(i, j) for i in range(16) for j in range(i + 1, 16)]
    relative, lag_features, details, support = [], [], [], []
    with sf.SoundFile(summary["raw"]) as wav:
        assert wav.samplerate == 16000 and wav.channels == 16
        for output in range(1, 11):
            turns = [r for r in rows if r["output_speaker_number"] == output]
            candidates = []
            for turn in turns:
                for start in np.arange(turn["start"] + 2, turn["end"] - 3, 2):
                    coverage = sum(max(0, min(start+1, b)-max(start, a)) for who, a, b in speech if who == turn["speaker"])
                    if coverage >= .8:
                        candidates.append((float(start), turn["utterance_id"]))
            if len(candidates) < 4:
                raise ValueError(f"Insufficient annotated speech for output {output}")
            selection = np.unique(np.linspace(0, len(candidates)-1, min(8, len(candidates))).round().astype(int))
            level_rows, delay_rows = [], []
            for index in selection:
                start, uid = candidates[index]
                wav.seek(round(start*16000))
                x = wav.read(16000, dtype="float64", always_2d=True)
                x -= x.mean(axis=0)
                db = 20*np.log10(np.maximum(np.sqrt(np.mean(x*x, axis=0)), 1e-15))
                level_rows.append(db-db.mean())
                frames = np.stack([x[n:n+1024] for n in range(0, len(x)-1023, 512)])
                spectra = np.fft.rfft(frames*np.hanning(1024)[None, :, None], n=2048, axis=1)
                freq = np.fft.rfftfreq(2048, 1/16000)
                band = (freq >= 300) & (freq <= 3500)
                delays = []
                for i, j in pairs:
                    cross = np.mean(spectra[:, :, i]*spectra[:, :, j].conj(), axis=0)
                    phat = cross / np.maximum(np.abs(cross), 1e-30)
                    phat[~band] = 0
                    cc = np.fft.irfft(phat, n=2048)
                    small = np.r_[cc[-12:], cc[:13]]
                    delays.append(int(np.argmax(np.abs(small)))-12)
                delay_rows.append(delays)
                details.append(dict(output=output, turn=uid, start=start, end=start+1,
                                    channel_dbfs=db.tolist(), gcc_phat_lags_samples=delays))
            relative.append(np.median(level_rows, axis=0))
            lag_features.append(np.median(delay_rows, axis=0))
            support.append(dict(output=output, role=turns[0]["role"], turns=len(turns),
                                clip_seconds=sum(t["end"]-t["start"] for t in turns),
                                words=sum(len(t["text_normalized"].split()) for t in turns),
                                windows=len(selection)))
    relative, lag_features = np.asarray(relative), np.asarray(lag_features)
    with (args.output / "speaker_support.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(support[0])); writer.writeheader(); writer.writerows(support)
    np.savetxt(args.output / "relative_channel_levels_db.csv", relative, delimiter=",")
    np.savetxt(args.output / "pair_lag_fingerprints_samples.csv", lag_features, delimiter=",")
    (args.output / "sample_windows.json").write_text(json.dumps(details, indent=2))
    presenter = sum(s["clip_seconds"] for s in support if s["role"] == "presenter")
    total = sum(s["clip_seconds"] for s in support)
    overlap = json.loads((args.run / "ground_truth/manifest.json").read_text())["annotated_speech_overlap_seconds"]
    report = dict(run=str(args.run.resolve()), windows=len(details), support=support,
                  presenter_share_of_summed_clip_duration=presenter/total,
                  speaker_transitions=sum(a["speaker"] != b["speaker"] for a, b in zip(rows, rows[1:])),
                  annotated_overlap_seconds=overlap,
                  annotated_overlap_fraction_of_playback=overlap/summary["playback_seconds"],
                  channel_level_span_db_by_output=(relative.max(axis=1)-relative.min(axis=1)).tolist(),
                  scope="Descriptive same-recording diagnostics only. No ASR accuracy or separation measured. "
                        "GCC-PHAT features are not calibrated angles. Voice, loudspeaker and location are confounded.",
                  pairs_one_based=[[i+1, j+1] for i, j in pairs])
    (args.output / "summary.json").write_text(json.dumps(report, indent=2))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    axes[0].barh(np.arange(1, 11), [s["clip_seconds"] for s in support], color=["#ce8d45"]*2+["#4d87ad"]*8)
    axes[0].set(yticks=np.arange(1, 11), ylabel="Output speaker", xlabel="Clip duration (s)", title="A. Speaking-time support")
    axes[0].invert_yaxis()
    level_limit = np.ceil(np.abs(relative).max())
    im = axes[1].imshow(relative, aspect="auto", cmap="RdBu_r", vmin=-level_limit, vmax=level_limit)
    axes[1].set(xticks=np.arange(16), xticklabels=np.arange(1, 17), yticks=np.arange(10), yticklabels=np.arange(1, 11), xlabel="Microphone input channel", ylabel="Output speaker", title="B. Relative channel level (dB)")
    fig.colorbar(im, ax=axes[1], shrink=.75)
    lag_limit = max(1, np.ceil(np.abs(lag_features).max()))
    im = axes[2].imshow(lag_features, aspect="auto", cmap="RdBu_r", vmin=-lag_limit, vmax=lag_limit)
    axes[2].set(yticks=np.arange(10), yticklabels=np.arange(1, 11), xlabel="Microphone pair (120 pairs)", ylabel="Output speaker", title="C. GCC-PHAT lag (samples)")
    fig.colorbar(im, ax=axes[2], shrink=.75)
    fig.suptitle("Exploratory acoustic diagnostics — no ASR/separation result", fontsize=14)
    fig.savefig(args.output / "pilot_overview.png", dpi=160)
    fig.savefig(args.output / "pilot_overview.pdf")
    print(json.dumps({k:v for k,v in report.items() if k not in ("support", "pairs_one_based")}, indent=2))


if __name__ == "__main__":
    main()
