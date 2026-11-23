"""Search for interpretable waveform/identity matches, then export aligned samples as band power."""

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfilt, correlate, stft
from common import MET, MAN, OUT, lines, read, save, sha

SR = 16000
FILT = butter(4, [220, 3400], fs=SR, btype="bandpass", output="sos")


def audio(p, a, b):
    y, s = sf.read(p, start=a, stop=b, dtype="float32")
    assert s == SR and len(y) == b - a and y.ndim == 1
    return y


def similarity(x, y):
    x = sosfilt(FILT, x)
    y = sosfilt(FILT, y)
    size = len(x)
    lag = min(800, size // 4)
    z = correlate(x, y, method="fft")[size - 1 - lag : size + lag] / max(
        1e-10, np.linalg.norm(x) * np.linalg.norm(y)
    )
    k = np.argmax(np.abs(z))
    return abs(z[k]), k - lag


def main():
    words = pd.read_csv(OUT / "01_failure_landscape/estimated_path_words.csv.gz")
    d = words.query("stage_word=='separated'").merge(
        words.query("stage_word=='raw'")[["utterance_id", "edits", "hypothesis"]].rename(
            columns={"edits": "raw_edits", "hypothesis": "raw_hyp"}
        ),
        on="utterance_id",
    )
    sessions = {s["session"]: s for s in lines(MAN) if s["dataset"] == "notsofar"}
    sources = []
    traces = []
    bands = []
    strips = []
    screen = []
    for reason in ["Masked turn", "Damaged transcript"]:
        pool = d[
            (d.duration.between(0.55, 12))
            & (
                (~d.adequate & (d.overlap >= 0.5) & (d.edits > 0) & (d.best_slot >= 0.5))
                if reason == "Masked turn"
                else (d.adequate & (d.raw_edits == 0) & (d.edits > 0))
            )
        ]
        for r in pool.sort_values(["session", "start", "utterance_id"]).itertuples():
            s = sessions[r.session]
            root = MET / "baseline_qualification/mca_spatial_repair" / r.session
            segments = read(root / "activity.json")
            paths = {str(v["speaker"]): v["file"] for v in read(root / "complete.json")["streams"]}
            rec = next(k for k in s["recordings"] if k["recording"] == "mc_plaza_0")
            wear = {u["speaker"]: u["close_talk_path"] for u in s["utterances"]}

            def support(slot):
                return sum(
                    max(0, min(r.end, e["end"]) - max(r.start, e["start"]))
                    for e in segments
                    if str(e["speaker"]) == slot
                )

            mapped = "" if pd.isna(r.slot) else str(int(r.slot))
            slot = max(paths, key=support) if reason == "Masked turn" else mapped
            if not slot or (reason == "Masked turn" and slot == mapped):
                continue
            active = {u["speaker"] for u in s["utterances"] if u["end"] > r.start and u["start"] < r.end}
            a, b = round(r.start * SR), round(r.end * SR)
            x = audio(paths[slot], a, b)
            ws = {k: audio(p, a, b) for k, p in wear.items()}
            ranks = []
            for cut in [slice(None), slice(None, len(x) // 2), slice(len(x) // 2, None)]:
                ranks.append(sorted([(similarity(x[cut], y[cut]), k) for k, y in ws.items()], reverse=True))
            (corr, lag), winner = ranks[0][0]
            margin = corr - ranks[0][1][0][0]
            accepted = (
                winner in active
                and (winner == r.speaker) == (reason == "Damaged transcript")
                and corr >= 0.18
                and margin >= 0.07
                and all(rank[0][1] == winner for rank in ranks)
            )
            screen.append(
                dict(
                    reason=reason,
                    uid=r.utterance_id,
                    slot=slot,
                    winner=winner,
                    corr=corr,
                    margin=margin,
                    lag_samples=lag,
                    accepted=accepted,
                )
            )
            if not accepted:
                continue
            start = max(0, a - int(0.45 * SR))
            end = min(rec["frames"], b + int(0.45 * SR))
            source = {
                "Raw center": rec["audio_paths"][0],
                "Raw outer": rec["audio_paths"][1],
                "Selected output": paths[slot],
                "Target wearable": wear[r.speaker],
            }
            if winner != r.speaker:
                source["Other wearable"] = wear[winner]
            for name, path in source.items():
                y = audio(path, start, end)
                f, t, z = stft(y, fs=SR, nperseg=256, noverlap=96, boundary=None, padded=False)
                mag = np.abs(z) ** 2
                for j, time in enumerate(t):
                    band = np.array([mag[k : k + 4, j].mean() for k in range(1, 113, 4)])
                    bands.append(
                        [
                            reason,
                            name,
                            time + start / SR,
                            *np.round(10 * np.log10(np.maximum(1e-14, band)), 2),
                        ]
                    )
                sources.append(
                    dict(
                        reason=reason,
                        signal=name,
                        file=str(path),
                        sha256=sha(path),
                        sample_start=start,
                        sample_end=end,
                    )
                )
            for label, seg in [("GT", s["utterances"]), ("Estimate", segments)]:
                for v in seg:
                    if v["end"] > start / SR and v["start"] < end / SR:
                        strips.append(
                            dict(
                                reason=reason,
                                layer=label,
                                identity=str(v["speaker"]),
                                start=max(v["start"], start / SR),
                                end=min(v["end"], end / SR),
                            )
                        )
            traces.append(
                dict(
                    reason=reason,
                    session=r.session,
                    turn=r.utterance_id,
                    source_speaker=r.speaker,
                    mapped=mapped,
                    shown_slot=slot,
                    waveform_match=winner,
                    correlation=corr,
                    runner_up_margin=margin,
                    lag_ms=1000 * lag / SR,
                    start=r.start,
                    end=r.end,
                    start_frame=start,
                    end_frame=end,
                    ref=r.reference,
                    original=r.raw_hyp,
                    separated=r.hypothesis,
                    raw_errors=r.raw_edits,
                    separated_errors=r.edits,
                    coverage=r.coverage,
                )
            )
            break
    assert len(traces) == 2, screen[-10:]
    save(pd.DataFrame(screen), "08_case_studies/eligibility.csv")
    save(pd.DataFrame(sources), "08_case_studies/source_ranges.csv")
    save(pd.DataFrame(strips), "08_case_studies/intervals.csv")
    save(pd.DataFrame(traces), "08_case_studies/examples.csv")
    save(
        pd.DataFrame(bands, columns=["case", "signal", "second", *[f"power_{k}" for k in range(28)]]),
        "08_case_studies/spectra.csv.gz",
    )


if __name__ == "__main__":
    main()
