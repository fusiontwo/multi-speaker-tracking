"""Measure far/close microphone timing on the original Beth recording and a second meeting."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import wave

import numpy as np

here = Path(__file__).resolve().parent
data = here.parents[1] / ".artifacts/data"
split = Path("benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG")
rate = 16000
samples = 8192
radius = 4000


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def delays(far, close):
    # A positive peak places the far microphone after the close microphone.
    window = np.hanning(samples)
    a = (far - far.mean()) * window
    b = (close - close.mean()) * window
    cross = np.fft.rfft(a, 2*samples) * np.fft.rfft(b, 2*samples).conj()
    def peak(spec):
        correlation = np.fft.irfft(spec, 2*samples)
        values = np.abs(np.r_[correlation[-radius:], correlation[:radius+1]])
        index = int(values.argmax())
        return index-radius, float(values[index])
    lag, strength = peak(cross/np.maximum(np.abs(cross), np.finfo(float).tiny))
    raw_lag, raw_peak = peak(cross)
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return dict(phat_samples=lag, phat_peak=strength, xcorr_samples=raw_lag,
                normalized_xcorr=raw_peak/norm if norm else None)


def read_clip(stream, start):
    stream.setpos(start)
    raw = stream.readframes(samples)
    assert len(raw) == 2*samples
    return np.frombuffer(raw, "<i2").astype(np.float64)


def windows(segments, length):
    # One reproducible central 512-ms window per isolated, sufficiently long utterance.
    for i, row in enumerate(segments):
        start = round((row["start_time"] + row["end_time"]) * rate / 2) - samples//2
        end = start+samples
        if start < max(0,row["start_time"]*rate) or end > min(length,row["end_time"]*rate):
            continue
        if any(s["speaker_id"] != row["speaker_id"] and s["end_time"]*rate > start
               and s["start_time"]*rate < end for s in segments):
            continue
        yield i, row, start


def measure(meeting):
    audio = data/"nsf-audio"/split/meeting
    close = data/"nsf-close"/split/meeting
    ref = audio/"gt_transcription.json"
    segments = json.loads(ref.read_bytes())
    paths = {p.parent.name:p for p in sorted(audio.glob("sc_*/ch0.wav"))}
    speakers = {r["speaker_id"]:close/r["ct_wav_file_name"] for r in segments}
    assert all(speakers[r["speaker_id"]] == close/r["ct_wav_file_name"] for r in segments)
    with ExitStack() as stack:
        streams = {k:stack.enter_context(wave.open(str(p))) for k,p in (paths|speakers).items()}
        assert all((s.getnchannels(),s.getsampwidth(),s.getframerate())==(1,2,rate) for s in streams.values())
        lengths = {s.getnframes() for s in streams.values()}
        assert len(lengths)==1
        length = lengths.pop()
        rows=[]
        for idx, seg, start in windows(segments, length):
            speaker = seg["speaker_id"]
            target = read_clip(streams[speaker],start)
            for device in paths:
                far = read_clip(streams[device],start)
                rows.append(dict(segment=idx, speaker=speaker, device=device, start_sample=start,
                                 close_rms=float(np.sqrt(np.mean(target**2))),
                                 room_rms=float(np.sqrt(np.mean(far**2))),
                                 clipped=int(np.count_nonzero((far==-32768)|(far==32767))),
                                 **delays(far,target)))
    summary={}
    for device in paths:
        for speaker in speakers:
            group = [r for r in rows if r["speaker"]==speaker and r["device"]==device]
            if not group:
                continue
            lag = np.asarray([r["phat_samples"] for r in group])
            raw = np.asarray([r["xcorr_samples"] for r in group])
            summary[device+"/"+speaker]=dict(n=len(group), phat_lag_ms_q10_50_90=(np.percentile(lag,[10,50,90])/16).tolist(),
                within_16ms=int(np.sum(np.abs(lag)<=256)), within_250ms_boundary=int(np.count_nonzero(abs(lag)==radius)),
                xcorr_median_ms=float(np.median(raw)/16), clipped_samples=sum(r["clipped"] for r in group))
    return dict(frames=length, window_samples=samples, search_radius_samples=radius, references=len(segments),
                sha256={k:sha(p) for k,p in (paths|speakers|{"reference":ref}).items()}, summary=summary, rows=rows)


if __name__=="__main__":
    source = np.random.default_rng(2643).normal(size=samples)
    for lag in (-120,0,85):
        measurement = delays(np.roll(source,lag),source)
        assert measurement["phat_samples"]==measurement["xcorr_samples"]==lag
    result={m:measure(m) for m in ("MTG_32069","MTG_32000")}
    output=here/"dixtral-acoustic-alignment.json"
    pending=output.with_suffix(".pending")
    pending.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    pending.replace(output)
