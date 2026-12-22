"""Offline only. Never feed reference identity assignments back to runtime."""

import json
from pathlib import Path

import numpy as np

from .metrics import (
    audible_frames,
    compare,
    deletions,
    detection_metrics,
    divide,
    latency,
    match,
    recovered_waveform,
    waveform,
    windows222,
)


def validate_trace(c, r):
    """Reject corrupt evidence before aligning speakers or computing any metrics."""
    held = r["held"]
    processed = r["processed"]
    selected = r["selected"]
    phase = (r.get("cache") or {}).get("phase_channels", [])
    if ("held" in c and held != c["held"]) or (
        "phase" in c and r.get("cache") and phase != c["phase"]
    ):
        raise ValueError("channel configuration mismatch")
    if (
        not processed
        or ("ref" in c and processed[0] != c["ref"])
        or sorted(held + processed) != list(range(len(held) + len(processed)))
        or not set(selected + phase + r["valid"]) <= set(processed)
        or not set(selected) <= set(r["valid"])
        or len(set(selected)) != len(selected)
        or (selected and processed[0] not in selected)
    ):
        raise ValueError("invalid microphone routing")
    verified = r["verification"] is not None
    used_v = r.get("calibration", False) or (
        verified and c.get("verification") in ("held", "past")
    )
    if "verification" in c and r["used"] != processed + (held if used_v else []):
        raise ValueError("invalid channel accounting")
    risk = np.asarray(r["miss"], dtype=float)
    if (
        risk.shape not in ((0,), (3,))
        or not np.isfinite(risk).all()
        or np.any((risk < 0) | (risk > 1))
        or (not risk.size and (selected or "accepted" in r))
    ):
        raise ValueError("invalid detection evidence")
    if any(r[k] != c[k] or not 0 < r[k] <= 1 for k in ("threshold", "miss_threshold")):
        raise ValueError("threshold mismatch")
    if r["clock"] not in ("logical", "paced") or (
        "paced" in c and c["paced"] != (r["clock"] == "paced")
    ):
        raise ValueError("replay mode mismatch")
    if (
        not 0
        <= r["stages"]["start"]
        <= r["stages"]["commit"]
        == r["ready_ns"]
        <= r["commit_ns"]
    ):
        raise ValueError("invalid commit clock")
    if r["clock"] == "paced":
        if (
            r["input_ready_ns"] != r["arrival_ns"] + (r["cutoff"] - r["start"]) * 62500
            or r["stages"]["start"] < r["input_ready_ns"]
            or r["deadline_ns"] != r["arrival_ns"] + int(c["deadline_ms"] * 1e6)
            or r["deadline_miss"] != (r["commit_ns"] > r["deadline_ns"])
        ):
            raise ValueError("impossible paced replay")
    if "accepted" in r and (
        not selected
        or r["candidate_commit_ns"] != r["ready_ns"]
        or r["accepted"] in r["track_slots"]
        or str(r["accepted"]) in r["track_slots"]
    ):
        raise ValueError("invalid candidate commit")


def validate_activity(r, posterior):
    """Cross-check the actual slot and accepted-ID evidence, independent of the writer."""
    slots = r["track_slots"]
    tracks = r["tracks"]
    accepted = r.get("accepted")
    if (
        any(type(k) is not int or k < 1 for k in tracks)
        or len(tracks) != len(set(tracks))
        or set(slots) != {str(k) for k in tracks if k != accepted}
        or len(slots) != len(set(slots.values()))
    ):
        raise ValueError("inconsistent track origins")
    active = set(np.flatnonzero((posterior >= r["threshold"]).any(0)).tolist())
    if r["processed"][0] not in r["valid"]:
        active.clear()
    if active != set(r["slots"]) or not set(slots.values()) <= active:
        raise ValueError("inconsistent active slots")
    if len(slots) != (len(active) if len(r["valid"]) >= 2 else min(1, len(active))):
        raise ValueError("missing baseline tracks")
    for key, slot in slots.items():
        if type(slot) is not int or not np.array_equal(
            np.asarray(r["activity"][key], "f"), posterior[:, slot]
        ):
            raise ValueError("baseline activity mismatch")
    if accepted is not None:
        if len(slots) != 1 or not r["proposal_hash"] or r["action"] == "skip":
            raise ValueError("missing proposal evidence")
        primary = posterior[:, next(iter(slots.values()))]
        expected = np.repeat(r["miss"], 8)[: len(primary)].astype("f")
        expected[primary < r["threshold"]] = 0
        if not (expected >= r["miss_threshold"]).any() or not np.array_equal(
            expected, np.asarray(r["activity"][str(accepted)], "f")
        ):
            raise ValueError("candidate activity mismatch")


def check_audio_files(path, ids, end, rows):
    """Validate archive coverage and the exact FLOAT samples of each published addition."""
    import hashlib
    import soundfile as sf

    if {f.name for f in path.glob("*.wav")} != {f"{k}.wav" for k in ids}:
        raise ValueError("missing or unexpected track file")
    additions = {}
    for row in rows:
        if "accepted" in row:
            additions.setdefault(row["accepted"], []).append(row)
    for key in ids:
        with sf.SoundFile(path / f"{key}.wav") as audio:
            if (
                len(audio) != end
                or audio.channels != 1
                or audio.samplerate != 16000
                or audio.subtype != "FLOAT"
            ):
                raise ValueError("invalid track format or length")
            for r in additions.get(key, []):
                audio.seek(r["start"])
                block = audio.read(r["end"] - r["start"], dtype="float32")
                if hashlib.sha256(block.tobytes()).hexdigest() != r["proposal_hash"]:
                    raise ValueError("published waveform differs from proposal")


def read(path, raw=False, *, expected_config=None, channels=None):
    c = json.loads((path / "complete.json").read_text())
    if expected_config is not None and c != expected_config:
        raise ValueError("session configuration mismatch")
    with (path / "packets.jsonl").open() as f:
        rows = [json.loads(t) for t in f]
    if not rows:
        raise ValueError("empty session")
    end = rows[-1]["end"]
    expected = 0
    prior = (0, 0)
    if channels is not None:
        from .core import Config

        groups = Config(**c).groups(channels)
    for r in rows:
        size = min(3840, end - expected)
        if (
            size <= 0
            or r["start"] != expected
            or r["end"] != expected + size
            or r["cutoff"] != min(end, expected + 5120)
            or r["source_id"] != rows[0]["source_id"]
        ):
            raise ValueError("invalid packet coverage")
        if channels is not None and (r["processed"], r["held"]) != groups:
            raise ValueError("physical array mismatch")
        validate_trace(c, r)
        if expected_config is not None:
            from .adapters import cache_transition

            cache = r.get("cache")
            if not cache or (cache["prior_aosc"], cache["prior_fifo"]) != prior:
                raise ValueError("discontinuous acoustic cache")
            transition = cache_transition(*prior)
            if transition != (
                cache["aosc"],
                cache["fifo"],
                cache["moved_to_aosc"],
                cache["compression"],
            ):
                raise ValueError("corrupt acoustic cache trace")
            prior = transition[:2]
            if (
                cache["input_samples"] != r["cutoff"] - expected
                or cache["right_samples"] != r["cutoff"] - r["end"]
                or cache["frames"] != list(range(expected, r["end"], 1280))
                or r["spatial_cutoff"] != min(expected + 4000, r["cutoff"])
                or r["phase_cutoff"] != r["end"]
                or r["acoustic_cutoff"] != r["cutoff"]
            ):
                raise ValueError("model clock mismatch")
        if "accepted" in r and (
            str(r["accepted"]) not in r["activity"]
            or not r["verification"]
            or r["verification"]["verdict"] != "accept"
            or (r["clock"] == "paced" and r["candidate_commit_ns"] > r["deadline_ns"])
        ):
            raise ValueError("unverified or late candidate")
        if set(map(int, r["activity"])) != set(r["tracks"]):
            raise ValueError("track activity mismatch")
        for values in r["activity"].values():
            q = np.asarray(values)
            if (
                q.shape != ((size + 159) // 160,)
                or not np.isfinite(q).all()
                or np.any((q < 0) | (q > 1))
            ):
                raise ValueError("invalid activity")
        expected += size
    n = (end + 159) // 160
    if (path / "posterior.f32").stat().st_size != n * 32:
        raise ValueError("truncated posterior")
    post = np.fromfile(path / "posterior.f32", "<f4").reshape(n, 8)
    if not np.isfinite(post).all() or np.any((post < 0) | (post > 1)):
        raise ValueError("invalid posterior")
    ids = sorted({int(k) for r in rows for k in r["activity"]})
    y = np.zeros((n, len(ids)), bool)
    for r in rows:
        i = r["start"] // 160
        validate_activity(r, post[i : (r["end"] + 159) // 160])
        for k, p in r["activity"].items():
            threshold = (
                c["miss_threshold"] if int(k) == r.get("accepted") else c["threshold"]
            )
            y[i : i + len(p), ids.index(int(k))] = np.array(p) >= threshold
    check_audio_files(path, ids, end, rows)
    return (post >= c["threshold"] if raw else y), ids, rows, post


def true_audio(path, scene, base, base_ids, p, ids, rows, ref, criteria=None):
    import soundfile as sf
    from .core import Config

    criteria = criteria or Config()

    y = scene["y"]
    links = match(y, p)[1]
    original, base_links = match(y, base)

    def audio(folder, keys, assignment, i):
        if i not in assignment:
            return np.zeros(len(scene["x"]), "f")
        result, rate = sf.read(folder / f"{keys[assignment[i]]}.wav", dtype="float32")
        if (
            rate != 16000
            or result.shape != (len(scene["x"]),)
            or not np.isfinite(result).all()
        ):
            raise ValueError("timeline mismatch")
        return result

    baseline_path = path.parent.parent / "s0" / path.name
    prior = [audio(baseline_path, base_ids, base_links, i) for i in range(2)]
    tracks = [audio(path, ids, links, i) for i in range(2)]
    from .metrics import events, sisdr

    stats = []
    den = num = accepted_num = 0
    for i in range(2):
        signal = tracks[i]
        for r in rows:
            sl = slice(r["start"], r["end"])
            frames = slice(r["start"] // 160, (r["end"] + 159) // 160)
            if not y[frames, i].any():
                continue
            target = scene["images"][i, sl, ref]
            out = waveform(
                signal[sl], target, scene["x"][sl, ref], scene["images"][1 - i, sl, ref]
            )
            eligible = y[frames, i] & ~original[frames, i]
            delta = None
            j = 1 - i
            if (original[frames, j] & y[frames, j]).any():
                other = scene["images"][j, sl, ref]
                after = sisdr(tracks[j][sl], other)
                before = sisdr(prior[j][sl], other)
                if before is not None:
                    delta = after - before
            timely = r["clock"] == "paced" and r["commit_ns"] <= r["deadline_ns"]
            den += int(eligible.sum())
            # Only score contiguous *missing* runs. Strong speech elsewhere in
            # this block cannot make an entirely muted missing interval succeed.
            runs = []
            claimed = (
                eligible & p[frames, links[i]]
                if i in links
                else np.zeros_like(eligible)
            )
            added = i in links and ids[links[i]] == r.get("accepted")
            for lo, hi in events(claimed):
                seg = slice(r["start"] + 160 * lo, min(r["end"], r["start"] + 160 * hi))
                q = waveform(
                    signal[seg],
                    scene["images"][i, seg, ref],
                    scene["x"][seg, ref],
                    scene["images"][j, seg, ref],
                )
                protected = (original[frames, j] & y[frames, j])[lo:hi]
                losses = []
                levels = []
                for left, right in events(protected):
                    overlap = slice(seg.start + 160 * left, seg.start + 160 * right)
                    other = scene["images"][j, overlap, ref]
                    before = sisdr(prior[j][overlap], other)
                    after = sisdr(tracks[j][overlap], other)
                    losses.append(None if before is None else after - before)
                    prior_power = np.sum(prior[j][overlap].astype(float) ** 2)
                    current_power = np.sum(tracks[j][overlap].astype(float) ** 2)
                    levels.append(
                        float(
                            10
                            * np.log10((current_power + 1e-12) / (prior_power + 1e-12))
                        )
                    )
                preserved = all(
                    d is not None and min(d, level) >= -criteria.max_other_loss_db
                    for d, level in zip(losses, levels)
                )
                good = timely and recovered_waveform(q, criteria) and preserved
                runs.append(
                    dict(
                        start=seg.start,
                        end=seg.stop,
                        quality=q,
                        protected_deltas_db=losses,
                        protected_level_deltas_db=levels,
                        accepted_addition=added,
                        timely_success=good if r["clock"] == "paced" else None,
                    )
                )
                if good:
                    audible = audible_frames(signal[seg])
                    num += int(audible.sum())
                    if added:
                        accepted_num += int(audible.sum())
            stats.append(
                dict(
                    source=i,
                    start=r["start"],
                    quality=out,
                    other_delta_db=delta,
                    claimed_runs=runs,
                )
            )
    return dict(
        blocks=stats,
        eligible=den,
        on_time_accepted_recovery=divide(accepted_num, den)
        if rows[0]["clock"] == "paced"
        else None,
        on_time_recovery=divide(num, den) if rows[0]["clock"] == "paced" else None,
    )


def compare_recording(y, base, p, level, mask, raw, window=None):
    """Expand compressed references so turn boundaries stay on the recording clock."""
    if (
        mask.dtype != bool
        or len(y) != mask.sum()
        or len(base) != len(mask)
        or len(p) != len(mask)
    ):
        raise ValueError("incompatible reference timeline")
    reference = np.zeros((len(mask), y.shape[1]), bool)
    reference[mask] = y
    power = None
    if level is not None:
        power = np.zeros(reference.shape, level.dtype)
        power[mask] = level
    return compare(
        reference,
        base,
        p,
        power,
        selection=mask if window is None else mask & window,
        fixed_slots=8 if raw else None,
    )


def archived_config(cfg, name, synth, paced):
    from dataclasses import asdict
    from .runner import configure

    c = asdict(configure(cfg, name, synth))
    c["paced"] = paced
    return json.loads(json.dumps(c))


def evaluate(dest, items, names, synth, cfg):
    from .runner import configure

    def expected(name):
        return archived_config(cfg, name, synth, dest.name.endswith("_paced"))

    temporary = dest / "scores.partial.jsonl"
    with temporary.open("w") as file:
        for item in items:
            uid = item["id"]
            base, base_ids, _, ref_post = read(
                dest / "s0" / uid,
                expected_config=expected("s0"),
                channels=8 if synth else 16,
            )
            if synth:
                from data.scenes import render

                scene = render(
                    item,
                    images=True,
                    fixed_gain=True,
                    reference=cfg["synthetic_array"]["ref"],
                )
                y = scene["y"]
                level = scene["power"]
                mask = np.ones(len(y), bool)
            else:
                from models.nemo_score import reference

                if (
                    Path(cfg["n01"]).resolve()
                    != Path(
                        "../../../uma16-data-gen/data/N01_2026-11-25/episodes/A1"
                    ).resolve()
                ):
                    raise ValueError("N01 reference is A1 only")
                mask, y, _ = reference(len(base), False)
                level = None
            if not mask.any() or len(base) != len(mask):
                raise ValueError("empty/unaligned reference")
            for name in names:
                path = dest / name / uid
                raw = name in ("nemotron", "threshold")
                p, ids, rows, post = read(
                    path,
                    raw,
                    expected_config=expected(name),
                    channels=8 if synth else 16,
                )
                if len(p) != len(mask) or rows[0]["source_id"] != uid:
                    raise ValueError("method time mismatch")
                result = compare_recording(y, base, p, level, mask, raw)
                result.update(
                    id=uid,
                    method=name,
                    latency=latency(rows),
                    waveform=None,
                    word_deletions=None,
                )
                if synth and not raw:
                    result["waveform"] = true_audio(
                        path,
                        scene,
                        base,
                        base_ids,
                        p,
                        ids,
                        rows,
                        cfg["synthetic_array"]["ref"],
                        configure(cfg, "full", True),
                    )
                if cfg.get("windows222") and not synth:
                    selected = windows222(
                        json.loads(Path(cfg["windows222"]).read_text()), len(mask)
                    )
                    result["222ms"] = compare_recording(
                        y, base, p, level, mask, raw, selected
                    )
                if cfg.get("words"):
                    words = json.loads(Path(cfg["words"]).read_text()).get(uid, {})
                    if name in words:
                        result["word_deletions"] = deletions(words["ref"], words[name])
                # The same raw 8-slot baseline defines the E2 population for every variant.
                missed = (
                    y & ~match(y, ref_post[mask] >= cfg["stream"]["threshold"])[0]
                ).any(1)
                scores = np.asarray(
                    [r["miss"] or [0, 0, 0] for r in rows], dtype=float
                ).reshape(-1)
                result.update(
                    detection_metrics(missed, mask, scores[: (len(mask) + 7) // 8])
                )
                if name in ("s0", "threshold", "nemotron", "mvdr"):
                    result["miss_ap"] = result["miss_ap_80ms"] = None
                result["unobserved_blocks"] = sum(not r["miss"] for r in rows)
                result["accepted"] = sum("accepted" in r for r in rows)
                result["attempts"] = sum(r["action"] != "skip" for r in rows)
                result["verification_counts"] = {
                    outcome: sum(
                        (r["verification"] or {}).get("verdict") == outcome
                        for r in rows
                    )
                    for outcome in ("accept", "reject", "defer")
                }
                result["uncalibrated"] = sum(
                    r["schedule"] == "UNCALIBRATED" for r in rows
                )
                result["context_blocks"] = sum(bool(r.get("priors")) for r in rows)
                file.write(json.dumps(result, allow_nan=False) + "\n")
    temporary.replace(dest / "scores.jsonl")
