"""Check new decisions and text against archived, independently decoded controls."""

import hashlib
import json
import numpy as np
from tools.native_words import timed_words
from .data import HISTORY, EXT, ARCHIVE, read
from .words import BRANCHES


def characters(rows, who, text):
    return [(r[who], ch) for r in rows for ch in r[text] if not ch.isspace()]


def compare(d, meta, base, ctrl, act, words, add):
    s = d.name
    old = (HISTORY if base else EXT) / s
    assert meta["sha256"] == json.loads((old / "run.json").read_text())["sha256"]
    saved = read(old / "native/words.csv")
    prior = np.load(old / "activity.npz")
    rep = np.load(old / "representations.npz")
    scores = ctrl["scores"].reshape(-1, 8)
    assert np.isfinite(scores).all() and list(act) == list(BRANCHES)
    assert len(saved) == len(words)
    mismatch = sum(
        (a["word"], a["emit_grid_s"]) != (b["word"], b["emit_grid_s"])
        for a, b in zip(words, saved)
    )
    assert mismatch == 0, s
    for k, h in act.items():
        is_ctx = k == "context"
        ref = scores >= 0.5 if is_ctx else prior[k]
        assert h.shape == ref.shape and len(h) == meta["chunks"] * 24
        frames = np.any(h != ref, axis=1).sum()
        key = "native_context" if is_ctx else k
        changes = sum(a[k] != b[key] for a, b in zip(words, saved))
        assert timed_words(words, scores if is_ctx else h) == [w[k] for w in words], (
            s,
            k,
        )
        f = k + "_log.csv"
        actual = read(d / f)
        original = read((old / "native" if is_ctx else old) / f)
        assert (
            characters(actual, "화자 ID", "발화내용")
            == characters(words, k, "word")
            == characters(original, "화자 ID", "발화내용")
        ), (s, k)
        checked = []
        for name in [k] + ([] if k == "spatial" else [k + "_slots"]):
            if not is_ctx and name not in rep:
                continue
            vec = (
                ctrl["scores" if name.endswith("_slots") else k]
                if is_ctx
                else rep[name]
            )
            assert (
                meta["tensor_sha256"][name] == hashlib.sha256(vec.tobytes()).hexdigest()
            ), (s, name)
            checked.append(name)
        add(
            "regression",
            system=k,
            frames=len(h),
            activity_diff_frames=frames,
            words=len(words),
            asr_diff=mismatch,
            word_id_diff=changes,
            verified_tensor_hashes=" ".join(checked),
            transcript_labels_equal=True,
            exact_csv_rows=actual == original,
            previous_rows=len(original),
            new_rows=len(actual),
        )
        assert not frames and not changes, (s, k, frames, changes)
    return rep["spatial"]


def previous_der(s, k):
    key = "native_context" if k == "context" else k
    return float(
        next(
            q["der"]
            for q in read(ARCHIVE / "review_v2/analysis/scores.csv")
            if q["session"] == s and q["system"] == key
        )
    )
