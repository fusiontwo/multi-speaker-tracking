"""Post hoc N01 diagnostics only. No dependency of Nemotron on this file."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment


def reference(frame_count, lexical):
    base = Path("../../../uma16-data-gen/data")
    qc = json.loads((base / "N01_2026-11-25/episodes/A1/qc.json").read_text())
    prog = json.loads((base / "programs/Bmr031/program.json").read_text())
    metadata = json.loads(
        (base / "N01_2026-11-25/episodes/A1/episode.json").read_text()
    )
    assert qc["verdict"] == "pass" and prog["sha256"] == metadata["program_sha256"]
    assert frame_count == (qc["capture_frames"] + 159) // 160
    center = np.arange(frame_count) * 160 + 80
    ref = np.zeros((frame_count, 9), bool)
    eval_mask = np.ones(frame_count, bool)
    ids = []
    for k, slot in enumerate(sorted(qc["slots"], key=lambda s: s["slot"])):
        ids.append(slot["participant"])
        p = next(p for p in prog["participants"] if p["id"] == slot["participant"])
        m0, m1 = p["markers_s"]
        s0, s1 = slot["start"]["frame"], slot["end"]["frame"]
        rate = (s1 - s0) / (m1 - m0)
        start = s0 + (prog["content_start_s"] - m0) * rate
        eval_mask &= (center >= start) & (center < start + prog["content_len_s"] * rate)
        for a, b, is_word in p["segments_s"]:
            if lexical and not is_word:
                continue
            lo, hi = np.searchsorted(center, start + rate * np.array([a, b]))
            ref[lo:hi, k] = True
    return eval_mask, ref[eval_mask], ids


def score(lexical, model="0.32"):
    ls = model == "ls"
    data = np.load(
        "results/raw/nemo_lseend.npz" if ls else f"results/raw/nemo_N01_{model}.npz"
    )
    p = data["p"]
    if ls:
        p = np.repeat(p, 10, axis=0)[:272701]
    mask, y, ids = reference(len(p), lexical)
    hyp = p[mask] >= 0.5
    a, b = y.sum(1), hyp.sum(1)
    overlap = y.astype(float).T @ hyp.astype(float)
    u, v = linear_sum_assignment(-overlap)
    assigned = np.zeros_like(y)
    assigned[:, u] = hyp[:, v]
    tp = (y & assigned).sum()
    assert tp == overlap[u, v].sum()
    miss = np.maximum(0, a - b).sum()
    fa = np.maximum(0, b - a).sum()
    conf = np.minimum(a, b).sum() - tp
    assert miss + conf + tp == y.sum() and fa + conf + tp == hyp.sum()
    iou = overlap / (y.sum(0)[:, None] + hyp.sum(0)[None, :] - overlap)
    jer = 1 - iou[linear_sum_assignment(-iou)].sum() / len(ids)
    if not ls:
        act = data["activity"][mask].argmax(1)
    dual = a == 2
    both = (assigned & y).sum(1) == 2
    ov = a >= 2
    correct_ov = (assigned & y)[ov].sum()
    output = dict(
        model=model,
        mode="OFFLINE FILE FRONTEND WITH STREAMING DECODER"
        if ls
        else "OFFLINE DIAGNOSTIC of ONLINE CAUSAL REPLAY",
        lexical=lexical,
        scored_frames=int(mask.sum()),
        t0=float(np.where(mask)[0][0] / 100),
        speaker_s=float(a.sum() / 100),
        estimated_s=float(b.sum() / 100),
        num_reference_speakers=int((y.sum(0) > 0).sum()),
        num_active_slots=int((hyp.sum(0) > 0).sum()),
        speaker_count_mae=float(abs(a - b).mean()),
        DER=float((miss + fa + conf) / a.sum()),
        Miss=float(miss / a.sum()),
        FA=float(fa / a.sum()),
        Conf=float(conf / a.sum()),
        JER=float(jer),
        precision=float(tp / b.sum()),
        recall=float(tp / a.sum()),
        F1=float(2 * tp / (a.sum() + b.sum())),
        minimum_unmatched_fraction=float(y.sum(0).min() / a.sum()) if not ls else 0.0,
        overlap_frames=int(ov.sum()),
        two_speaker_frames=int(dual.sum()),
        both_id_recall=float(both[dual].mean()),
        overlap_slot_recall=float(correct_ov / a[ov].sum()),
        overlap_detection_recall=float((b[ov] >= 2).mean()),
        aux_overlap_recall=float((act[ov] == 2).mean()) if not ls else None,
        aux_overlap_precision=float(ov[act == 2].mean()) if not ls else None,
        by_speaker={},
    )
    for i, name in enumerate(ids):
        slot = v[u == i]
        output["by_speaker"][name] = dict(
            s=float(y[:, i].sum() / 100),
            slot=int(slot[0]) if slot.size else None,
            recall=float(assigned[y[:, i], i].mean()),
        )
    return output


if __name__ == "__main__":
    import sys

    groups = sys.argv[1:] or ["0.32"]
    metrics = [score(lex, model) for model in groups for lex in [True, False]]
    Path(
        "results/raw/nemo_N01_reference.json"
        if groups == ["0.32"]
        else "results/raw/nemo_N01_comparisons.json"
    ).write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)
