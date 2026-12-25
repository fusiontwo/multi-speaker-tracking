"""Run the versioned offline audit, leaving all original artifacts unchanged."""

import sys
import numpy as np
from tools.evaluate import reference, der
from tools.native_words import timed_words
from .data import (
    M,
    OUT,
    A,
    B,
    RUN,
    save,
    sha,
    metadata,
    stats,
    speaker_stats,
    word_mask,
    read,
    ROOT,
)
from .score import raster, pct, evaluate, conditions, pairs, edges
from .probe import trials, common
from .words import BRANCHES, transcription, align, attribution, select


def process(s, c, base, thresholds):
    d = RUN / s if base else OUT / "extension" / s
    prefix = dict(
        session=s,
        subset="base" if base else "extension",
        dataset=c,
        role="development"
        if s in M["development"]
        else "unscored"
        if c == "wolf"
        else "motion"
        if c == "locata"
        else "evaluation",
    )

    def add(file, **kw):
        B[file].append(prefix | kw)

    if not (d / "run.json").exists() or (
        c == "wolf"
        and not all(
            p.is_file()
            for p in (
                d / "words.csv",
                d / "activity.npz",
                d / "representations.npz",
                d / "native/words.csv",
                RUN / "controls/wolf_4.npz",
            )
        )
    ):
        if c == "wolf" or not base:
            add("skipped", reason="No local run")
            return
        raise FileNotFoundError(d)
    info, meta, ctrl, path = metadata(s, c, d, base)
    n = meta["chunks"] * 24
    names, r = raster(path, n)
    if c != "wolf" and r is None:
        raise ValueError(path)
    if c != "wolf":
        logpath = (
            RUN / next(q["log"] for q in read(A / "sessions.csv") if q["session"] == s)
            if base
            else d / "gpu.log"
        )
        if logpath.exists():
            text = logpath.read_text()
            assert (
                f"{n // 24} chunks" in text
                and "GCC-PHAT disabled" in text
                and "UNPACED" in text
            )
        if base:
            assert "complete " + s + " " in (RUN / "controls/inference.log").read_text()
        for name in ("spatial", "acoustic", "context", "native"):
            path_csv = d / (
                "native/context_log.csv" if name == "native" else name + "_log.csv"
            )
            assert "".join(
                "".join(q["발화내용"] for q in read(path_csv)).split()
            ) == "".join("".join(q["word"] for q in read(d / "words.csv")).split())
    ctrl = np.load(ctrl)
    words = read(d / "native/words.csv")
    assert [
        {k: v for k, v in q.items() if k != "native_context"} for q in words
    ] == read(d / "words.csv")
    act = dict(np.load(d / "activity.npz"))
    scores = ctrl["scores"].reshape(-1, 8)
    act["native_context"] = scores >= 0.5
    assert len(scores) == n and np.isfinite(scores).all()
    for k in ("spatial", "acoustic", "native_context"):
        assert timed_words(words, scores if k == "native_context" else act[k]) == [
            w[k] for w in words
        ]
    if (d / "times.npz").exists():
        for k, t in dict(np.load(d / "times.npz")).items():
            if k == "lag":
                continue
            assert len(t) * 24 == n
            add(
                "latency",
                part=k,
                chunks=len(t),
                p50_ms=np.median(t),
                p95_ms=np.percentile(t, 95),
                over=int((t > 240).sum()),
                over_pct=pct((t > 240).sum(), len(t)),
                rtf=t.mean() / 240,
                includes_asr=k in ("asr", "compute"),
                cuda_sync=True,
            )
    if r is None:
        add("recordings", **info)
        for k, h in act.items():
            add(
                "scores",
                system=k,
                pred_ids=h.any(0).sum(),
                reason="No verified time reference",
            )
        return
    old = reference(path, 0, n)
    assert old.shape == r.T.shape
    diff = (old.T != r).any(1).sum()
    try:
        rows, source = transcription(s, c, n / 100)
    except (ValueError, FileNotFoundError):
        if "--public" not in sys.argv:
            raise
        rows, source = [], "missing"
        add("skipped", reason="no external reference words")

    add(
        "recordings",
        **info,
        **stats(r),
        word_source=source,
        rounding_changed_frames=diff,
    )
    for z in speaker_stats(r, names):
        add("speakers", **z)
    lines = align(rows, words) if rows else []
    if lines:
        assert [q["asr_index"] for q in lines if q["word"]] == sorted(
            q["asr_index"] for q in lines if q["word"]
        )
        save("alignment_" + s, lines)
    if lines or c == "mtsd":
        for q in select(s, words, lines, r, names, meta):
            add("cases", **q)
    exact = {}
    masks = conditions(r)
    if c == "mtsd":
        delays = {
            q["speaker"]: float(q["delay_samples"])
            for q in read(A / "geometry.csv")
            if q["session"] == s and not int(q["host"])
        }
        single = np.flatnonzero(r.sum(1) == 1)
        idseq = r[single].argmax(1)
        for key in ("switch_lt2_samples", "switch_ge10_samples"):
            masks[key] = np.zeros(len(r), bool)
        for pos in np.flatnonzero(np.diff(idseq)) + 1:
            ia, ib = idseq[pos - 1 : pos + 1]
            if names[ia] in delays and names[ib] in delays:
                gap = abs(delays[names[ia]] - delays[names[ib]])
                if gap < 2 or gap >= 10:
                    a = single[pos]
                    m = masks[
                        "switch_lt2_samples" if gap < 2 else "switch_ge10_samples"
                    ]
                    m[a : a + 100] |= r[a : a + 100, ib] & masks["single"][a : a + 100]
    if c == "locata":
        masks["moving_task6"] = r.any(1)
    for k, h in act.items():
        assert len(h) == n
        score, extra, exact[k], loss, match, recall = evaluate(r, h)
        e, t = der(r.T.astype("i"), h)
        assert sum(e) == loss.sum() and np.allclose(
            e / t * 100, [score[v] for v in ("miss", "fa", "confusion")]
        )
        add("scores", system=k, **score)
        e0, t0 = der(old, h)
        prior = None
        if base:
            file = "native_context_der.csv" if k == "native_context" else "metrics.csv"
            (row,) = [
                q
                for q in read(A / file)
                if q["session"] == s and q.get("branch", k) == k
            ]
            prior = float(row["der_pct"])
            assert abs(prior - pct(e0.sum(), t0)) < 1e-7
        add(
            "reproduction",
            system=k,
            csv_der=prior,
            legacy_float_der=pct(e0.sum(), t0),
            exact_decimal_der=score["der"],
            delta_pp=score["der"] - pct(e0.sum(), t0),
            changed_frames=diff,
            independent_error_frames=int(e.sum()),
            set_error_frames=int(loss.sum()),
        )
        ids = [w[k] for w in words]
        add(
            "diagnostics",
            system=k,
            **extra,
            words=len(words),
            unk=ids.count("UNK"),
            unk_pct=pct(ids.count("UNK"), len(words)),
        )
        for i, name in enumerate(names):
            add(
                "recall",
                system=k,
                speaker=name,
                mapped_id="S" + str(match[i] + 1) if i in match else "",
                recall_pct=recall[i],
                ref_frames=r[:, i].sum(),
            )
        for name, m in masks.items():
            add(
                "conditions",
                system=k,
                condition=name,
                regions=len(edges(m)),
                frames=m.sum(),
                seconds=m.sum() / 100,
                speaker_s=r[m].sum() / 100,
                der=pct(loss[m].sum(), r[m].sum()),
                set_error_pct=pct((~exact[k][m]).sum(), m.sum()),
            )
        if lines:
            lookup = {f"S{j + 1}": names[i] for i, j in match.items()}
            add("attribution", system=k, **attribution(lines, k, lookup))
        if rows and c in ("ami", "notsofar"):
            ref = word_mask(rows, r, names)
            add(
                "annotation",
                system=k,
                original_overlap_s=stats(r)["overlap_s"],
                original_floor=stats(r)["floor_pct"],
                original_der=score["der"],
                word_der=evaluate(ref, h)[0]["der"],
                **stats(ref),
            )
    for q in pairs(exact, masks):
        add("complement", **q)
    rep = np.load(d / "representations.npz")
    vectors = dict(
        spatial=rep["spatial"], acoustic=ctrl["acoustic"], context=ctrl["context"]
    )
    assert np.max(np.abs(ctrl["original_first"] - vectors["spatial"][:1])) < 1e-4
    for z in common(
        r, vectors, act["spatial"].any(1), thresholds, s in M["development"]
    ):
        add("common", **z)
    if s == "OV20_session0":
        raw = rep["context_slots"].reshape(-1, 8) >= 0.5
        assert np.array_equal(raw.sum(1), act["context"].sum(1))
        for label, h in [
            ("native", act["native_context"]),
            ("small_reset_raw", raw),
            ("small_reset_linked", act["context"]),
        ]:
            add("cache", variant=label, **evaluate(r, h)[0])
        p = OUT / "small_continuous.npz"
        if p.exists():
            add(
                "cache",
                variant="small_continuous",
                **evaluate(r, np.load(p)["activity"])[0],
            )
    results = list(trials(r, names, vectors))
    for q in results:
        add("dyads", **q)
    for k in vectors:
        for gap in (2.4, 60):
            for scope in ("all", "within", "across"):
                sub = [
                    q
                    for q in results
                    if q["branch"] == k and q["scope"] == scope and q["gap_s"] == gap
                ]
                z = [q["auc"] for q in sub]
                oldauc = None
                if base and scope == "all":
                    table = read(A / ("auc.csv" if gap == 2.4 else "auc_gap60.csv"))
                    oldauc = next(
                        (
                            float(q["mean_auc"])
                            for q in table
                            if q["session"] == s and q["branch"] == k
                        ),
                        None,
                    )
                add(
                    "embedding",
                    branch=k,
                    gap_s=gap,
                    scope=scope,
                    dyads=len(z),
                    mean_auc=np.mean(z) if z else None,
                    mean_eer_pct=np.mean([q["eer_pct"] for q in sub]) if z else None,
                    p10=np.percentile(z, 10) if z else None,
                    p90=np.percentile(z, 90) if z else None,
                    prior_auc=oldauc,
                )


def summarize():
    for label in ["base", "extension", "base_no_dev", "all_no_dev"]:
        for k in BRANCHES:
            rows = [
                q
                for q in B["scores"]
                if q["system"] == k
                and q.get("speaker_frames")
                and (
                    q["subset"] == label
                    or (
                        label.endswith("no_dev")
                        and q["role"] != "development"
                        and (label == "all_no_dev" or q["subset"] == "base")
                    )
                )
            ]
            if not rows:
                continue
            B["summary"].append(
                dict(
                    group=label,
                    system=k,
                    n=len(rows),
                    speaker_s=sum(q["speaker_frames"] for q in rows) / 100,
                    micro_der=pct(
                        sum(q["error_frames"] for q in rows),
                        sum(q["speaker_frames"] for q in rows),
                    ),
                    macro_der=np.mean([q["der"] for q in rows]),
                    corpus_balanced_der=np.mean(
                        [
                            np.mean([q["der"] for q in rows if q["dataset"] == c])
                            for c in set(q["dataset"] for q in rows)
                        ]
                    ),
                )
            )
    if not B["skipped"]:
        B["skipped"].append(dict(reason="None"))
    for file, records in B.items():
        save(file, records)


def main():
    assert (
        sha(ROOT / "review/manifest.json")
        == (ROOT / "review/manifest.sha256").read_text().split()[0]
    )
    thresholds = {}
    for p in sorted(A.glob("*.csv")):
        B["hashes"].append(
            dict(
                session="shared",
                path=str(p.relative_to(ROOT)),
                sha256=sha(p),
                check="read-only prior analysis",
            )
        )

    for group in ("baseline", "extension"):
        if group == "extension" and "--public" in sys.argv:
            break
        for s, c in M[group].items():
            if "--public" in sys.argv and c == "wolf":
                continue
            print(s, flush=True)
            process(s, c, group == "baseline", thresholds)
    summarize()


if __name__ == "__main__":
    main()
