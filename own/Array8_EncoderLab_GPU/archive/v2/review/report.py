"""Regenerate numerical report sections and score summaries."""

from .data import D, OUT, read
from .words import BRANCHES


def number(v):
    return f"{float(v):.2f}" if v != "" else "N/A"


def table(keys, rows):
    def row(items):
        return "| " + " | ".join(map(str, items)) + " |"

    return "\n".join([row(keys), row(["---"] * len(keys)), *[row(q) for q in rows]])


def main():
    scores = read(D / "scores.csv")
    rec = read(D / "recordings.csv")
    if len(rec) < 18:
        (OUT / "PARTIAL.md").write_text(
            "완료 녹음 수 "
            + str(len(rec))
            + "건. 누락 목록과 실제 결과는 analysis/skipped.csv 및 analysis/scores.csv에 있다. 전체 표본을 가정한 기존 해설은 갱신하지 않았다."
        )
        return
    assert len(scores) == 4 * len(rec) and len(rec) == 18
    systems = ["Spatial", "Acoustic", "Tracker", "Native"]
    detail = []
    for q in rec:
        group = [r for r in scores if r["session"] == q["session"]]
        assert [r["system"] for r in group] == list(BRANCHES)
        detail.append(
            [
                q["subset"],
                q["session"],
                q["ref_ids"] or "N/A",
                number(q["end_s"]),
                number(q["overlap_pct"]),
                number(q["floor_pct"]),
                q["resets"],
                *[number(r["der"]) for r in group],
            ]
        )
    der = table(
        [
            "Set",
            "Recording",
            "IDs",
            "Seconds",
            "Overlap %",
            "Floor %",
            "Resets",
            *systems,
        ],
        detail,
    )
    summary = table(
        ["Set", "System", "Recordings", "Micro %", "Macro %", "Corpus mean %"],
        [
            [
                q["group"],
                q["system"],
                q["n"],
                *[
                    number(q[k])
                    for k in ("micro_der", "macro_der", "corpus_balanced_der")
                ],
            ]
            for q in read(D / "summary.csv")
        ],
    )
    data = read(D / "conditions.csv")
    cond = []
    for region in (
        "single",
        "short",
        "long",
        "switch",
        "return",
        "overlap",
        "moving_task6",
        "switch_lt2_samples",
        "switch_ge10_samples",
    ):
        rates = []
        for k in BRANCHES:
            sub = [
                q
                for q in data
                if q["role"] != "development"
                and q["system"] == k
                and q["condition"] == region
                and int(q["frames"])
            ]
            secs = sum(float(q["seconds"]) for q in sub)
            rates.append(
                number(
                    sum(float(q["seconds"]) * float(q["set_error_pct"]) for q in sub)
                    / secs
                )
            )
        cond.append(
            [
                region,
                len(sub),
                sum(int(q["regions"]) for q in sub),
                number(secs),
                *rates,
            ]
        )
    rq1 = table(["Condition", "Recordings", "Regions", "Seconds", *systems], cond)
    cache = read(D / "cache.csv")
    order = ["native", "small_continuous", "small_reset_raw", "small_reset_linked"]
    assert set(q["variant"] for q in cache) == set(order)
    cache.sort(key=lambda q: order.index(q["variant"]))
    controls = table(
        ["Condition", "Pred IDs", "DER %", "Miss %", "FA %", "Confusion %"],
        [
            [
                q["variant"],
                q["pred_ids"],
                *[number(q[k]) for k in ("der", "miss", "fa", "confusion")],
            ]
            for q in cache
        ],
    )
    effects = " → ".join(number(r["der"]) for r in cache)
    runtime = table(
        [
            "Recording",
            "Stage",
            "Chunks",
            "p50 ms",
            "p95 ms",
            "Over 240 ms",
            "Over %",
            "RTF",
        ],
        [
            [
                q["session"],
                q["part"],
                q["chunks"],
                number(q["p50_ms"]),
                number(q["p95_ms"]),
                q["over_240ms"],
                number(q["over_pct"]),
                f"{float(q['unpaced_rtf']):.4f}",
            ]
            for q in read(OUT / "runtime.csv")
        ],
    )
    text = (OUT.parents[1] / "review/report_template.md").read_text()
    for key, v in dict(
        der=der,
        summary=summary,
        rq1=rq1,
        controls=controls,
        effects=effects,
        runtime=runtime,
    ).items():
        text = text.replace("{{" + key + "}}", v)
    (OUT / "REPORT.md").write_text(text)


if __name__ == "__main__":
    main()
