"""Bind the Korean interpretation to the scored CSVs with explicit denominators."""

from collections import Counter
from pathlib import Path
import numpy as np
from .names import NAMES
from .tables import table_data
from .data import D, OUT, ROOT, read
from .score import pct


def table(headers, rows):
    def row(items):
        return "| " + " | ".join(map(str, items)) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *map(row, rows)])


def n(x, precision=2):
    return f"{float(x):.{precision}f}" if x not in ("", None) else "N/A"


def main():
    def load(name):
        return read(D / (name + ".csv"))

    def one(name, **kwargs):
        rows = [r for r in load(name) if all(r[k] == v for k, v in kwargs.items())]
        assert len(rows) == 1, (name, kwargs, len(rows))
        return rows[0]

    names = list(NAMES.values())
    S, A, C = names
    recordings = load("recordings")
    scored = [r for r in recordings if r["ref_ids"]]
    assert len(scored) == 17
    args = dict(
        count=len(recordings),
        hours=n(sum(float(r["end_s"]) for r in recordings) / 3600, 3),
        chunks=sum(int(r["chunks"]) for r in recordings),
        scored_hours=n(sum(float(r["end_s"]) for r in scored) / 3600, 3),
        words=sum(int(r["words"]) for r in load("regression") if r["system"] == C),
        boundary_changes=sum(
            int(q["changed_frames"]) for q in load("reproduction") if q["system"] == C
        ),
        differing_rows=sum(
            q["exact_csv_rows"] == "False"
            for q in load("regression")
            if q["system"] == C
        ),
        max_pp=n(max(abs(float(r["delta_pp"])) for r in load("reproduction")), 6),
    )
    listed, scores = table_data(load)
    indexed = {(r["session"], r["system"]): r for r in scores}
    args["supplement"] = ""
    if any(q["role"] == "supplement" for q in listed):
        q = next(q for q in listed if q["role"] == "supplement")
        alternative = load("supplement_sensitivity")
        args["supplement"] = (
            "#### WOLF 보조 평가\n\n"
            "wolf_6의 중앙 어레이 8채널을 처음부터 320.16초까지 연속 추론했다. "
            "개인 마이크는 시간축 대조에만 썼다. 기존 자료의 두 시간 후보를 비교한 결과 "
            f"헤드셋별 상대 에너지와 수동 발화 주석의 평균 AUC는 MLF 원시 시각에서 {n(q['clock_auc_raw'], 4)}, "
            f"80초 이동 시 {n(q['clock_auc_plus80'], 4)}였다. 두 헤드셋 그룹 모두 원시 시각을 지지했다. "
            "이는 간접적인 동기화 확인이며 개별 경계의 정확성을 보장하지 않는다.\n\n"
            "표에는 첫 수동 발화 시작부터 마지막 발화 끝까지 [271.98, 320.00)초를 썼다. "
            f"8개 주석 채널의 누적 화자 시간은 {q['speaker_s']}초, 동시 발화는 {q['overlap_s']}초, "
            f"구간 내부 무음은 {q['silence_s']}초다. 이 구간에서만 화자 ID를 대응했다. "
            "주석에 없는 화자의 발화는 오검출로 집계될 수 있다. "
            "선두 11.98초까지 무음으로 간주한 60초 조건의 민감도도 아래에 제시한다. "
            "두 조건 모두 기존 16개 평가 녹음의 요약과 조건별 분석에서 제외했다.\n\n"
            + table(
                ["Model", "Pred. IDs", "DER 48.02 s (%)", "DER 60 s (%)"],
                [
                    [
                        k,
                        indexed["wolf_6", k]["pred_ids"],
                        n(indexed["wolf_6", k]["der"]),
                        n(next(v["der"] for v in alternative if v["system"] == k)),
                    ]
                    for k in names
                ],
            )
            + "\n\n[평가 구간과 시간축 검증](logs/three_models/analysis/supplement_recordings.csv) · "
            "[세부 점수](logs/three_models/analysis/supplement_scores.csv) · "
            "[60초 민감도](logs/three_models/analysis/supplement_sensitivity.csv)"
        )
    args["scores"] = table(
        ["Group", "Recording", "Ref.", "Speech overlap (%)", "Min. miss (%)", *names],
        [
            [
                r["subset"],
                r["session"],
                r["ref_ids"] or "N/A",
                n(r["overlap_pct"]),
                n(r["floor_pct"]),
                *[n(indexed[r["session"], k]["der"]) for k in names],
            ]
            for r in listed
        ],
    )
    args["summary"] = table(
        ["Group", "Model", "n", "Macro DER (%)", "Micro DER (%)", "Corpus mean (%)"],
        [
            [
                r["group"],
                r["system"],
                r["n"],
                n(r["macro_der"]),
                n(r["micro_der"]),
                n(r["corpus_balanced_der"]),
            ]
            for r in load("summary")
        ],
    )
    cond = []
    for name in [
        "short",
        "long",
        "switch",
        "return",
        "single",
        "overlap",
        "silence",
        "moving_task6",
        "switch_lt2_samples",
        "switch_ge10_samples",
    ]:
        vals = [
            one("pooled_conditions", subset="combined", condition=name, system=k)
            for k in names
        ]
        v = vals[0]
        cond.append(
            [
                name,
                v["recordings"],
                v["regions"],
                n(v["seconds"]),
                *[n(r["set_error_pct"]) for r in vals],
            ]
        )
    args["conditions"] = table(["Condition", "Files", "Runs", "Time (s)", *names], cond)
    args["pairs"] = table(
        [
            "Group",
            "Condition",
            "Time (s)",
            "Both (s)",
            "First only (s)",
            "Second only (s)",
            "Neither (s)",
            "Second given first wrong (%)",
            "First given second wrong (%)",
        ],
        [
            [
                r["subset"],
                r["condition"],
                *[
                    n(r[k])
                    for k in (
                        "seconds",
                        "both_correct_s",
                        "A_only_s",
                        "B_only_s",
                        "both_wrong_s",
                        "B_given_A_wrong_pct",
                        "A_given_B_wrong_pct",
                    )
                ],
            ]
            for r in load("pooled_pairs")
            if r["A"] == S
            and r["B"] == C
            and r["condition"] in ("single", "overlap", "silence")
            and r["subset"] != "combined"
        ],
    )
    args["latency"] = table(
        ["Stage", "Chunks", "p50 (ms)", "p95 (ms)", "Max (ms)", ">240 ms", "RTF"],
        [
            [
                r["part"],
                r["chunks"],
                *[n(r[k]) for k in ("p50_ms", "p95_ms", "max_ms")],
                r["over"],
                n(r["rtf"], 4),
            ]
            for r in load("latency_summary")
        ],
    )
    comparisons = []
    for name in ["short", "switch", "return"]:
        for k in names:
            sub = [
                row
                for row in load("paired_conditions")
                if row["condition"] == name and row["system"] == k
            ]
            diff = np.array([float(row["difference_pp"]) for row in sub])
            comparisons.append(
                [
                    name,
                    k,
                    len(diff),
                    sum(diff > 0),
                    n(np.median(diff)) if len(diff) else "N/A",
                ]
            )
    args["paired"] = table(
        ["Condition", "Model", "Files", "Higher error", "Median Δ (pp)"], comparisons
    )
    diag = []
    for k in names:
        rows = [
            r
            for r in load("diagnostics")
            if r["system"] == k and r["role"] != "development"
        ]

        def total(key):
            return sum(int(r[key]) for r in rows)

        def ratio(a, b):
            return n(pct(total(a), total(b)))

        diag.append(
            [
                k,
                n(
                    pct(
                        2 * total("matched_changes"),
                        total("ref_changes") + total("pred_changes"),
                    )
                ),
                ratio("overlap_tp", "ref_overlap_frames"),
                ratio("same_id", "returns"),
                total("returns"),
                ratio("unk", "words"),
            ]
        )
    args["diag"] = table(
        [
            "Model",
            "Change F1 (%)",
            "Overlap recall (%)",
            "ID retained (%)",
            "Returns",
            "UNK (%)",
        ],
        diag,
    )
    word = []
    for k in names:
        m = [r for r in load("attribution") if r["system"] == k]

        def total_word(key):
            return sum(int(r[key]) for r in m)

        word.append(
            [
                k,
                len(m),
                total_word("ref_words"),
                total_word("matched"),
                n(
                    pct(
                        sum(total_word(key) for key in ["sub", "ins", "deleted"]),
                        total_word("ref_words"),
                    )
                ),
                total_word("wrong_speaker"),
                n(pct(total_word("wrong_speaker"), total_word("matched"))),
            ]
        )
    args["word"] = table(
        [
            "Model",
            "Files",
            "GT words",
            "Matched",
            "WER (%)",
            "Wrong ID",
            "ID error (%)",
        ],
        word,
    )
    counts = Counter(r["category"] for r in load("candidates"))
    cases = []
    for k in [*NAMES, "complement", "failure"]:
        span = [r for r in load("cases") if r["category"] == k]
        if not span:
            continue
        cases.append(
            [
                NAMES.get(k, k),
                counts[k],
                span[0]["session"],
                span[0]["asr_index"] + "–" + span[-1]["asr_index"],
                " ".join(q["word"] for q in span),
                *[
                    sum(r["reference"] == r[key + "_mapped"] for r in span)
                    for key in NAMES
                ],
            ]
        )
    args["cases"] = table(
        ["Criterion", "n", "Recording", "Index", "ASR words", "1", "2", "3"], cases
    )
    gaps = []
    for session in ("01_00015_dis", "01_00007_pre"):
        rows = [r for r in load("delay_vs_auc") if r["session"] == session]
        for desc, pred in [("<2", lambda x: x < 2), ("≥10", lambda x: x >= 10)]:
            u = [float(r["auc"]) for r in rows if pred(float(r["gap_samples"]))]
            gaps.append([session, desc, len(u), n(np.mean(u), 3) if u else "N/A"])
    args["gaps"] = table(["Recording", "Gap (samples)", "Pairs", "Mean ROC AUC"], gaps)
    args["precision"] = table(
        ["Recording", "Float DER (%)", "Decimal DER (%)", "Δ (pp)", "Changed frames"],
        [
            [
                r["session"],
                n(r["csv_der"], 6),
                n(r["exact_decimal_der"], 6),
                n(r["delta_pp"], 6),
                r["changed_frames"],
            ]
            for r in load("reproduction")
            if r["subset"] == "base" and r["system"] == C
        ],
    )
    args["evidence"] = table(
        ["Recording", "Model", "Dyads", "ROC AUC", "EER (%)"],
        [
            [
                r["session"],
                r["branch"],
                r["dyads"],
                n(r["mean_auc"], 3),
                n(r["mean_eer_pct"]),
            ]
            for r in load("embedding")
            if r["subset"] == "base" and r["scope"] == "all" and r["gap_s"] == "2.4"
        ],
    )
    content = Path(__file__).with_name("report_template.md").read_text().format(**args)
    (ROOT / "REPORT.md").write_text(content)
    (OUT / "REPORT.md").write_text(
        "[실험 보고서와 표](../../REPORT.md) · [분석 CSV](analysis/) · [그림](../../figures/README.md)\n"
    )


if __name__ == "__main__":
    main()
