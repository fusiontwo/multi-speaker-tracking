"""Build unfiltered numerical reports without rendering figures."""

import csv, json, hashlib
from pathlib import Path

OUT = Path("results/aggregated")
RAW = Path("results/raw")
DEST = Path("results/figure_data")
R = Path("reports")
DS = ["N01", "confirm", "N11", "stress", "prefix", "middle", "ali"]


def get(path):
    return json.loads(path.read_text())


def pct(x):
    return "N/A" if x is None else f"{x * 100:.3f}"


def header(cols):
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]


def row(cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def make():
    DEST.mkdir(exist_ok=True)
    data = {s: get(OUT / f"{s}_metrics.json") for s in DS}
    text = [
        "# E0–E5 수치 결과",
        "",
        "모든 비율은 %. 구간은 별도 실험이다. 0.32초 설정을 공통으로 썼고 latency와 RTF는 실제 측정 경로에만 기록했다. [평가 규약](evaluation_protocol.md), [엄격한 두 번째 ID](strict_second_id.md), [N01 원본 및 지연 대조](nemotron.md)를 함께 읽어야 한다.",
        "",
        "## 평가 모집단",
        "",
    ]
    fields = "records frames_s ref_s ov_frames_s spk utterances overlap_events weakevents".split()
    text += header(
        [
            "자료",
            "녹음 또는 장면",
            "초",
            "화자 초",
            "중첩 초",
            "활성 ID×녹음",
            "연속 활성",
            "중첩 사건",
            "약자 구간",
        ]
    )
    for s, models in data.items():
        m = models["nemotron"]
        text.append(
            row(
                [s]
                + [
                    f"{m[k]:.2f}"
                    if k.endswith("_s")
                    else ("N/A" if k == "weakevents" and not m[k] else int(m[k]))
                    for k in fields
                ]
            )
        )
    text += [
        "",
        "## E0, E2, E4, E5의 스트리밍 재생",
        "",
        "N01의 약자 판정은 재생 전 신호에 한정된다. N11은 에너지 VAD 의사 정답이다. 고정 ID 손상과 정확한 화자 집합의 손상을 구분한다. 각 모델은 별도 임계값으로 dev에서 선정했다.",
    ]
    metrics = "DER Miss FA Conf OVDER Weak Weak6 Recovery Damage SetDamage FP_Rate Net".split()
    for s, models in data.items():
        text += ["", f"### {s}", ""] + header(["모델", *metrics])
        for k in "nemotron tuned posterior acoustic late concat attention full efficient m5_13 best_fixed_same_gate same_groupB same_random same_energy same_coherence m6_13 contrast_13 robust_13 robust_fixed robust_groupB average_13".split():
            if k in models:
                text.append(row([k] + [pct(models[k][t]) for t in metrics]))
    text += [
        "",
        "## E1 및 E5-O 사후 ORACLE",
        "",
        "동일 직전 상태에서 네 행동의 실현 효용을 정답으로 비교했다. forced는 반드시 하나를 선택하고 gate는 보류를 허용한다. DER 최소화의 수학적 상한으로 해석하지 않는다.",
        "",
    ] + header(["자료", "모델", *metrics])
    for s, models in data.items():
        for k in ["oracle_forced", "oracle_gate"]:
            text.append(row([s, k] + [pct(models[k][t]) for t in metrics]))
    text += [
        "",
        "## E1–E5 N01 좌석 식별 진단",
        "",
        "두 화자가 블록 내 계속 활성인 1,451개 구간에서 서로 다른 두 좌석을 강제로 선택한다. 좌석 후보와 평가 구간은 사후 정보다. 전체 온라인 DER과 결합하지 않는다. 16채널 sweep 보정은 환경을 미리 측정한 조건이다. eta는 정답 좌석의 전달 패턴 보존율이다.",
        "",
    ] + header(["방법", "약한 좌석", "강한 좌석", "둘 다", "F1", "sweep eta"])
    spatial = get(OUT / "N01_spatial.json")
    spatial["SRP-PHAT16"] = get(OUT / "N01_phat.json")
    for name, d in spatial.items():
        text.append(
            row(
                [name]
                + [
                    pct(d.get(k))
                    for k in ["weak", "dominant", "both", "multi_f1", "sweep_eta"]
                ]
            )
        )
    text += [
        "",
        "## 합성 test의 방향 성능",
        "",
        "MAE는 단일 화자에서 방향을 반환한 경우의 도 단위다. 단독 Acc@10 분모에는 미반환도 포함된다. 약자 재현율과 F1의 허용 오차는 15°다.",
        "",
    ] + header(["방법", "MAE", "Acc@10", "약자 재현율", "방향 F1"])
    phase = get(RAW / "phase_test.json")
    native = phase["native_signed"]
    text.append(
        row(
            [
                "PhaseCoder signed",
                round(native["mae_solo_returned"], 3),
                *[pct(native[k]) for k in ["acc10_solo", "weak15", "f1_15"]],
            ]
        )
    )
    for k, m in {
        "mean3 probe": phase["results"]["mean3"],
        **get(OUT / "spatial_test.json"),
    }.items():
        text.append(
            row(
                [
                    "TF 정규화 정합" if k == "srp" else k,
                    round(m["mae"], 3) if "mae" in m else "N/A",
                    *[pct(m.get(t)) for t in ["acc10", "multipeak_weak15", "f1_15"]],
                ]
            )
        )
    text += [
        "",
        "## CPU 입력 시각을 맞춘 재생",
        "",
        "A1 60초부터 측정했다. q8 타이밍은 48초, 나머지는 24초다. DER만 공통 첫 24초를 사용했다. 프로세스 최대 RSS는 MiB, 지연은 ms, 처리 RTF는 대기 제외다.",
        "",
    ] + header(
        [
            "모델",
            "초",
            "DER",
            "처리 RTF",
            "벽시계 RTF",
            "E2E p50",
            "p95",
            "p99",
            "기한 초과",
            "10 ms 드롭",
            "RSS",
        ]
    )
    for m in ["nemo", "full", "efficient", "m5", "q8"]:
        d = get(RAW / f"paced_{m}.json")
        text.append(
            row(
                [
                    m,
                    d["audio_s"],
                    pct(get(OUT / "paced_accuracy.json")[m + "_100"]["der"]),
                    round(d["compute_rtf"], 4),
                    round(d["wall_rtf"], 4),
                    *[round(t, 2) for t in d["e2e_ms"]],
                    str(d["late"]) + "/" + str(d["steps"]),
                    d["dropped_10ms"],
                    round(d["maxrss"] / 2**20, 1),
                ]
            )
        )
    (R / "E0_E5_results.md").write_text("\n".join(text) + "\n")
    a = [
        "# 구성 요소 대조",
        "",
        "모든 수치는 DER(%). 가로 열은 서로 다른 모집단이다. full과 같은 너비의 입력 제거 대조는 동일 dense 층을 실행한다. 전처리까지 같다고 할 수는 없다. no_damage_loss는 복구기 학습 벌점 제거, no_damage는 M5 추론 효용의 손상 항 제거다. no_acoustic은 Nemotron posterior와 슬롯은 유지한다. allch는 정밀 공간 처리만 전체 채널을 쓴다. same_groupB는 게이트와 억제 방법을 유지하는 마이크 대조다.",
        "",
    ] + header(["방법", *DS])
    for name in dict.fromkeys(k for models in data.values() for k in models):
        if not name.startswith("oracle"):
            a.append(
                row(
                    [name]
                    + [pct(models.get(name, {}).get("DER")) for models in data.values()]
                )
            )
    a += [
        "",
        "## 장면 또는 회의별 짝지은 차이",
        "",
        "모델 DER에서 대조군 DER을 뺀 %p다. 음수는 개선을 뜻한다. 같은 방의 회의를 묶은 보조 구간도 표시했다. 각 5,000회 재표집했다.",
        "",
    ] + header(["자료", "단위", "모델", "대조군", "차이", "하한", "상한"])
    for s in DS:
        path = OUT / f"{s}_bootstrap.csv"
        if path.exists():
            for r in csv.DictReader(path.open()):
                if r["metric"] == "DER" and (r["model"], r["control"]) in [
                    ("m5_13", i)
                    for i in [
                        "nemotron",
                        "same_groupB",
                        "best_fixed_same_gate",
                        "attention",
                    ]
                ] + [
                    ("full", "nemotron"),
                    ("full", "acoustic"),
                    ("contrast_13", "same_groupB"),
                ] + [
                    ("robust_13", i)
                    for i in ["nemotron", "average_13", "robust_fixed", "robust_groupB"]
                ]:
                    a.append(
                        row(
                            [
                                s,
                                r["unit"],
                                r["model"],
                                r["control"],
                                *[pct(float(r[t])) for t in ["delta", "lo", "hi"]],
                            ]
                        )
                    )
    a += ["", "## 세 학습 seed의 변동", ""] + header(
        ["자료", "방법", "평균 DER (%)", "표본 분산 (%p²)"]
    )
    for s in DS:
        for key, d in get(OUT / f"{s}_seeds.json").items():
            a.append(
                row(
                    [
                        s,
                        key,
                        pct(d["DER"]["mean"]),
                        round(1e4 * d["DER"]["variance"], 5),
                    ]
                )
            )
    (R / "ablation_results.md").write_text("\n".join(a) + "\n")
    for suffix in ("paired", "summary", "conditions", "bootstrap"):
        with (DEST / f"{suffix}.csv").open("w") as f:
            w = None
            for s in DS:
                src = OUT / f"{s}_{suffix}.csv"
                if not src.exists():
                    continue
                for r in csv.DictReader(src.open()):
                    entry = dict(experiment="OBS4-" + s, **r)
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(entry))
                        w.writeheader()
                    w.writerow(entry)
    with (DEST / "spatial.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["experiment", "method", "n", "weak", "dominant", "both", "multi_f1"]
        )
        for name, d in spatial.items():
            w.writerow(
                [
                    "OBS4-N01-posthoc",
                    name,
                    *[d[k] for k in ("n", "weak", "dominant", "both", "multi_f1")],
                ]
            )
    (DEST / "manifest.json").write_text(
        json.dumps(
            {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    *sorted(Path("configs").glob("*.sha256")),
                    *sorted(DEST.glob("*.csv")),
                    Path("data/splits/SHA256SUMS"),
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    make()
