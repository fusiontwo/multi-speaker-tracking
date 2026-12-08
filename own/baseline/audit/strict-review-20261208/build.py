"""Compare published targets with the final ledger, without changing registered decisions."""
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal, getcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
getcontext().prec = 80
MODELS = {
    "community": ("Community-1", ""), "diarizen": ("DiariZen", "2506.18623v3"),
    "dicow": ("DiCoW v3.3", "2601.19194v1"), "dixtral": ("Dixtral_QA", "2606.18134v1"),
    "nemotron": ("Nemotron-3", "2611.12246v1"), "lseend": ("LS-EEND", "2410.06670v2"),
    "spatex": ("SPATEX", "2611.03119v1"), "phasecoder": ("PhaseCoder", "2601.21124v2"),
}
HUB = json.loads((ROOT / "locks/hub.json").read_text())
NUMERIC = ("양쪽 충족", "양쪽 평가·초과", "공차 일부 미등록", "한쪽·일부 측정", "측정값 없음")
LABELS = {
    "reference_scale_invariant_signal_noise_ratio_i": "SI-SNRi", "reference_signal_noise_ratio_i": "SNRi",
    "Figure2_reference_SI_SNRi_dB": "SI-SNRi (Fig. 2)", "delta_IPD_mean": "ΔIPD",
    "delta_ILD_mean": "ΔILD", "delta_ITD_gccphat_mean": "ΔITD", "Pres_at_5_percent": "Pres@5",
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def card(model):
    info = HUB[model]
    return f"https://huggingface.co/{info['id']}/blob/{info['revision']}/README.md"


def unit(metric):
    if metric.endswith("_percent") or metric.endswith("_accuracy"):
        return "% (차이 %p)"
    if metric == "speaker_count_MAE":
        return "명"
    if metric.endswith("_deg"):
        return "°"
    if metric == "delta_ITD_gccphat_mean":
        return "µs"
    if metric == "delta_IPD_mean":
        return "rad"
    if metric in ("stoi", "pesq_nb", "ROUGE-L"):
        return "점"
    if metric in LABELS:
        return "dB"
    raise ValueError(metric)


def dec(value):
    return Decimal(value) if value != "" else None


def exact(value):
    return "" if value is None else format(value, "f")


def short(value):
    if value == "":
        return "—"
    shown = format(Decimal(value), ".6f").rstrip("0").rstrip(".")
    return shown if shown not in ("", "-0") else "0"


def pair(values):
    for ka, kb in (("A", "B"), ("strict_A", "strict_B"), ("component_A", "component_B")):
        if {ka, kb} == set(values):
            return values[ka], values[kb]
    raise ValueError(values)


def cell_rows(c, index):
    paper = json.loads(c["paper_values"])
    values = json.loads(c["final_values"])
    bounds = json.loads(c["tolerance"])
    assert paper.keys() == values.keys() == bounds.keys()
    for metric, target in paper.items():
        s = index[c["condition_id"], metric]
        assert s["paper"] == target and s["allowed_tolerance"] == bounds[metric]
        a, b = pair(values[metric])
        errors = [abs(Decimal(x) - Decimal(target)) if x else None for x in (a, b)]
        tol = dec(bounds[metric])
        excesses = [max(Decimal(0), e - tol) if e is not None and tol is not None else None for e in errors]
        model = c["model"]
        paper_url = "https://arxiv.org/abs/" + MODELS[model][1]
        if model == "community" or s["paper_table"] == "Release card dataset table":
            paper_url = card(model)
        if s["paper_table"] == "Table 1 and release card":
            paper_url += " " + card(model)
        yield dict(condition_id=c["condition_id"], model=model, dataset=c["dataset"], split=s["split"],
                   condition=c["condition"], metric=metric, unit=unit(metric), paper=target, A=a, B=b,
                   abs_error_A=exact(errors[0]), abs_error_B=exact(errors[1]), tolerance=exact(tol),
                   excess_A=exact(excesses[0]), excess_B=exact(excesses[1]), status=c["final_status"],
                   approved=c["approved_scope"], registration=s["protocol_registration"],
                   source_table=s["paper_table"], source_column=s["paper_column"], source_url=paper_url,
                   basis=c["final_measurement_basis"], component_A=s["component_A"], component_B=s["component_B"],
                   component_track=s["component_track"], component_status=s["component_status"],
                   followup=json.dumps(json.loads(c["followup_measurements"])[metric], ensure_ascii=False),
                   evidence=c["final_measurement_evidence"] if json.loads(c["final_measurement_evidence"]) else s["evidence_path"],
                   next_action=c["next_action"])


def classify(cells):
    if not any(r["A"] or r["B"] for r in cells):
        return NUMERIC[4]
    if not all(r["A"] and r["B"] for r in cells):
        return NUMERIC[3]
    if not all(r["tolerance"] for r in cells):
        return NUMERIC[2]
    if any(Decimal(r[k]) > 0 for r in cells for k in ("excess_A", "excess_B")):
        return NUMERIC[1]
    return NUMERIC[0]


def percent_sensitivity(cells, extra):
    for r in cells:
        if not (r["A"] and r["B"] and r["tolerance"]):
            return False
        allowance = Decimal(r["tolerance"])
        if r["unit"].startswith("%"):
            allowance += extra
        if max(Decimal(r[k]) for k in ("abs_error_A", "abs_error_B")) > allowance:
            return False
    return True


def main():
    ledger = read_csv(ROOT / "FINAL_REPRODUCTION_LEDGER.csv")
    source = read_csv(ROOT / "research_baseline/paper_faithful/CONDITION_EVIDENCE_20261203.csv")
    index = {(r["condition_id"], r["metric"]): r for r in source}
    groups = {c["condition_id"]: list(cell_rows(c, index)) for c in ledger}
    assert len(groups) == len(ledger) == 126
    assert len(index) == len(source) == sum(map(len, groups.values())) == 283
    counts = defaultdict(Counter)
    flat = []
    for c in ledger:
        cells = groups[c["condition_id"]]
        category = classify(cells)
        counts[c["model"]][category] += 1
        counts[c["model"]]["Strict"] += c["final_status"] == "PASS"
        counts[c["model"]]["metrics"] += len(cells)
        assert c["final_status"] != "PASS" or category == NUMERIC[0]
        for row in cells:
            row["condition_numeric"] = category
            flat.append(row)
    with (HERE/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=flat[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)

    out = ["# 8개 베이스라인의 발표값과 구현값", "",
           "2026년 12월 8일 원장의 126조건·283지표를 집계했다. Gemma의 추가 24셀은 마지막 표에 있다. "
           "본문 수치는 최대 소수점 여섯 자리로 표시하며 원장의 문자열을 십진수로 읽어 판정했다. "
           "각 행의 오차는 발표값과의 절대차다. 백분율의 차이는 %p로 읽는다. —는 값이 없음을 뜻한다. "
           "[모델별 Excel](paper-vs-implementation.xlsx) · [정밀값·A/B별 초과분·근거 CSV](metrics.csv) · [원래 판정 원장](../../FINAL_REPRODUCTION_LEDGER.csv) · [판정 규칙](../../PROTOCOL.md)",
           "", "출판 수치 307셀을 보존된 원 논문 표·본문, 고정 모델 카드 또는 Figure 2 원시 자료에 다시 대조했다. "
           "Nemotron의 24개 DER는 논문과 카드 양쪽에서 교차 확인했다. 0.64초 전체 DER 및 화자 수·화자별 지표의 표적은 모델 카드에서 가져왔다. "
           "Community-1의 표적은 공개 카드이고, DiCoW AMI SDM 추정 화자의 표적은 논문 18.6%다. 이 조건의 체크포인트 카드에는 18.7%가 적혀 있다. "
           "[원본 행·파일 해시 검산](source-check.json) · [DiCoW 출처별 수치](../../evidence/inputs/dicow-published-targets.json)",
           "", "## 공차만 적용한 조건별 집계", "",
           "| 모델 | 등록 조건 | 지표 | Strict PASS | " + " | ".join(NUMERIC) + " |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    totals = sum(counts.values(), Counter())
    for m, label in [(k, v[0]) for k, v in MODELS.items()] + [(None, "전체")]:
        n = totals if m is None else counts[m]
        out.append("| " + " | ".join(map(str, [label, sum(n[k] for k in NUMERIC), n["metrics"], n["Strict"], *[n[k] for k in NUMERIC]])) + " |")

    out += ["", "양쪽 충족은 모든 지표의 최종 A/B 실측값과 등록 공차가 있고 전부 공차 안인 조건이다. "
            "일부만 측정했거나 공차가 비어 있으면 이미 관측한 오차가 커도 해당 열에 집계한다. 각 열은 상호 배타적이다. "
            "CSV의 component 및 followup은 다른 경로로 얻은 보조 측정이며 빈 최종값을 대신하지 않는다.",
            "", "## 공차 민감도", "",
            "각 조건의 모든 지표와 A/B를 유지하고 백분율 지표에만 동일한 추가 여유를 적용했다. "
            "다른 단위의 공차는 원래 값으로 계산한다. 합계는 수치 일치 조건 수이며 Strict 판정에는 반영하지 않았다.",
            "", "| 추가 여유 (%p) | 수치 일치 조건 | 기존 공차에 비해 추가로 들어오는 조건 |", "|---:|---:|---|"]
    base = {key for key, rows in groups.items() if percent_sensitivity(rows, Decimal(0))}
    for extra in ("0", "0.001", "0.005", "0.020", "0.050", "0.100"):
        matches = {k for k, rows in groups.items() if percent_sensitivity(rows, Decimal(extra))}
        added = [f"{MODELS[c['model']][0]} {c['dataset']} {c['condition']}" for c in ledger if c["condition_id"] in matches - base]
        out.append(f"| {extra} | {len(matches)}/126 | {', '.join(added) or '—'} |")
    out += ["", "## Strict PASS 기준 검토", "",
            "등록 단위는 모델·체크포인트·데이터 분할·실행 조건이다. 각 지표는 두 설치 모두에서 원장에 등록된 절대 공차 이하여야 한다. "
            "DER·WER·정확도는 통상 0.10%p, 분리 점수 0.10 dB, 방위 오차 0.10°, STOI 및 화자 수 MAE는 0.01이다. "
            "공식 입력 채널·전체 녹음·참조·가중치·전처리·디코딩·scorer·추론 재실행 근거도 요구한다. "
            "승인된 35조건 중 PASS는 27건이며, 사후에 채택한 근거를 제외하면 전체 29/126, 승인 범위 21/35다. "
            "수치 민감도 분석에는 126개를 그대로 포함했다. [Acceptance policy](../../PROTOCOL.md) · [사후 결정 목록](../../research_baseline/post_hoc_decisions.json)",
            "", "연구 운영에는 현재 Strict 열과 함께 위의 수치 충족 열, 절대 오차 및 프로토콜 확인 여부를 함께 쓰는 것이 적합하다. "
            "작은 경계 차이만 남은 결과에는 원래 점수·공차 초과분·오류 한 건의 크기를 기록하고, "
            "수치가 이미 충족된 조건은 동일 학습을 반복하기보다 남은 입력·배치·채점 근거를 확인하는 편이 적절하다. "
            "향후 새로운 허용치를 설계한다면 데이터셋의 이산 해상도, 공개값의 자릿수 및 회의 단위 변동성을 반영해 결과를 보기 전에 정할 수 있다. "
            "현재 기록에는 새 기준을 소급 적용하지 않았다.",
            "", "## 수치 일치와 Strict 판정이 갈리는 이유", "",
            "- 현행 양쪽 수치 충족 55건 중 Strict PASS는 35건이다. 남은 20건은 DiCoW 3건, Nemotron 12건, SPATEX 5건이다. "
            "DiCoW는 전체 A/B 디코딩과 재채점을 완료했지만 동결 프로토콜 승인 근거가 부족하다. Nemotron은 11건의 설치·배치 대조와 1건의 원본 MHM 혼합 명세, SPATEX는 논문 당시 실행 설정 등의 문제가 남는다. "
            "[DiCoW 판정](../../audit/completion-20261203/dicow/adjudication.md) · [검증 범위](../../FINAL_MODEL_READINESS.md)",
            "- DiCoW NOTSOFAR-1 oracle은 235,740단어 중 오류 37,482개다. 참조 16.0%와의 절대차 0.100279969%p 중 공차 초과는 0.000279969%p다. "
            "같은 분모에서 오류가 1개 더 생기면 0.0004242%p 증가해 공차 안에 든다. 그 한 단어를 이유로 디코더를 조정할 과학적 근거는 없다. "
            "[정수 오류 수](../../audit/completion-20261203/dicow/nsf-oracle-a.json) · [논문값과 모델 카드 비교](../../evidence/inputs/dicow-published-targets.json)",
            "- Nemotron은 논문 Table 1의 전체 DER 외에 모델 카드의 화자 수 정확도(SCA), 화자 수 MAE, 일부 데이터의 인원수별 DER도 모두 요구한다. "
            "최종 A/B DER가 있는 공개 23조건 중 전체 DER만 보면 18조건이 등록 공차 안이다. AliMeeting Near 30.4초는 별도 component A/B 6.41007/6.41984%까지 보면 19/24다. "
            "논문 Table 1에 실제 실린 세 latency에 한정하면 접근 가능한 18조건 중 원장 최종 양쪽 DER가 있는 17조건에서 13건, 별도 component까지 포함하면 14/18이다. "
            "20회의 SCA는 회의 1개가 5%p이고 160회의 SCA는 0.625%p다. 이때 0.10%p는 사실상 같은 수의 회의에서 화자 수를 맞히라는 기준이다.",
            "- Community-1 MSDWild의 발표 22.8%와 기존 경로 23.416193%는 공차 밖이고, 별도 8월 공개판 22.846463%는 안이다. 당시 revision이 미확인이다. "
            "DiariZen AISHELL-4의 repeatable SoX는 2화자 9.939412%, 4화자 10.049998%로 두 설치가 일치한다. 각각의 발표값 9.8%, 10.1%에 대해 4화자만 수치상 충족한다. 두 개입 모두 등록 경로와 구분했다. "
            "[MSDWild 교차 채점](../../audit/resolution-20261207/community-cross-score.json) · [AISHELL-4 대조](../../audit/resolution-20261207/diarizen-repeatable.json)",
            "- SPATEX 공개 variable-array에서 등록 공차가 있는 19/19 지표가 양쪽 모두 충족한다. 나머지 12개 지표는 등록 공차가 비어 있다. "
            "Figure 2의 긴 표적 소수는 저자 공개 signed-offset CSV에서 묶어 계산한 값이다. "
            "[공개 평가셋 점수](../../research_baseline/paper_faithful/spatex_official_20261202.csv) · [Figure 2 표적 계산](../../evidence/inputs/spatex-figure2-targets.json)",
            "- LS-EEND의 AMI 4개 DER는 약 0.233–1.097%p 차이가 나고, Dixtral NOTSOFAR-1은 약 1.377%p 차이가 난다. "
            "PhaseCoder의 LOCATA는 평가 분모를 바꾸면 고정한 예측의 정확도가 달라진다. "
            "일부 산출물은 논문보다 더 좋아 보여도 동일 프로토콜의 증거가 필요하다. [LOCATA 분모 비교](../../audit/final-20261206/locata-populations.json)",
            "", "## 모델별 전수 대조", "",
            "동일한 데이터셋의 여러 지표는 같은 조건 ID를 공유한다. 양쪽 최대 초과는 관측된 A/B 중 큰 절대오차에서 해당 공차를 뺀 양의 부분이다. "
            "한쪽만 실행한 경우에도 관측한 쪽의 초과는 표시한다. 공차·실측이 없으면 —로 표시한다. "
            "양쪽 모두 공차 안이어도 등록 상태가 다를 수 있다. 단일 물리 호스트의 두 설치이며 값이 같은 것 자체가 PASS 요건은 아니다.", ""]
    for m, (label, revision) in MODELS.items():
        source_url = "https://arxiv.org/abs/" + revision if revision else card(m)
        links = f"[{'원 논문' if revision else '고정 모델 카드'}]({source_url})"
        if m == "nemotron":
            links += f" · [고정 모델 카드]({card(m)})"
        out += [f"### {label}", "", links, "",
                "| 데이터셋 · 조건 | 발표 위치 | 지표 (단위) | 발표값 | 구현 A | 구현 B | 절대차 A / B | 공차 | 최대 초과 | 현행 상태 |",
                "|---|---|---|---:|---:|---:|---|---:|---:|---|"]
        for r in flat:
            if r["model"] != m:
                continue
            excess = [dec(r[k]) for k in ("excess_A", "excess_B") if r[k]]
            line = [r["dataset"] + " · " + r["condition"], r["source_table"], f"{LABELS.get(r['metric'], r['metric'])} ({r['unit']})",
                    short(r["paper"]), short(r["A"]), short(r["B"]), short(r["abs_error_A"]) + " / " + short(r["abs_error_B"]),
                    short(r["tolerance"]), short(exact(max(excess))) if excess else "—", r["status"]]
            out.append("| " + " | ".join(x.replace("|", "\\|") for x in line) + " |")
        out.append("")
    gemma = read_csv(ROOT / "FINAL_GEMMA_METRICS.csv")
    assert len(gemma) == 24
    out += ["### PhaseCoder Gemma 추가 24셀", "", "논문 Table 3의 spatial SFT로 등록한 Synthetic·RSL2019 각 12셀이다. 로컬 개발 G3는 3/8이며, 이 표의 정식 재현 실측은 0/24다. "
            "[원 논문](https://arxiv.org/abs/2601.21124v2) · [셀별 평가 의존성](../../FINAL_GEMMA_METRICS.csv)", "",
            "| 데이터셋 | 과제 | 지표 | 단위 | 발표값 | 구현 A | 구현 B | 상태 |", "|---|---|---|---|---:|---:|---:|---|"]
    for r in gemma:
        out.append("| " + " | ".join(r[k] or "—" for k in ("dataset", "task", "metric", "unit", "paper_value", "reproduced_A", "reproduced_B", "status")) + " |")
    (HERE/"README.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
