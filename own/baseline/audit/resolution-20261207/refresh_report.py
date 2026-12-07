"""Update the Korean handoff from completed native measurements across the two queues."""
import fcntl
import json
import re
import subprocess
import sys
from statistics import median
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parents[1]
begin="<!-- validated-long-runs -->"
end="<!-- end-validated-long-runs -->"


def read(p):
    return json.loads(p.read_bytes())


def dry_task_hits(gemma, step):
    counts = []
    for task in ("T1","T2","T3","T4"):
        results = [read(path) for path in (gemma/f"tasks-dry-{step}").glob(f"{task}-*.json")]
        assert len({row["id"] for row in results}) == len(results) == 4
        assert all(row["step"] == step and row["task"] == task for row in results)
        counts.append(sum(row["free_pair"]["strictly_prefers_own_on_both"] for row in results))
    return "·".join(f"{n}/4" for n in counts)


def development_summary(gemma, step):
    from gemma_bearing_scores import parse_fields
    folder = gemma/f"t1-controls-{step}"
    summary = read(folder/"summary.json")
    rows = [read(path) for path in folder.glob("val-t1-*.json")]
    assert len({row["id"] for row in rows}) == len(rows) == summary["n"] == 32
    assert all(row["step"] == step and row["checkpoint"] == summary["checkpoint"] for row in rows)
    totals = [0,0]
    hits = [0,0]
    for row in rows:
        expected = parse_fields(row["reference"])
        assert len(expected) == 6
        voiced = any(value is not None for value in expected.values())
        totals[voiced] += 1
        hits[voiced] += expected == parse_fields(row["predictions"]["native"]["text"])
    assert sum(hits) == summary["results"]["all"]["native"]["all_fields_correct"]
    return (f"개발 dry T1–T4 자유 생성 {dry_task_hits(gemma, step)}. 전체 개발 32장면 중 위치 여섯 필드가 "
            f"모두 맞은 사례는 무음 {hits[0]}/{totals[0]}, 유성 {hits[1]}/{totals[1]}")


def measured():
    rows=[]
    def add(p, message):
        rows.append(f"- {message} [실행 증빙]({p.relative_to(root)})")
    p=here/"spatex-inverse-scores.json"
    for name,label in (("cuda-fp32","FP32"),("cuda-amp","AMP")):
        score=read(p).get(name,{})
        if score.get("complete"):
            native,projected=(score["changes"][key] for key in ("native","projected"))
            add(p,f"SPATEX GPU {label} 3,500장면에서 단일·배치 추론의 GCC-PHAT lag가 다른 마이크 쌍은 원본 {native['changed_pairs']:,}개, DC/Nyquist 교정 후 {projected['changed_pairs']:,}개였다.")
    p=here/"spatex-mirror-cues/complete.json"
    if p.exists():
        for split, label in (("train","훈련"),("dev","개발")):
            totals = read(p)
            fixed = totals[f"{split}-single_adam_3400"]["all"]
            public = totals[f"{split}-variable_epoch_85"]["all"]
            assert fixed["requests"] == public["requests"] == 32
            add(p,f"SPATEX {label} 고정 파형에서 실제 방위와 거울 방위 입력의 quiet-target 성공은 "
                  f"fixed-4 {fixed['actual']['quiet_hit']}/32·{fixed['mirror']['quiet_hit']}/32, "
                  f"공개 epoch 85 {public['actual']['quiet_hit']}/32·{public['mirror']['quiet_hit']}/32였다. "
                  f"실제 방위의 CPU FP32 두 목표 선택이 기존 GPU AMP와 모두 같은 요청은 모델별 "
                  f"{fixed['cpu_gpu_native_equal']}/32·{public['cpu_gpu_native_equal']}/32였다.")
    p=here/"spatex-amp-cross/complete.json"
    if p.exists():
        x=read(p)
        add(p,f"AMP 교정 후 남은 {x['affected_pairs']}쌍 중 스펙트럼을 따르는 쌍은 {x['lag_tracks_spectrum']}개, 역변환 배치 크기를 따르는 쌍은 {x['lag_tracks_inverse_batch']}개였다.")
    p=here.parent/"diarizen-v2-followup/full-meeting/complete.json"
    if p.exists():
        x=read(p)
        assert x["recordings"]==20
        a,b=(x["pooled"][side]["DER_percent"] for side in ("release","comparison"))
        tab=(p.parent/"per-record.tsv").read_text().splitlines()[1:]
        add(p,f"DiariZen v2 동일 PCM 20회의 RTTM 바이트 일치는 {sum(line.split(chr(9))[-1]=='True' for line in tab)}/20, 두 설치의 pooled DER는 {a:.8f}%와 {b:.8f}%였다.")
        roster=read(p.parent/"preregistration.json")["native_roster"]
        recordings=[read(p.parent/uid/"stages.json")["stages"] for uid in roster]
        powerset=[s for meeting in recordings for key,s in meeting.items() if key.startswith("powerset-")]
        changed=sum(s["argmax_mismatches"] for s in powerset)
        frames=sum(s["shape"][0][0]*s["shape"][0][1] for s in powerset)
        embeddings=sum(s["embeddings"]["byte_equal"] for s in recordings)
        partition=sum(s["active_assignments"]["same_partition"] for s in recordings)
        add(p.parent/"per-record.tsv",f"같은 PCM에서 powerset argmax 차이는 {changed:,}/{frames:,}개 창 내부 프레임(중첩 포함)이었다. 20개 회의 중 embedding 바이트가 같은 회의는 {embeddings}개, 활성 슬롯의 화자 분할이 같은 회의는 {partition}개였다. 회의별 중간 배열 비교는 각 녹음의 stages.json에 있다.")
    p=here/"diarizen-repeatable.json"
    if p.exists():
        for model,x in read(p).items():
            add(p,f"{model}의 repeatable SoX 20회의 두 설치 DER는 {x['der'][0]}%와 {x['der'][1]}%, 바이트 일치 RTTM은 {x['byte_identical']}/20이었다.")
    p=here/"diarizen-cross/complete.json"
    if p.exists():
        parts=[f"{k} {v['recovered_partitions']}/20" for k,v in read(p).items()]
        add(p,"DiariZen 과거 PCM 재주입 후 원래 화자 분할을 복원한 회의 수는 "+", ".join(parts)+"였다.")
    p=here/"community-cross/complete.json"
    if p.exists():
        x=read(p)
        add(p,f"Community-1 MSDWild 화자 분할이 바뀐 {x['changed_partitions']}개 녹음 중 clustering 교차 적용 후 8월 판본의 분할이 복원된 녹음은 {x['crossed_matches']}개였다.")
    p=here/"spatex-room-resampling/dev-304.json"
    if not p.exists():
        p=here/"spatex-room-resampling/dev-128.json"
    if p.exists():
        x=read(p)
        a=x["fixed_room_control"]
        add(p,f"SPATEX의 발화·방위·학습량을 맞춘 Adam {x['adam']:,}에서 같은 방을 쓰면 개발 방향 전환 {a['joint']}/48, quiet-target {a['quiet']}/32였고, 방·RIR을 새로 뽑으면 {x['joint']}/48, {x['quiet']}/32였다.")
        levels=[sum(r["joint"] for r in x["rows"] if r["level"]==gain) for gain in (-9,0,9)]
        unequal=[r for r in x["rows"] if r["quiet_target"] is not None]
        louder=sum(r["chosen"][:2]==[1-r["quiet_target"]]*2 for r in unequal)
        add(p,f"새 방 학습 분기의 −9/0/+9 dB 개발 장면에서 두 방위가 모두 맞은 수는 각각 {levels[0]}/16, {levels[1]}/16, {levels[2]}/16이었다. 음량이 다른 {len(unequal)}개 장면 중 {louder}개에서 두 방향 요청 모두 더 큰 화자를 선택했다.")
    for count in (304,128):
        p=here/f"spatex-direction-resampling/dev-{count:03d}.json"
        if p.exists():
            x=read(p)
            a=x["fixed_direction_control"]
            add(p,f"같은 방·음원·음량의 Adam {x['adam']:,} 대조에서 훈련 방위를 새로 뽑아 {x['different_encoded_bearings']}개 방위를 사용했다. 개발 방향 전환은 고정 방위 {a['joint']}/48, 새 방위 {x['joint']}/48이고 quiet-target은 각각 {a['quiet']}/32, {x['quiet']}/32였다.")
            break
    p=here/"phase-carry-silence.json"
    if p.exists():
        x=read(p)
        target=x["independent_utterances_512"]["corrected"]
        add(p,f"PhaseCoder Adam {x['endpoint_adam']:,}에서 무음 입력 {x['corrected_waveforms']}개의 정답을 교정한 뒤 독립 512개 Acc@10은 {target['acc10']}%였고, 방위 클래스 {sum(n>0 for n in target['class_histogram'])}종을 출력했다.")
    p=here/"gemma-decode-1071/complete.json"
    if p.exists():
        x=read(p)
        add(p,f"Gemma Adam 1,071에서 기존 160토큰 안에 종료한 개발 응답은 {x['ended_by_160']}/{x['dev_responses']}개였다. 나머지 중 논문의 1,024토큰 안에 종료한 응답은 {x['limit_1024'].get('now_ended',0)}개였다.")
    p=here/"nemo-stable-full-comparison.json"
    if p.exists():
        x=read(p)["scores"]
        add(p,f"Nemotron의 16 GiB 고정밀 Linear·Conv1d 전체 AMI 실험에서 DER는 A {x['stable_kernels_A']['DER_percent']:.8f}%, B {x['stable_kernels_B']['DER_percent']:.8f}%였다.")
    gemma = here.parent / "final-20261206/gemma"
    # The four recurring development pairs measure the training trajectory.
    # Full development and original G3 use separate files and denominators.
    sys.path.insert(0,str(here))
    from gemma_bearing_scores import compare, parse_fields
    for receipt in sorted((gemma/"matched-dev").glob("dev-*.json"), reverse=True):
        saved = read(receipt)
        dev = [row for row in saved["rows"] if row["split"] == "val"]
        if len(dev) != 4 or any(len(row.get("generation", [])) != 2 for row in dev):
            continue
        totals = compare((r["id"],r["answer"],r["generation"]) for r in dev)["totals"]
        fields = {(field, i) for i in (1,2) for field in ("azimuth_degrees","elevation_degrees","distance_meters")}
        exact = 0
        for r in dev:
            for answer, prediction in zip(r["answer"], r["generation"], strict=True):
                expected = parse_fields(answer)
                assert expected.keys() == fields
                exact += expected == parse_fields(prediction["text"])
        add(receipt, f"Gemma Adam {saved['step']:,} 반복 개발 4쌍에서 두 방향의 절대 방위가 모두 정확한 화자는 "
            f"{totals['exact_absolute_both']}/{totals['active_speakers']}, 정확히 180° 반응한 화자는 "
            f"{totals['exact_180_response']}/{totals['active_speakers']}였다. 생성 답변의 여섯 위치 필드 완전 일치는 {exact}/8이었다.")
        break
    for step in (2000, 11000):
        verdict_path = gemma / f"original-g3-{step}/g3-verdict.json"
        if not verdict_path.is_file():
            continue
        verdict = read(verdict_path)
        assert verdict["step"] == step and verdict["official_sft_measured_cells"] == 0
        tags = ("T1", "T2", "T3", "T4")
        hits = [verdict["hits"][task] for task in tags]
        assert all(len(verdict["cases"][task]) == 2 for task in tags)
        add(verdict_path, f"Gemma T1-first Adam {step:,}에서 기존 G3 방향 대조는 {sum(hits)}/8이었다. "
            + "T1–T4 순으로 " + "·".join(f"{n}/2" for n in hits) + "였다.")
        dry = gemma / f"tasks-dry-{step}"
        add(dry, f"같은 Adam {step:,}의 dry mono 개발 자유 생성에서 양쪽 실제 위치를 선호한 쌍은 T1–T4 순으로 "
            + dry_task_hits(gemma, step) + "였다.")
    p=here/"gemma-local-final.json"
    if p.exists():
        cells=read(p)["local_cells"]
        count=sum(c["local"] is not None for c in cells)
        add(p,f"Gemma 완성된 로컬 checkpoint의 재구성 데이터 평가에서 두 채점기가 유효한 수치를 산출한 셀은 {count}/{len(cells)}개였다. 저자 공식 셀 완료 수는 0/24다.")
    p=here/"lseend-s5-cli.json"
    if p.exists():
        x=read(p)
        equality="일치했다" if x["byte_equal"] else "달랐다"
        add(p,f"LS-EEND의 AMI TS3004b 전체 녹음에서 5슬롯을 사용한 공통 recurrent CLI의 {x['cli_turns']:,}개 발화 구간은 보존한 5슬롯 posterior에서 만든 {x['native_turns']:,}개 구간과 바이트 단위로 {equality}.")
    p=here/"lseend-frontends/complete.json"
    if p.exists():
        results=read(p)
        for uid in ("TS3004b","IB4001"):
            count=lambda front:sum(results[f"{uid}-{front}-{mode}"] for mode in ("batch","streaming"))
            add(p,f"LS-EEND {uid}에서 원본 AMI RTTM과 바이트 일치한 decoder는 단일 WAV 판독 시 {count('wav')}/2개, 공식 Kaldi 일반 파일 판독 시 {count('kaldi-file')}/2개였다.")
    return "\n".join(rows)


def training_progress(head):
    sys.path.insert(0,str(here.parent/"final-20261206"))
    from gemma_journal import read_commits
    commits=here.parent/"final-20261206/gemma/commits.jsonl"
    # The training driver appends this record after the atomic checkpoint replacement.
    rows, _, _ = read_commits(commits)
    recent=rows[-50:]
    if not recent:
        return head
    step=recent[-1]["step"]
    head=re.sub(r"(\| Gemma T1-first \| Adam )[0-9,]+ 저장",lambda m:f"{m[1]}{step:,} 저장",head,count=1)
    for tested in (11000,2000,1071):
        if (commits.parent/f"t1-controls-{tested}/summary.json").is_file():
            result = development_summary(commits.parent, tested)
            head=re.sub(r"(\| Gemma T1-first \| Adam [0-9,]+ 저장, )독립 평가 Adam [^\n]+",
                        lambda m: f"{m[1]}독립 평가 Adam {tested:,}. optimizer·sampler·RNG 보존 | {result} |",
                        head, count=1)
            break
    timed=[row for row in recent if row["save"] is not None]
    seconds=median(row["train"]+row["save"] for row in timed) if timed else None
    eta=[max(0,target-step)*seconds/3600 for target in (2000,11000)] if timed else []
    runtime_text=(f"Gemma {step:,}에서 최근 {len(timed)}회 저장 포함 중앙값은 {seconds:.3f}초/update였다. "
                  f"같은 처리량에서 단계 2,000까지 {eta[0]:.2f}, 로컬 11,000까지 {eta[1]:.2f} GPU시간이 필요하다."
                  if timed else f"Gemma {step:,}에서 최근 50회의 저장 시간 측정이 없어 ETA를 산출할 수 없다.")
    head=re.sub(r"Gemma [0-9,]+에서 .*?(?:GPU시간이 필요하다|ETA를 산출할 수 없다)\.",
        runtime_text,
        head,count=1)
    return head


def main():
    p=root/"FINAL_BASELINE_REPRODUCTION_REPORT.md"
    with (root/".artifacts/resolution-report.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        text=p.read_text()
        section=begin+"\n### 완료된 전체 평가와 등록 대조\n\n"+measured()+"\n"+end+"\n\n"
        if begin in text:
            head,remaining=text.split(begin,1)
            _,tail=remaining.split(end+"\n\n",1)
        else:
            marker="## 12월 4일 09:00 KST 최종 결과"
            head,tail=text.split(marker,1)
            tail=marker+tail
        head=training_progress(head)
        complete=here.parent/"diarizen-v2-followup/full-meeting/complete.json"
        if complete.exists():
            assert read(complete)["recordings"]==20
            head=head.replace("4화자 동일 PCM의 19번째 회의까지 RTTM 일치",
                              "4화자 동일 PCM 20회의 전 단계·RTTM·pooled DER 비교 완료")
            head=head.replace("AISHELL-4 전체 동일 PCM 비교 및 역사적 입력의 2·4화자 전체 교차 평가",
                              "역사적 입력의 2·4화자 전체 교차 평가 및 논문 수치 차이")
        if (here/"diarizen-cross/complete.json").exists():
            head=head.replace("역사적 입력의 2·4화자 전체 교차 평가 및 논문 수치 차이","논문 당시 PCM 및 AISHELL-4 DER 차이")
        updated=head+section+tail
        if text!=updated:
            subprocess.run([sys.executable,"-IB",str(here/"build_ledger.py")],check=True)
            temp=p.with_suffix(".pending")
            temp.write_text(updated)
            temp.replace(p)

if __name__=="__main__":
    main()
