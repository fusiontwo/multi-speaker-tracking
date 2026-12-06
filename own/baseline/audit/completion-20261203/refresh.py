"""Join live, verified receipts to the frozen condition inventory without modifying its verdicts."""
import csv
import hashlib
import json
import shlex
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PF=ROOT/"research_baseline/paper_faithful"
AISHELL_V1="diarizen-c7cfeb8de7c67844"
AISHELL_V2="diarizen-813b06cb41dc1837"
RAMC_V2="diarizen-3414ef8e6ea5db27"
AISHELL_PANEL=ROOT/"audit/diarizen-v2-followup/full-meeting"
FAMILY={
 "community":"audit/reaudit-community/FINDINGS.md",
 "diarizen":"audit/diarizen-v2-followup/full-meeting/per-record.tsv",
 "dixtral":"audit/dixtral-meeting-followup/insertion-attribution/REPORT.md",
 "dicow":"audit/dicow-direct-20261203/README.md",
 "nemotron":"audit/nemo-phase-followup/section6/README.md",
 "lseend":"audit/completion-20261203/lseend/meetings.csv",
 "phasecoder":"research_baseline/AUTHOR_REQUESTS.md",
 "spatex":"audit/spatex-ditd-followup/README.md",
}

def read(p):
    return json.loads(p.read_bytes())

def write_csv(path,rows):
    temp=path.with_suffix(".pending")
    with temp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def paired_aishell(row):
    registration=read(AISHELL_PANEL/"preregistration.json")
    assert row['checkpoint_revision']==registration['revisions']['diarizen-v2']
    result=dict(pairs=0,powerset_batches=0,identical_powerset_batches=0,
                changed_powerset_argmax=0,equal_embeddings=0,equal_active_assignments=0,equal_rttm_der=0)
    for uid in registration['run_order']:
        folder=AISHELL_PANEL/uid
        if not (folder/'stages.json').exists():
            continue
        pair=read(folder/'stages.json')
        release,other=[read(folder/side/'score.json') for side in ('release','comparison')]
        assert release['uri']==other['uri']==uid and release['reference_sha256']==other['reference_sha256']
        rttm_equal=release['rttm_sha256']==other['rttm_sha256']
        assert pair['rttm_byte_equal']==rttm_equal
        result['pairs']+=1
        result['equal_rttm_der']+=rttm_equal and release['components_us']==other['components_us']
        stages=pair['stages']
        for key in ('embeddings','active_assignments'):
            result['equal_'+key]+=stages[key]['byte_equal']
        for key,stage in stages.items():
            if key.startswith('powerset-'):
                result['powerset_batches']+=1
                result['identical_powerset_batches']+=stage['byte_equal']
                result['changed_powerset_argmax']+=stage.get('argmax_mismatches',0)
    return result

def guarded_commands():
    section=(HERE/'RESUME.md').read_text().split('## 12:09 후속 지시로 복구한 실행 명령\n',1)[1]
    text=section.split('```bash',1)[1].split('```',1)[0]
    commands={}
    for line in text.strip().splitlines():
        fields=shlex.split(line)
        if fields[:2]!=['bash','audit/completion-20261203/resources/bound.sh']:
            continue
        name=fields[2]
        assert name not in commands and all(c.isalnum() or c=='-' for c in name)
        commands[name]=f'systemctl --user is-active --quiet baseline-{name}-1204 || {line}'
    return commands

GUARDED=guarded_commands()

def command_for(row):
    m,ds,cid=row['model'],row['dataset'].lower(),row['condition_id']
    if row['strict_status']=='PASS':
        return ('python3 -IB audit/completion-20261203/acceptance/pass_bindings.py',
                'CPU · 기존 양측 산출물', '불일치한 파일·scorer receipt의 해시를 원 등록값과 대조')
    if m=='dicow':
        if 'libri' in ds:
            return ('cat audit/completion-20261203/dicow/adjudication.md','기존 A/B 독립 점수','별도 검증 상태를 유지')
        if cid=='dicow-a2a6e52b97f9fa67':
            return ('python3 -IB audit/completion-20261203/dicow/nsf_decision.py','기존 A/B 카운트·CPU','저자의 원본 분자·분모 또는 입증된 protocol 차이를 확인')
        return ('bash audit/completion-20261203/dicow/recovery/start_after_boot.sh','CUDA 단독 · cgroup high 9/max 12 GiB, swap 0','저장 배치와 원본 토큰 SHA 검증 후 첫 누락 배치부터 재개')
    if m=='spatex' and row['paper_component']=='SPATEX fixed-4':
        return (GUARDED['fixed-matched'],'공개 85.pt 대조 · 단독 GPU · 저자 경로에는 97.pt 필요','동일 학습량의 단일 목표 및 paired 경로에서 음량·목표별 손실과 방향 전환 비교')
    if m=='spatex':
        assert row['checkpoint_revision']=='9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05'
        return (GUARDED['variable'],'동일 입력·고정 장면, RTX 5080 단독 · CPU FP32 결과 보존','일치하지 않는 녹음의 최초 연산 및 GCC-PHAT peak를 재검증')
    if m=='phasecoder' and '1.5M' in row['condition']:
        return (GUARDED['phase-replay'],'독립 1.5M 합성 Gate · 단독 CUDA · 출판 조건에는 저자 checkpoint·mask','고정 입력에서 Adam 전후의 head/encoder 교환과 label·음향 결합을 점검')
    if m=='phasecoder':
        return ('.artifacts/env/data/bin/python -IB audit/completion-20261203/phasecoder/select_author_frames.py "$AUTHOR_FRAMES_CSV" --sha256 "$SOURCE_VERIFIED_SHA256" --normalization "$AUTHOR_NORMALIZATION" --out "$NEW_NPZ"','저자 녹음·활성 프레임 명세, 기존 6M A/B posterior','manifest와 음원 해시가 다르면 해당 녹음만 원본으로 평가')
    if m=='community' and 'msdwild' in ds:
        return (GUARDED['community-august'],'원본 WAV 490개 · 2코어 · RAM high/max 4/6 GiB','저자 당시 환경과 원본 평가 manifest를 대조')
    if m=='community' and 'ramc' in ds:
        return ('cat audit/completion-20261203/acceptance/failures.csv','저자 RAMC annotation version·split 및 원본 통화자 처리 규칙','G00000000 포함 규칙을 고정한 저자 reference 수령 후 원 가설로 재채점')
    if cid==AISHELL_V1:
        return ('cat evidence/inputs/diarizen-sox-dither.json','저자의 해당 v1 평가에 사용한 20개 mono WAV 또는 SHA-256','공식 mono 입력 확보 후 동일 v1 가중치의 segmentation부터 대조')
    if cid==AISHELL_V2:
        return (GUARDED['diarizen'],'CPU 4 threads · 15/18 GiB high/max · 녹음별 native A/B','첫 상이한 segmentation·embedding·clustering·RTTM 단계의 같은 입력 비교')
    if cid==RAMC_V2:
        return ('cat audit/completion-20261203/diarizen/ramc-external-provenance.json','외부 RTTM 43개 대조 완료 · 저자 평가 manifest 필요','새 참조·UEM이 확보되면 등록된 입력과 대조')
    if m=='lseend' and 'ami' in ds:
        return ('sha256sum --check --strict -- "$AUTHOR_AMI_SHA256_MANIFEST" && '
                'test -s "$AUTHOR_EVAL_YAML" && test -d "$AUTHOR_CKPT_DIR"',
                '논문 시점 저자 SHA-256과 대상 파일, split별 8 kHz 설정·입력 또는 frame posterior',
                '저자 해시·입력과 실제 배포 파일을 대조한 뒤 RESUME.md의 LS-EEND 원본 명령으로 해당 split 실행')
    if m=='nemotron' and not row['local_execution_evidence'].startswith('blocked:'):
        return (GUARDED['nemo-first'],'최초 chunk 16 GiB GPU 단독 · 원본 행렬 24 GiB 이상','stack별 최초 텐서 차이와 최종 DER·화자 수 영향 분리')
    if m=='dixtral' and ('ami' in ds or 'notsofar' in ds) and 'qa' not in ds:
        return (GUARDED['dixtral-raw'],'검증된 공식 가중치와 원래 GPU batch · GPU 단독','정규화 출력 미일치 시 affected decoder prefix로만 근거 범위 제한')
    return (row['remaining_action'] if row['local_execution_evidence'].startswith('blocked:') else
            (row['rerun_command'] or row['component_command'] or row['remaining_action']),
            row['access_gate'] or row['registered_asset_class'],row['remaining_action'])

def classify(row):
    model=row["model"]
    cid=row["condition_id"]
    action=row["remaining_action"]
    evidence=FAMILY[model]
    if row["strict_status"]=="PASS":
        return "실제 해결 완료","STRICT PASS","기존 판정·증빙 보존",row["evidence_path"]
    if cid in ("dicow-4e412db5c1554a88","dicow-c89526e8f05b76e2"):
        return "실제 해결 완료","NUMERICALLY MATCHED BUT NOT PROMOTED","사용자 결정으로 별도 검증 완료","audit/completion-20261203/dicow/adjudication.md"
    if model=="dicow":
        mode="oracle" if "oracle" in row["condition"].lower() else "diar"
        outcome=HERE/"dicow/nsf-decisions.json"
        if outcome.exists() and cid in read(outcome):
            decision=read(outcome)[cid]
            verdict=decision["status"]
            if decision["launcher_check"]=="paired last-target comparison pending":
                return ("수정 후 재평가 중",decision["direct_numeric_status"]+" · 마지막 배치 검증 중",
                        "두 설치의 마지막 단독 화자와 공식 분산 sampler의 동반 배치를 대조",str(outcome.relative_to(ROOT)))
            action="기존 판정 범위 유지" if verdict.startswith("NUMERICALLY") else "녹음별 오류와 공식 조건 차이를 비교"
            return "실제 해결 완료" if verdict.startswith("NUMERICALLY") else "원인 미확정",verdict,action,str(outcome.relative_to(ROOT))
        parts=[]
        paths=[]
        for side in ("a","b"):
            path=HERE/"dicow"/f"nsf-{mode}-{side}.json"
            if path.is_file():
                receipt=read(path)
                assert receipt["verified"] and receipt["sessions"]==160
                parts.append(f"{side.upper()} 160/160, tcpWER {receipt['tcpwer']:.6f}%")
                paths.append(str(path.relative_to(ROOT)))
            elif mode=='diar' and side=='b' and (ROOT/'.artifacts/outputs/dicow-nsf-b-token-recovery/events.jsonl').is_file():
                stored=len(list((ROOT/'.artifacts/outputs/dicow-nsf-b-token-recovery/tokens').glob('[0-9]*.json')))
                parts.append(f"B 자원 감독하에 {stored}/389 배치 저장")
                paths.append("audit/completion-20261203/dicow/recovery/registration.md")
                prefix=HERE/'dicow/track-coverage/prefix-tokens.json'
                if prefix.is_file():
                    audit=read(prefix)
                    empty=[v for v in audit['rows'] if v['role']=='A-empty']
                    count=sum(v['only_decoder_control_ids'] for v in empty)
                    assert audit['completed_B_batches']<=stored and len(empty)<=8
                    if 'verified_unique_label_owners' in audit:
                        parts.append(f"B 화자 라벨 {audit['verified_unique_label_owners']}/777 검증, "
                                     f"전 화자 raw 토큰이 저장된 녹음 {audit['recordings_all_raw_tracks']}/160")
                    parts.append(f"A 무전사 8트랙 중 B raw 확인 {len(empty)}, 제어 토큰만 나온 트랙 {count}")
                    paths.append(str(prefix.relative_to(ROOT)))
                tail=HERE/'dicow/track-coverage/eighth-target.json'
                if tail.is_file():
                    checked=read(tail)
                    assert checked['prefix_report_sha256']==hashlib.sha256(prefix.read_bytes()).hexdigest()
                    parts.append(f"A에서 무전사인 8개 중 B 제어 토큰만 생성 {checked['controls_only_among_eight_A_empty']}/8, 대조 화자 어휘 생성 {checked['positive_among_eight_matched_speakers']}/8")
                    paths.append(str(tail.relative_to(ROOT)))
                lexical=HERE/'dicow/track-coverage/prefix-words.json'
                if lexical.is_file():
                    subset=read(lexical)
                    assert subset['B_batches']<=stored
                    matches=subset['totals']
                    parts.append(f"B 저장분 {subset['complete_identical_meetings']}개 녹음, "
                                 f"타임스탬프·정규화 어휘가 같은 구간 {matches['equal_segment_rows']}/{matches['A_segments']}")
                    paths.append(str(lexical.relative_to(ROOT)))
            else:
                parts.append(f"{side.upper()} 전체 평가 대기 또는 진행 중")
        return ("수정 후 재평가 중"," · ".join(parts),
                "각 설치의 160개 녹음, 화자 소속·공식 tcpWER·독립 DP 및 배치 비교",
                " | ".join(paths) or "audit/completion-20261203/dicow/follow_nsf.py")
    if row["local_execution_evidence"].startswith("blocked:"):
        if model=="spatex":
            cue=HERE/'spatex/single/cue-identity.json'
            update="저자 fixed-4 checkpoint 미배포"
            sources=["audit/completion-20261203/spatex/author-release.json"]
            if cue.is_file():
                result=read(cue)
                nearest=sum(v.get('target_nearest',0) for v in result['classifications'] if v['mode']=='official_integer')
                update+=f" · 독립 학습 자료의 정수 cue와 실제 가장 가까운 화자 일치 {nearest}/{result['checked']}"
                sources.append(str(cue.relative_to(ROOT)))
            all_cues=HERE/'spatex/native-standard/three-requests.json'
            if all_cues.is_file():
                arms=read(all_cues)['arms']
                update+=f" · 세 방향 전부 성공 단일목표 {arms['standard']['counts']['all_three']}/16, 공개 85.pt {arms['release85']['counts']['all_three']}/16"
                sources.append(str(all_cues.relative_to(ROOT)))
            return "외부 자원 BLOCKED",update,"저자 97.pt 수령 후 해당 공식 조건 실행. 독립 학습은 별도 Gate 3"," | ".join(sources)
        if model=="phasecoder" and "1.5M" in row["condition"]:
            prior=HERE/'phasecoder/prior-timeline.json'
            detail="저자 1.5M 가중치 미공개. 독립 학습은 +50° 붕괴 원인 미확정"
            evidence_paths=["audit/completion-20261203/phasecoder/replay/registration.md"]
            if prior.is_file():
                periods=read(prior)['periods']
                intermediate=[periods[k] for k in ('1000-16000','17000-47000')]
                actual=sum(p['matches_on_possible']['chronological'] for p in intermediate)
                possible=sum(p['with_common_candidate'] for p in intermediate)
                detail+=f" · 고정 표현 AdamW의 중간 시점 상수 방향 일치 {actual}/{possible}"
                evidence_paths.append(str(prior.relative_to(ROOT)))
            return ("외부 자원 BLOCKED", detail,
                    "저자 가중치와 공식 평가 프레임 수령 시 이 split을 재평가한다. 독립 경로에서는 "
                    "동일 seed의 최초 붕괴를 재현하고 새 배열, Gate 4·5를 통과한 뒤 본학습한다.",
                    " | ".join(evidence_paths))
        return "외부 자원 BLOCKED","공식 접근 또는 자산 필요",action,row["action_source"]
    if model=="phasecoder":
        needed={
            "phasecoder-41534eecf1a97d19":"RSL dev 목록 확인. 원본 개발 음성 25,920개 중 A/B 4채널 평가 25,919개·원본 stereo 1개. 논문 train 26,199개와 Table 1 dev 명단·speech mask 확인",
            "phasecoder-dc7ab2d6036ceff6":"공개 test 전체 80개는 양측에 확보. 원 저자 speech mask·무발화 출력 처리·집계 규칙으로 채점",
            "phasecoder-5ae45567aeca9d7a":"정적 task 1은 16개. 공개 task 2의 15개 중 저자 14개 ID 및 프레임별 speech/source 규칙 확인",
            "phasecoder-43d14d5387a7d3bd":"본문 §4.1 이동 음원 MAE 9.85°의 실제 녹음 목록·배열·시간축·speech mask 확인. 저자 예시 Figure 4는 별도로 보존",
        }
        return "외부 자원 BLOCKED","공식 6M 논문 프로토콜",needed[cid],"audit/completion-20261203/phasecoder/release-protocol.json"
    if model=="spatex":
        if cid=="spatex-67e21df4a4aa6a37":
            fp32=HERE/"variable/target-1000.json"
            second=HERE/"variable/fp32-B-result.json"
            if fp32.is_file():
                if second.is_file():
                    result=read(second)
                    verdict=(f"CPU FP32 A {result['cpu_A_us']:.6f}, B {result['cpu_B_us']:.6f} µs · "
                             f"장면별 lag 일치 {result['cpu_lag_vector_equal']}/{result['n']} · dITD 사전 등록 공차 없음")
                    peak_file = HERE/'variable/archived-peaks.json'
                    peak_ref = ''
                    if peak_file.is_file():
                        panel = read(peak_file)['pooled']['pred_near']
                        verdict += (f" · CPU 근접 피크가 있는 장면 {panel['any']['changed']}/{panel['any']['scenes']}, "
                                    f"없는 장면 {panel['none']['changed']}/{panel['none']['scenes']}에서 AMP 점수 차이")
                        peak_ref = " | " + str(peak_file.relative_to(ROOT))
                    acoustics=HERE/'variable/perceptual-panel.json'
                    if acoustics.is_file():
                        checked=read(acoustics)
                        assert all(checked['metric_control']['passes'].values())
                        changed=checked['groups']['different_lag_sum']['n']
                        total=checked['groups']['all']['n']
                        verdict+=f" · 7개 신호 지표를 대조한 보관 파형 {total}개 중 dITD 오차합 차이 {changed}개"
                        peak_ref+=" | "+str(acoustics.relative_to(ROOT))
                    return ("원인 미확정",verdict,"GPU FP32·FP16 및 배치 크기를 분리한 뒤 동일 evaluator에서 전체 지표 비교",
                            str(second.relative_to(ROOT))+" | audit/completion-20261203/variable/release-protocol.json"+peak_ref)
                value=read(fp32)
                return ("수정 후 재평가 중",f"CPU FP32 A {value['pooled_us']:.6f} µs, {value['complete_scenes']}장면",
                        "설치 B의 동일 원본 장면 및 파형 검증",str(fp32.relative_to(ROOT)))
            finish=HERE/"variable/scenes-full.jsonl.gz"
            if finish.is_file():
                source=ROOT/"audit/spatex-ditd-followup/summary.json"
                pooled=read(source)["pooled_9_10_unmatched"]
                assert pooled["scenes"]==1000
                if pooled["independent_vs_release_different_scenes"]:
                    action="동일 출력에서 scorer가 갈리는 장면과 마이크 쌍의 부호·lag·동점 처리 검증"
                else:
                    action="공식·독립 scorer가 같은 파형에서 일치. 저자의 9·10채널 장면별 추정 출력 또는 점수로 논문과 처음 다른 장면 확인"
                return "원인 미확정","PAPER-FAITHFUL / MISMATCH",action,str(source.relative_to(ROOT))
            return "수정 후 재평가 중","PAPER-FAITHFUL / MISMATCH","9ch와 10ch 각 500장면의 원래 가중치·공식/독립 점수·signed lags 대조",evidence
        return "실제 해결 완료","POST-HOC VERIFIED","공개 85.pt의 후속 수치 검증을 12월 1일 동결 판정과 함께 보존","evidence/inputs/spatex-paperfaithful-tolerance-20261202.json"
    if model=="community" and "MSDWILD" in row["dataset"].upper() and (HERE/"community/crops/coverage.json").exists():
        vbx=HERE/'community/branch-scope.json'
        finding="PAPER-FAITHFUL / MISMATCH · 두 리더의 490개 전체 파일과 31,313개 임베딩 입력 PCM 일치"
        sources=["audit/completion-20261203/community/crops/coverage.json"]
        if vbx.is_file():
            finding+=f" · 자동 화자 수 KMeans 분기 배제 {read(vbx)['count_fallback_excluded_on_both']}/490"
            sources.append(str(vbx.relative_to(ROOT)))
        normalization=HERE/'community/vbx-normalization.json'
        if normalization.is_file():
            bound=read(normalization)['finite_normalization_bound']
            finding+=f" · 나머지 {bound['remaining_from_single_label']}개에서도 유한 정규화 시 최대 혼합계수 하한이 임계값의 {bound['remaining_cutoff_multiple']:,.0f}배"
            sources.append(str(normalization.relative_to(ROOT)))
        return ("원인 미확정",finding,"당시 benchmark의 segmentation·embedding 또는 clustering 중간 산출물과 등록된 동일 입력을 대조",
                " | ".join(sources))
    if cid==AISHELL_V1:
        return ('원인 미확정','PAPER-FAITHFUL / MISMATCH','2-speaker overlap checkpoint의 원본 mono 입력과 clock-seeded SoX 변환 출처 확보',row['evidence_path'])
    if cid==AISHELL_V2:
        return "원인 미확정","PAPER-FAITHFUL / MISMATCH","AISHELL-4 v2 20회의 두 PyTorch 버전 출력을 완료한 후 해당 checkpoint에서만 가설 판정",evidence
    if cid in ('dixtral-d6b6e19622127b1c','dixtral-14786e75dc303cf8') and (HERE/'dixtral/length-bounds.json').is_file():
        corpus = 'nsf' if cid == 'dixtral-d6b6e19622127b1c' else 'ami-sdm'
        v = read(HERE/'dixtral/length-bounds.json')['totals'][corpus]
        return ("원인 미확정", f"최종 단어 수만으로 화자 배정과 무관하게 전체 삽입 {v['official_insertions']}개 중 최소 {v['minimum_under_any_assignment']}개 필요",
                "원래 2-stream 배치 순서로 GPU decoder token·구간 조립 최초 발생 위치 검증",
                "audit/completion-20261203/dixtral/length-bounds.json | audit/completion-20261203/dixtral/replay.py")
    if model=='lseend' and 'ami' in row['dataset'].lower() and (HERE/'lseend/checkpoint-metadata.json').is_file():
        v=read(HERE/'lseend/checkpoint-metadata.json')
        return ("원인 미확정",f"{row['strict_status']} · 현재 저자 AMI 배포와 SHA 일치, FP32 tensor {v['checkpoint_tensor_entries']}개, 전처리·평가 설정 미수록",
                "논문 당시 AMI checkpoint hash·8 kHz 명령·회의별 출력 확인",
                "audit/completion-20261203/lseend/meetings.csv | audit/completion-20261203/lseend/public-checkpoint.json | audit/completion-20261203/lseend/checkpoint-metadata.json")
    if model=="nemotron":
        return "원인 미확정",row["strict_status"],"기록별 posterior/화자 수와 공식 후처리 비교. ≥24GB CUDA 원본 경로는 별도 외부 장비 대기",evidence
    return "원인 미확정",row["strict_status"],action,evidence


def main():
    src=PF/"CONDITION_EVIDENCE_20261203.csv"
    paused_path=HERE/"resources/paused-by-capture-guard.json"
    paused=read(paused_path) if paused_path.exists() else {}
    grouped=defaultdict(list)
    for line,row in enumerate(csv.DictReader(src.open()),2):
        grouped[row["condition_id"]].append((line,row))
    assert len(grouped)==126 and sum(map(len,grouped.values()))==283
    records=[]
    for cid,group in grouped.items():
        row=group[0][1]
        status,judgement,action,evidence=classify(row)
        affected=(row["model"]=="dicow" and status=="수정 후 재평가 중" and "dicow-direct-20261203" in paused
                  or cid=="spatex-67e21df4a4aa6a37" and status=="수정 후 재평가 중" and "spatex-ditd-fullscene-cpu" in paused
                  or cid==AISHELL_V2 and status=="원인 미확정"
                  and "diarizen-v2-aishell4-full-cpu" in paused)
        if affected:
            status="외부 자원 BLOCKED"
            action="RECOVER-16 저장 공간 보호로 일시 정지. 공간 회복 후 기존 실행을 재개해 "+action
        commands=list(dict.fromkeys(v[key] for _,v in group for key in ("rerun_command","component_command") if v[key]))
        command,resources,failure=command_for(row)
        measured=[dict(metric=v['metric'],frozen_A=v['strict_A'],frozen_B=v['strict_B'],
                       component_A=v['component_A'],component_B=v['component_B'],component=v['component'],
                       followup_A=v['followup_A'],followup_B=v.get('followup_B','')) for _,v in group]
        if cid==AISHELL_V2:
            result=paired_aishell(row)
            measured[0]['torch_2_1_1_vs_2_8']=result
            judgement+=f" · {result['pairs']}/20 중 RTTM·DER 성분 일치 {result['equal_rttm_der']}회"
            evidence+=' | audit/diarizen-v2-followup/full-meeting/preregistration.json'
            cached = HERE / 'diarizen/meeting13-cache.json'
            if cached.exists():
                receipt = read(cached)
                measured[0]['meeting_13_release'] = {
                    'uri': receipt['uri'], 'segmentation_batches': receipt['stages']['seg']['committed'],
                    'embedding_batches': receipt['stages']['emb']['committed'], 'total_embedding_batches': 177,
                    'paired_stages_published_at_cache_inspection': receipt['paired_stages_published']}
                evidence += ' | audit/completion-20261203/diarizen/meeting13-cache.json'
        if cid=='phasecoder-5ae45567aeca9d7a':
            source=HERE/'phasecoder/locata-simultaneous.json'
            if source.exists():
                check=read(source)
                counts={k:len(rows) for k,rows in check['selections'].items()}
                measured[0]['organizer_vad_roster_diagnostics']=counts
                judgement+=f" · 2인 동시 활동 기준 녹음 {counts['any_exactly_two']}/15, 전체 250 ms 기준 {counts['whole_frame_exactly_two']}/15, 최대 2명 {counts['peak_exactly_two']}/15"
                evidence+=' | '+str(source.relative_to(ROOT))
        if row['model']=='nemotron' and 'ami test sdm' in row['dataset'].lower():
            source=HERE/'nemotron/archived-gelu.json'
            if source.is_file():
                v=read(source)
                measured[0]['diagnostic_EN2002b_30_4s_single_record_GELU']={k:v[k] for k in ('n','differing_elements','changed_codes','error')}
                judgement+=f" · 별도 EN2002b 30.4초 단일 입력 GELU에서 CUDA erff 계산별 {v['differing_elements']:,}개 차이 재현"
                evidence+=' | '+str(source.relative_to(ROOT))
            held=HERE/'nemotron/gelu-holdout.json'
            if held.is_file():
                layers={k:v['same_input'] for k,v in read(held)['results'].items()}
                measured[0]['EN2002b_later_GELU_modules']=layers
                explained=sum(x['explained_by_first_seven'] for x in layers.values())
                changes=sum(x['same_input_different_output'] for x in layers.values())
                judgement+=f" · 동일 trace 후속 두 층 동일 입력의 차이 {explained:,}/{changes:,}개 설명"
                evidence+=' | '+str(held.relative_to(ROOT))
        if cid==RAMC_V2:
            source=HERE/'diarizen/ramc-external.json'
            evidence=row['evidence_path']
            action='공개된 제3자 43회 예측·원본 WAV 해시·1 ms 참조를 동일 채점기로 비교'
            external=HERE/'diarizen/ramc-external-provenance.json'
            if external.exists():
                provenance=read(external)
                assert provenance['files']==43 and provenance['checkpoint']==row['checkpoint_revision']
                same={}
                for name in ('raw','waveform','published_uem'):
                    diffs=[r['activity_difference'][name] for r in provenance['rows'].values()]
                    same[name]=sum(not (v['count_changed_ns'] or v['assignment_difference_speaker_ns']) for v in diffs)
                measured[0]['external_identical_activity']=same
                judgement+=f" · 외부 공개 예측 원음 길이 내 화자 활동 일치 {same['waveform']}/43"
                evidence+=' | '+str(external.relative_to(ROOT))
            if source.exists():
                check=read(source)
                assert check['files']==43 and check['checkpoint']==row['checkpoint_revision']
                measured[0]['external_same_reference_DER']={k:x['DER'] for k,x in check['scores'].items()}
                judgement+=' · 43회 제3자 예측 재채점 완료'
                evidence+=' | '+str(source.relative_to(ROOT))
        if cid in ('dixtral-d6b6e19622127b1c','dixtral-14786e75dc303cf8'):
            source=HERE/'dixtral/assembly.json'
            if source.is_file():
                corpus='nsf' if cid=='dixtral-d6b6e19622127b1c' else 'ami-sdm'
                counts=read(source)['counts'][corpus]
                assert all(counts[k]==counts['cuts'] for k in ('unique_roster','correct_id','exact_times','both_export_bytes'))
                measured[0]['original_scorer_boundary']=counts
                judgement+=f" · 실제 {counts['cuts']}개 cut의 {counts['target_rows']}개 목표에 각각 한 행, 두 WER 입력 바이트 일치"
                evidence+=' | '+str(source.relative_to(ROOT))
        if row['model']=='spatex' and row['paper_component']=='SPATEX fixed-4':
            source=HERE/'spatex/single/continuation/retained/branch-updates.json'
            if source.is_file():
                verified=read(source)
                assert verified['update_steps']==[750,757]
                layers=[verified['groups'][str(i)] for i in range(6)]
                tally={k:sum(v[k] for v in layers) for k in ('values','values_changed','newly_driven_scalars')}
                measured[0]['single_target_DOA_Adam750_to_757']=tally
                judgement+=f" · 독립 단일 목표 DOA 신규 gradient 성분 {tally['newly_driven_scalars']}/{tally['values']}, 실제 가중치 변화 {tally['values_changed']}"
                evidence+=' | '+str(source.relative_to(ROOT))
            projected=HERE/'spatex/single/projected-cue.json'
            if projected.is_file():
                tested=read(projected)
                counts=tested['total']['sphere']['official_integer']
                measured[0]['independent_single_target_direct_path_cue']=counts
                judgement+=f" · 선형 배열의 계산한 양 끝 직접경로 시간차는 {counts['interferer']}/{tested['presentations']}개에서 간섭 화자가 더 가까움"
                evidence+=' | '+str(projected.relative_to(ROOT))
        if cid in ('dicow-a2a6e52b97f9fa67','dicow-c345fc3ce0ad1d38'):
            norm=HERE/'dicow/reference-normalization.json'
            if norm.is_file():
                summary=read(norm)['result']
                assert summary['native_words']==summary['challenge_words']==235740 and not summary['changed_rows']
                measured[0]['reference_normalization']=summary
                judgement+=f" · 논문 시점 CHiME-8 및 실행기 정규화 참조 {summary['rows']:,}개 구간, 단어 235,740개 동일"
                evidence+=' | '+str(norm.relative_to(ROOT))
            cross=HERE/'dicow/cross-reference.json'
            if cross.is_file():
                counts=read(cross)['result']
                assert (counts['recordings'], counts['rows'], counts['native_words'], counts['dixtral_words']) == (160,38662,235740,235726)
                measured[0]['release_reference_crosscheck']=counts
                judgement+=f" · Dixtral과의 참조 분모 14단어 차이는 두 릴리스의 #ignore 정규화 분기 {counts['changed']}개 구간에서 전부 재현"
                evidence+=' | '+str(cross.relative_to(ROOT))
            challenge=HERE/'dicow/challenge-reference.json'
            if challenge.is_file():
                official=read(challenge)['result']
                assert official['words']==235740 and official['max_timestamp_drift_seconds']==0
                measured[0]['dataset_owner_reference']=official
                judgement+=f" · NOTSOFAR 2024 배포처 원본 {official['meetings']}개 회의에서 {official['recordings']}개 녹음의 구간·화자·정규화 단어 재현"
                evidence+=' | '+str(challenge.relative_to(ROOT))
            mode='oracle' if cid=='dicow-a2a6e52b97f9fa67' else 'diar'
            for side in 'ab':
                receipt=HERE/'dicow'/f'nsf-{mode}-{side}.json'
                if receipt.exists():
                    verified=read(receipt)
                    assert verified['verified'] and verified['sessions']==160
                    measured[0]['direct_'+side]=dict(value=verified['tcpwer'],counts=verified['counts'])
        if 'msdwild' in row['dataset'].lower() and row['model']=='community' and (HERE/'community/clipped.json').exists():
            check=read(HERE/'community/clipped.json')
            if check['exact']==490:
                judgement+=' · 2024 공개 UEM 490/490, 진단 DER '+format(check['A_B']['A']['clipped']['DER'],'.6f')+'%'
                evidence+=' | audit/completion-20261203/community/clipped.json'
            study=HERE/'community/assignment.json'
            if study.is_file():
                panel=read(study)['rows']
                measured[0]['revision_comparison']={uid:r['different_frames_after_global_mapping'] for uid,r in panel.items()}
                judgement+=' · 두 공식 판본의 4개 녹음에서 미배정 화자 재번호화의 영향을 분리'
                evidence+=' | '+str(study.relative_to(ROOT))
                status='8월판 MSDWild 전체 평가'
                action='고정된 명단 490개의 공식 및 독립 오류 시간을 비교'
                outcome=HERE/'community/august-score.json'
                if outcome.is_file():
                    result=read(outcome)
                    measured[0]['august_public_source_cpu']=result['historical_DER']
                    judgement+=f" · 8월판 CPU {result['recordings']}/490, DER {result['historical_DER']:.6f}%"
                    evidence+=' | '+str(outcome.relative_to(ROOT))
        records.append(dict(condition_id=cid,model=row["model"],dataset=row["dataset"],condition=row["condition"],
                            frozen_status=row["strict_status"],approved=row["in_approved_model_scope"],current_work=status,
                            supplemental_finding=judgement,evidence=evidence,next_action=action,
                            checkpoint=row["checkpoint_revision"] or row["checkpoint_key"],
                            asset_class=row["registered_asset_class"],access_gate=row["access_gate"],
                            registered_metrics=" | ".join(v["metric"]+"="+v["paper"]+" ±"+v["allowed_tolerance"] for _,v in group),
                            canonical_metric_csv_lines=",".join(str(i) for i,_ in group),
                            existing_commands_with_original_scope="\n".join(commands),action_record=row["action_source"],
                            verified_measurements=json.dumps(measured,ensure_ascii=False,separators=(',',':')),
                            next_command_or_external_dependency=command,required_resources=resources,failure_branch=failure,
                            pass_condition='고정 protocol·산출물 완전성·A/B 독립 재채점 및 등록된 모든 필수 지표 공차 충족'))
    assert sum(r["frozen_status"]=="PASS" for r in records)==35
    write_csv(HERE/"conditions.csv",records)
    srcs=sorted((ROOT/"evidence/inputs").glob("acceptance-test-20??????-????.json"))
    src=srcs[-1]
    acceptance=read(src)
    rows=[]
    for k,v in acceptance["checks"].items():
        if v["ok"]:continue
        provenance="reference provenance" in k
        dataset='RAMC' if 'ramc' in k.lower() else ('MSDWild' if 'msdwild' in k.lower() else 'other')
        if provenance:
            cause='논문 평가 당시 RAMC의 G00000000 주석 처리 규칙과 consumed reference의 관계 미확인'
            fix='발표 당시 reference manifest 또는 통화자 포함 규칙 수령 후 원본 43개와 hash 대조'
            support='audit/reaudit-followup-reference/README.md'
        elif dataset=='other':
            cause='기본 acceptance 검사 실패. 기록된 오류와 실제 파일 경로 대조 필요'
            fix='원래 acceptance ID의 실패 자료를 확인하고 정상 진입점에서 복원'
            support=str(src.relative_to(ROOT))
        elif dataset=='MSDWild':
            cause='490개 중 11개에서 화자 ID 직렬화 충돌. 중복 해소 시 23.416865%, 메모리 원본 23.416193%, 카드 22.8%'
            fix='보존된 화자 ID 자료형을 분리한 RTTM을 독립 채점에 사용. 카드 차이는 당시 추론·평가 protocol 자료 확보 후 별도 해결'
            support='evidence/inputs/community-msdwild-rttm-labels.json'
        else:
            cause='원 채점·재채점 간 차이는 등록 반올림 한도 이내. 현재 publisher reference 결과는 카드 공차 밖'
            fix='확인된 저자 reference 수령 시 기존 RTTM 두 세트로 재채점. participant-only 사후 대조는 별도 유지'
            support='audit/reaudit-followup-reference/README.md'
        rows.append(dict(test=k,scope=v['scope'],failure_type='reference provenance' if provenance else ('DER re-score' if dataset!='other' else 'execution or integrity'),
                         condition=dataset,details=json.dumps(v,ensure_ascii=False),reason=cause,
                         effect=v['scope']+' scope; retain failed check',next_action=fix,
                         supporting_record=support,receipt=str(src.relative_to(ROOT))))
    if rows:write_csv(HERE/"acceptance/failures.csv",rows)

if __name__=="__main__":
    main()
