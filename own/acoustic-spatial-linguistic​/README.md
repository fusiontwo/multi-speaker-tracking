# A/S/L 연구 가이드 실행

**최종 보고서: [PDF](보고서/연구결과_최종보고서.pdf) · [HTML](보고서/연구결과_최종보고서.html) · [그림 보기](보고서/그림_전체보기.html) · [표 보기](보고서/표_전체보기.html)**. 2026-11-18 도판·표 재개정본은 **94쪽, 그림 48개, 표 75개**다. 본문은 한국어로 유지하고 도판 내부·표를 영어로 통일했다. Nimbus Roman 서체, 흑백 booktabs 표, 인쇄 크기에 맞춘 그래프와 상세 설계 도식을 적용했다. [그림 벡터 원본](보고서/도판_벡터원본.zip), [표 LaTeX 원본](보고서/표_LaTeX_원본.zip), [제작·검증 기록](results/publication_20261118/report_receipt.json)을 제공한다. 실험 수치와 기존 근거 표 68개의 내용은 유지했다. 동적 채널 정책은 후속 제안이며 구현·검증 완료로 표시하지 않는다.

추가 소프트웨어 실행 14단계는 2026-11-17 03:52:21 KST에 종료됐고 실행 점검 19개를 통과했다. [완료 기록](results/extension_20261116/completion.json)과 [단계별 상태](results/extension_20261116/state.json)를 참조한다. 원 계획의 현장·사람 주석·확증 평가·후속 시스템 미완료 조건은 최종 보고서 6장 및 기술자료 9장에 명시했다. 이전 64쪽 통합 판본은 `보고서/이전_통합보고서_64쪽.pdf`와 `.html`에서 확인할 수 있다. 원 실행 기록과 HTML 원본은 `results/completion_20261116/report`에 보존했다.

**소프트웨어 확대 실험과 통합 보고서 갱신을 완료했다.** 129개 평가 회의의 C1/C2/C3/D, 다른 화자의 A1/A3, 고정 검출·교정 수락 기준, 측정 응답 합성음의 2·4·8·16채널 신경망 비교, 같은 모델의 여덟 특징 조합을 실행했다. 오디오 모델의 출력 형식도 개발 단계에서 정한 요청문으로 258건 추가 평가했다. [최종 보고서의 실험별 상세 결과](보고서/연구결과_최종보고서.html#acoustic), [원표·추가 그래프](results/extension_20261116/report/research_extension.html), [실행 점검](results/extension_20261116/report/execution_audit.json)을 참조한다. 원 설계의 현장 실측·WOLF 사람 주석·후속 연구 구조까지 완료했다는 뜻은 아니다. 새 재생·녹음·믹서 접근은 수행하지 않았다.

**앞선 기존 파일 분석은 완료했다.** 새 재생·녹음·장치 설정 변경 없이 중단 전 추가 녹음 10건의 공간 특징, 보정된 대상 추출의 조건별 집계 24행과 paired 비교 12개, 미등록 화자 검출 50조건을 정리했다. WOLF 4,164개 후보의 수정 양식, 누락 발화 추가 양식, 헤드셋 전체 구간 156개의 검토 양식과 주석 가져오기 절차를 준비했다. 자세한 내용은 [이번 작업 목록과 원표](results/offline_completion_20261116/index.html)에 있다. **실제 재생·녹음 중단 상태는 유지한다.** 완료된 모델 추론은 반복하지 않았다. 중단 이전 마지막 잡음 코드 측정은 2/10 통과였으며, 그 뒤 스윕 코드 측정은 중단되어 전체 판정이 없다. 원 설계의 현장 실험과 WOLF 사람 주석까지 완료한 것은 아니다.

2026-11-16 요청에 따라 원본 `multispeaker_research_design_and_spatial_features.md`를 보존하고, 실험 코드와 순차 실행 큐를 이 디렉터리에 추가했다. **2026-11-16 15:14:40 KST에 복구 큐 35단계가 모두 종료되었다.** 이후 추가 큐 `configs/completion_queue.json`의 실행도 종료되었다. 해당 실행 상태는 [state.json](results/latest/state.json), 가이드의 미충족 조건은 [requirements.json](results/latest/report/requirements.json)에 기록한다. `results/latest`는 `completion_20261116`을 가리킨다. 최초 실패와 기존 복구 결과는 각각 `results/overnight_20261116`, `results/recovery_20261116`에 보존한다. 큐 종료를 가이드 전체 완료로 표시하지 않는다.

사용자는 기존 배치를 바꾸지 않기를 원하며, WOLF 별도 주석은 없다고 확인했다. 위치 자료는 대략적인 도식뿐이고 도식 번호와 USB 장치 번호는 일치하지 않는다. 이 조건을 [scope_constraints.json](results/latest/scope_constraints.json)에 기록했다. 실제 거리·이동·방 변경은 실행하지 않으며 공개 RealMAN 실측과 명시적인 합성 실험을 보완 자료로 사용한다. WOLF 실행 결과는 자동 헤드셋 전사 기준 잠정 점수다. 실측 좌표가 없는 실제 UMA-16의 절대 DoA 오차와 사람이 확인한 WOLF 정확도를 만들어내지 않는다.

추가 실행에서 WOLF 14개 녹음의 음향·텍스트·오디오 언어 모델, 합성 다화자 추적 585조건 × 9방법, 거리·방·이동 합성 600조건 × 4방법, 기존 NOTSOFAR 예측의 2,575개 조건별 분석, 대상 추출 400조건 × 2방법의 진폭 처리 정정, ALM 출력 형식 비교 82응답, 통계와 보고서를 완료했다. 현장 식별 신호 측정도 수행했으나 검출·시간 기준 통과는 0/10이었다. 따라서 계획한 실제 음성 재생 285조건은 실행하지 않았다. 재생 볼륨·음소거 설정은 모두 원래 상태로 복원했다. 이것과 좌표·방 변경·WOLF 사람 주석의 미충족 상태를 소프트웨어 실행 완료와 구분한다.

진폭 정정 후 SpeakerBeam의 평균 대상 WER는 237.68%에서 42.71%로 달라졌고, 동일 진폭 처리를 적용한 비교 분리 방법은 36.85%였다. 초기 원 파형과 점수는 보존한다. ALM의 초기 형식 판정 오류도 별도 정정표로 기록하며, 단순한 전사 요청과 복잡한 화자별 출력 요청의 결과 차이를 상세 보고서에서 설명한다.

실행에는 `asl-research-recovery-20261116.service`를 사용했고 GPU 추론 작업은 하나씩 실행했다. 정확한 데이터 범위와 명령은 [configs/recovery_queue.json](configs/recovery_queue.json)에 있다. `asl-report-recovery-20261116.service`는 단계 전환 또는 5분마다 로컬 보고서를 갱신하고 큐 종료 후 최종 보고서를 만들었다. 복구한 항목은 MeetEval의 20화자 보호 한도를 넘는 AHC 출력의 정확한 Hungarian 점수 계산, 신경망 출력의 짧은 끝부분 손실 처리, 무음 출력의 SI-SDR 정의 여부다. 정답 길이와 예측 화자를 잘라내 점수를 개선하지 않는다.

```bash
source scripts/env.sh
.venv/bin/python scripts/status.py
```

보고서: [실험 결과와 누락 점검표](results/latest/report/index.html). 각 작업의 `stdout.log`, `resources.jsonl`, `source/`는 실행 로그, GPU 자원 기록, 실행 시점 소스 사본이다. 작업별 원시 전사와 모델 응답도 보존한다. 오류가 난 작업은 성공으로 처리하지 않으며, 실패한 전제 조건에 의존하는 작업은 차단 사유를 기록한다. 최초 MVDR 채널 복제 실패와 수정 후 `v2` 실행을 분리했다.

LibriCSS 본 점수에는 제공된 mini-session WAV, 공식 STM/GLM 및 SCTK/asclite를 사용한다. 전체 녹음을 입력한 개발용 ablation의 tcORC-WER는 별도 보조 점수다. NOTSOFAR에는 CHiME-8 정규화와 5초 tcpWER collar를 사용하고, 주 diarization 평가는 정확한 시간 구간 적분·0-ms collar·overlap 포함으로 고정한다. Known-count 결과는 oracle 조건이다.

WOLF 개별 마이크 음원은 clean speech로 단정하지 않는다. 교차 누설과 세션 간 동일 인물 주석이 미확인이다. 별도로 OpenSLR의 LibriSpeech dev-clean을 이용한 통제 혼합을 실행한다. ECAPA 평가의 N은 등록 후보 수, K는 혼합 음원 수이며, imposed overlap과 실제 음성 활동 overlap을 혼동하지 않는다. SpeakerBeam은 공개 8-kHz 체크포인트이고 K=3은 학습 조건 밖의 스트레스 시험이다. 모든 해당 결과는 개발 실험이다.

현재 가이드 전체 완료를 막는 항목은 명시적으로 남긴다. Community-1 접근은 사용자 승인 후 해결되었고 모델을 revision 고정해 `.venv-community`에서 실행한다. UMA-16 제조사 문서의 마이크 배치는 보존했지만 실제 PCM 채널 대응·USB↔음원 위치 대응, 거리/위치 이동, 방 변경은 실측되지 않았다. 사용자가 제공한 도식은 앞쪽 발표자 2명과 뒤쪽 불규칙 두 줄의 8개 음원이며 처음부터 같은 배치였다고 확인했다. 도식 번호는 장치 번호와 일치하지 않는다. 자료는 `data/physical_setup`에 있다.

최초 검증에서 승인된 개별 응답만 기존 measured-RIR 합성에 사용했다. 한 출력 장치가 음소거된 사실을 발견해 별도 재검증을 실행했다. 낮은 공통 재생 음량으로 임시 설정한 뒤 원래 mixer 상태를 모두 복원했다. 기존 gate와 독립적인 측정 전달함수 기반 코드 검출 결과를 모두 보존한다. 두 gate 모두 10개 출력의 동시 도착 검증을 통과하지 못했다. Gate 실행 완료, gate 통과, 실제 다화자 음성 실험 완료는 서로 다른 상태다.

RealMAN은 개발용 Gym/OfficeRoom3와 평가용 Classroom2/LivingRoom2의 고정·이동 녹음 689개를 사전에 선택했다. 9/32채널 SRP-PHAT와 인과적 방향 추적을 비교하며, 단일 이동 음원을 실제 다화자 녹음으로 취급하지 않는다. 실제 파이프라인 오류의 문맥별 탐지와 공간 ASR 재검증, 개별 clean source ASR/ALM 및 잘못된 텍스트 힌트 대조 실험도 별도 결과로 저장한다. 문서 19절의 학습형 선택적 복구 정책은 명시된 후속 연구 가설이며 구현 완료로 표시하지 않는다.

기존 복구 큐 범위에는 LibriCSS 2,145개 방법별 구간 점수, NOTSOFAR 515개 장치 녹음의 세 모델 비교, identity 36,075개 trial, TSE 400개 조건, 텍스트 모델 응답 6,188건, ALM 336건, clean-source 대조 105건, 공간 분리 4,000조건, RealMAN 689개 녹음, 시간축 합성 285세션, 동일 48구간의 A/S/L 8조건, 실제 오류 탐지 192건, MCoRec 25개 녹음이 포함된다. 61개 추가 paired 통계 대조와 기존 C1/C3/D 및 LibriCSS 신뢰구간도 저장했다. [기존 integrity_audit.json](results/recovery_20261116/integrity_audit.json)은 복구 큐의 실제 파일과 예정 조건 수 대조다. 추가 작업의 실행 수는 [execution_audit.json](results/latest/report/execution_audit.json), 실험으로 입증되지 않은 조건은 요구 사항 보고서에서 확인한다.

SortFormer 공식 4화자 체크포인트는 별도 `.venv-nemo`에서 실행한다. NOTSOFAR dev는 129개 장치 녹음 모두 4화자 한도를 넘으며, test에서는 386개 중 195개가 한도 이내다. 정답 화자 수를 잘라내지 않고 지원 범위 초과 여부를 결과마다 기록한다. 시간축 factorial은 N={4,8,10}, peak K={1,2,3}, O={0,20,40,60%}, SIR={-5,0,5}의 유효 조합을 5회씩 반복한 285개 20초 세션이다. 원래 음원의 발화 내부 쉼과 구별되는 **합성 지원 구간**을 명시한다. 검증된 위치가 N보다 적으면 응답을 재사용했다는 사실도 기록한다.

원본 전사, SCTK 문장부호 전처리 이전 결과, 수정 후 재채점 결과를 함께 보존한다. 공식 dev는 71 mini-session × 3 방법, test는 모든 공식 mini-session을 평가한다. 추가 개발 표본 연결 검증은 별도 폴더이며 본 결과에 합치지 않는다. 같은 머신의 다른 CPU 작업은 중지하지 않았으므로 실행 시간은 공유 호스트의 부하를 포함하며, 격리된 속도 벤치마크로 해석하지 않는다.

기존 환경을 수정하지 않고 `spatialnet` Python의 system packages와 `motivation_exp/.venv` 패키지를 읽는 `.venv`를 사용한다. [requirements.lock.txt](requirements.lock.txt)는 설치 버전 목록이다. 다른 머신에서 `.venv`만 복사해 실행할 수 있는 완전 독립 환경은 아니다. 모델/데이터 revision은 `models/*.receipt.json`, `data/clean.receipt.json`에 고정했다. 외부 서비스로 사용자 음성이나 전사를 전송하는 API는 사용하지 않는다.

중단 후에는 동일 소스 사본과 동일 설정의 완료 파일만 재사용한다. 수정이 필요한 실패 실행은 새 작업 ID와 새 출력 경로로 추가해 이전 결과를 보존한다. 재부팅 후 자동 재시작을 설치한 서비스는 아니므로, 필요한 경우 다음 명령으로 남은 큐를 다시 시작한다.

```bash
systemd-run --user --unit=asl-completion-20261116 --collect \
  --working-directory="$PWD" /bin/bash "$PWD/scripts/start_completion.sh"
```
