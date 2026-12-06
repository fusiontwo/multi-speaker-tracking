# Libri3Mix both 최종 판정

사용자는 2026-12-03 이 실행에서 “기존 범위와 별도 검증 상태 유지”를 선택했다. 두 조건의 후속 판정은 **NUMERICALLY MATCHED BUT NOT PROMOTED**로 확정한다. 승인 범위 확장이나 동결 master 변경을 요청하는 절차는 종료한다.

| Condition ID | 참조와 사전 공차 | A와 B의 실측 | A와 B 각각의 I / D / S | 동결 판정 |
|---|---|---|---|---|
| dicow-4e412db5c1554a88 | 논문 Table 1 Oracle 27.7%, 0.10%p | 45,651 / 164,797 = 27.701354% | 6,811 / 5,175 / 33,665 | PARTIAL |
| dicow-c89526e8f05b76e2 | 논문 Table 1 DiariZen 38.6%, 0.10%p | 63,585 / 164,797 = 38.583833% | 3,548 / 41,859 / 18,178 | NOT_STARTED |

승인 범위의 DiCoW 데이터는 AMI SDM, AMI IHM-mix 및 LibriSpeechMix 1·2 화자다. 이 두 조건은 범위 밖이다. 표적과 공차는 11월 27일 11:23 KST의 master 커밋 8d0289d13에서, A/B 전체 디코딩 및 0.10%p 기준은 11월 29일 01:20 KST의 프로토콜 커밋 58ce5e2a65에서 확인된다. 두 기록 모두 12월 3일의 새 점수보다 앞선다. 동결 manifest의 protocol_verification은 두 조건 모두 unverified이며 당시 등록된 실행 진입점은 tools/dicow_official_full.py다. 새 실행은 검증한 전체 manifest를 읽는 direct.py를 사용했다. 동결 검증기가 요구하는 Oracle의 full/tree A/B 4건과 DiariZen의 full/tree/launcher/driver A/B 8건의 기존 형식 증빙은 별도 후속 영수증으로 자동 대체되지 않는다. [승인 범위](../../../research_baseline/approved_scope.json) · [동결 검증기 결과](../../dicow-direct-reaudit-20261203/libri3-both-launcher.json)

각 실행에서 전체 3,000개 고유 session과 참조를 검증했다. 동일 호스트의 별도 설치 A/B, 릴리스 코드 4f100c039dd14e4a329afb9e5159eba70bd634aa, 체크포인트 revision c34b64d9a9c5148c65fd355bb188d60343a6b44f, beam 5, CTC 0.2 및 collar 5초다. 독립 설치 MeetEval 0.4.2 재채점과 이번 별도 구현의 동적 계획법 재채점이 모두 녹음별로 일치했다. 배치 순서 검증에서 변경된 자연 배치는 0개였다. [실행·점수 근거](../../dicow-direct-reaudit-20261203/runs/651c6876a2f045e99dd02c224ff6dbbd/report-012.json) · [독립 점수 구현](independent.py)
