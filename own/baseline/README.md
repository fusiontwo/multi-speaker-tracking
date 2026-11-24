# Robust multi-speaker conversational speech processing

**원 논문의 전체 대표 조건을 통과한 모델은 현재 0/16개다.** [모델별 측정값과 판정](docs/reproduction/audit_matrix.md) · [재실행 명령과 환경](docs/reproduction/audit_commands.md)

AMI SDM 조건에서 자체 모델의 DER를 비교할 때는 Community-1의 **19.908608%**를 사용할 수 있다. 공식 시험 16회의 전체, 원 RTTM·UEM, 0초 collar, 중첩 포함, 화자 수 추정 조건이며 서로 다른 두 설치의 추론 출력이 16회의 모두 일치했다. 공개 모델 카드 표시는 19.9%다. [해당 조건의 가중치·실행·채점 기록](results/audit_16/confirm_20261125/community_sdm_condition/verified.json)

[이전 16종 기술 보고서](docs/reproduction/technical_report.md) · [이전 모델별 판정과 수치](docs/reproduction/matrix.md) · [새 checkout 실행법](docs/reproduction/runbook.md)


대용량 실험은 공유 cgroup에서 실행한다. 이 워크스테이션의 연구 작업 전체 RAM 상한은 28 GiB이고 GPU 작업은 순차 실행한다. [커널 패닉 원인과 적용값](docs/rebuild/memory_recovery.json) · [메모리 제한을 적용하는 실행 명령](docs/rebuild/replay.md#workstation-memory-limits-and-interrupted-sessions)

음향 특징, 마이크 배열의 공간 단서, 대화 문맥이 겹침·화자 재등장·이동·장시간 회의에서 어떤 오류를 설명하는지 연구한다. 실행 가능한 모델은 [모델별 디렉터리](baselines/)에 있다. [선정표](docs/rebuild/selection.md) · [실험 보고서](docs/rebuild/report.md) · [실행 환경과 재실행 절차](docs/rebuild/replay.md)

- 기존 PATSE, MCA-DCF-DS, Beyond DER, PhaseCoder, ArrayDPS, SpatialNet의 코드·필수 테스트·체크포인트를 보존했다. [가중치 실파일 검산](docs/rebuild/preserved_models.json) · [이전 재현 감사](docs/final_audit/report.md)
- 다이어리제이션 비교는 동일한 회의·마이크·발화 경계를 사용한다. 입력의 화자 수를 알려 주는 실험, 정답 방향을 제공하는 추출 실험은 별도로 표시한다. [실행별 원출력](results/rebuild/) · [회의 단위 점수와 95% 구간](docs/rebuild/scores.json)
- 신규 10종을 실제 실행했다. AMI test 16회에서 Community-1과 단채널 DiariZen의 공개 DER을 재현했다. DiCoW v3.3 turbo의 기존 출력은 같은 16회에서 5초 허용 tcpWER 18.578%였다. 상류 마스크 배치를 원 설정으로 복원한 전체 재추론은 별도 검증 대상이다. [두 참조로 검산한 AMI 벤치마크](docs/rebuild/dicow_timed_ami_emma.json) DOVER-Lap은 저자 제공 AMI 결합 출력을 재현했다. NOTSOFAR 공식 평가 80회에서 마이크 1·3·7개와 길이를 맞춘 전사 이력을 비교했다. CHiME-6 개발 세트·LOCATA 궤적을 검산했다. MOSS로 AISHELL-4 test 20회(12.73시간)를 전사했다. 논문과 같은 8채널 평균에서 cpCER는 13.73%였고, 논문 보고값은 15.83%다. [회의별 전사 점수](docs/rebuild/aishell_moss_mean.json) [모델별 상태와 공식 조건](docs/rebuild/selection.md) · [실제 데이터 전이](docs/rebuild/transfer.json)
- Spatio-spectral diarization의 공식 4채널 LibriCSS 설정을 60개 전체에 적용했다. DER은 7.535%(논문 7.17%), 중첩 구간 DER은 9.934%(논문 9.97%)였다. [단계별 성능·추론 비용·재실행](docs/rebuild/spatial_paper_libricss.json)
- 데이터 조사표의 MCoRec 수치는 삭제 전 측정값이다. 현재 로컬 원본은 사용자 요청으로 삭제했다. [삭제 기록](docs/rebuild/mcorec_removal.json) · [전체 데이터 조사](docs/rebuild/dataset_inventory.json) · [대용량 파일·심볼릭 링크·훈련 데이터 가용성](docs/rebuild/storage_audit.json)
- SCOPE와 Auxiliary Verification 등 이전 실험은 Git 커밋 `3e334d8de078c3888489ddb047be5c4dc273de46`에 남아 있다. 남아 있던 실험 결과 195개는 별도 Git 복구 ref의 커밋 `a03876c98aae2da33fb927cd7c2d1840675e9099`에 바이트 단위로 검증한 뒤 작업 트리에서 제거했다. 날짜별 생성 스냅샷 86개와 과거 Figure 미리보기·실패 캐시도 Git으로 복구 가능하다. [복구 명령](docs/rebuild/replay.md#restore-retired-experiments) · [정리 결과](docs/rebuild/cleanup.json)

일반 테스트는 저장소 루트에서 `.venv/bin/python -m pytest -q`로 실행한다. GPU·JAX·Kaldi 의존성이 있는 기존 모델은 각 `baselines/<model>/test.sh`와 README를 따른다. 모델 가중치, 원본 녹음, 라이선스 동의가 필요한 자산은 각 배포처에서 버전에 맞게 준비한다.
