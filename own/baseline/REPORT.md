# 공식 베이스라인 재현 결과

[조건별 관측값, 공개값, 차이와 독립 실행값](evidence/results.csv) · [소스 커밋과 가중치 SHA-256](evidence/CATALOG.md) · [실행 로그, RTTM, 설정 및 입력 해시](evidence/execution.tar.gz) · [대용량 출력 해시](evidence/output-files.json)

이 보고서의 관측값은 초기화 후 원본 음성에 모델을 적용한 결과입니다. 기존 코드는 검증한 [외부 백업](evidence/backup.json)에 보존했습니다. 새 환경과 원본 출력은 `/home/yereum/speech-official-XyMSS1`에 있습니다. 배포 시점 실행을 증명하는 원 논문의 커밋이 기재되지 않은 모델은 검증표에 실제 사용한 공식 커밋을 기록했습니다. 허용 오차는 첫 전체 평가 전에 [판정 기준](PROTOCOL.md)으로 고정했습니다.

| 모델 | 검증 결과와 차이의 근거 |
|---|---|
| pyannote Community-1 | AMI의 공식 테스트 회의 16개, only_words RTTM, 공식 UEM, collar 0, 겹침 포함. SDM 19.90953%와 혼합 헤드셋 17.04934%를 관측했습니다. 비교값은 모델 배포 카드의 19.9%와 17.0%입니다. |
| DiariZen | WavLM-Large 80% 16초 모델과 WeSpeaker 임베딩을 사용했습니다. GPU batch 32에서 메모리 부족이 발생했습니다. batch 4로 바꿔 공식 예제와 첫 전체 회의 EN2002b의 RTTM이 저자 버전 CPU 출력과 바이트 단위로 일치하는지 확인했습니다. AMI 전체 bundled dscore의 OVERALL DER은 13.98722%로, 공개 14.0%와 −0.01278%p 차이입니다. 독립 환경에서 별도로 원음을 다시 처리합니다. |
| DiCoW v3.3 Turbo | AMI 원본 수동 주석 1.6.2와 NOTSOFAR-1 160개 원본 단일채널 녹음으로 공식 cutset을 생성했습니다. 저자 예제는 통과했습니다. 논문 경로는 TS-ASR의 beam 5, CTC 0.2와 5초 collar tcpWER를 사용합니다. decode-only의 불필요한 학습 데이터 로딩 수정 및 예제 타임스탬프 수정 diff를 보존했습니다. |
| NVIDIA Nemotron 3 Diarization | AMI 혼합 헤드셋 30.4초에서 독립 환경 두 곳이 각각 DER 9.25659%, SCA 87.50%, 화자 수 MAE 0.125를 기록했습니다. 공개 DER은 9.25%입니다. 같은 지연 시간의 SDM에서 공개 11.14% 대비 11.42599%이며 SCA도 6.25%p 차이 납니다. 공개 기준 레이블, 회의별 원음 및 추론 설정은 확보했습니다. 저자의 회의별 예측과의 최초 수치 불일치 위치는 미확정입니다. |
| LS-EEND | AMI 전체 DER 21.21262%, 논문 20.76%, 차이 +0.45262%p입니다. 공식 예제 RTTM 일치, 논문 시기 커밋과 현재 소스의 IS1009a logits 최대 차이 0을 확인했습니다. 시험한 입력 전처리에서 저자가 사용한 Kaldi wav.scp 및 중간 특징과의 일치 여부는 미확정입니다. |
| MOSS-Transcribe-Diarize | 0.9B 모델과 v7 논문을 비교합니다. 공식 AISHELL-4 20개 8채널의 논문 지정 채널 평균과 협력 프로젝트가 공개한 입력을 대조했습니다. SGLang 입력 20개 모두 전체 PCM이 1번 채널과 일치합니다. Movies와 GoogleTime은 협력자 배포 음원 및 참조를 모두 확보했으며 길이 통계가 원 논문과 다릅니다. 서로 다른 전처리에서 얻은 점수는 따로 관리합니다. |
| SPATEX | 공식 epoch 85, 공식 생성기, 검증된 LibriSpeech test-clean을 썼습니다. 2–8마이크 matched 500장면의 참조 채널 SI-SNRi는 14.41370 dB, 논문 14.23 dB입니다. 저자는 재생성 결과와 논문 채점 WAV의 바이트 일치를 확인하지 않았다고 명시했습니다. 9–10마이크 세트와 고정 배열 전용 가중치는 해당 배포본에 없습니다. |
| Dixtral (QA) | NSF-QA 공개 eval 원음, 질문과 요약 참조를 확보했습니다. 3개 배포 커밋의 eval 질문 파일은 같은 Git blob입니다. 논문 Table 1의 entity 1,092문항, yes/no 1,515문항에 대해 공개 파일에서는 1,087개와 1,510개를 확인했습니다. 코드의 compute_qa_metrics는 예측을 저장하고 점수 사전을 비웁니다. 논문이 사용한 질문 ID 및 판정 결과가 필요합니다. 요약은 별도 조건으로 379화자 × 2기기와 5개 참조를 검사합니다. |
| PhaseCoder | 공개 OCDBT 트리를 실제 가중치 키·shape·dtype로 복구했습니다. 프레임 우선 토큰 순서와 마이크 위치 임베딩 순서의 불일치를 2프레임 × 3마이크 시험으로 검출·수정했습니다. 클린 환경 재실행과 LOCATA 원음 31건의 전체 프레임 추론을 기록했습니다. 배포 task 1/2는 16+15개이고 논문은 16+14개입니다. 제외한 녹음 및 다중 화자 프레임의 정답 대응이 미확정입니다. |
| ArrayDPS | 저자 EMA 가중치를 독립적으로 다운로드하고 데모의 음원으로 denoiser를 실행했습니다. SMS-WSJ 전체의 원본 WSJ0 발화 및 대응 early/tail에 대한 웹 배포처별 결과는 [자료 조사](evidence/ARRAYDPS.md)에 있습니다. |

`FULLY_REPRODUCED`는 CSV의 개별 조건에만 부여합니다. 열에 관측값이 비어 있으면 공개값을 실제 점수로 사용하지 않았습니다. `SCORE_MISMATCH`는 전체 실행과 공개값의 차이, `BLOCKED`는 특정 필수 자산 또는 프로토콜을 확인할 수 없는 상태, `NOT_EVALUATED`는 유효한 전체 점수를 아직 산출하지 않은 상태입니다.
