# 데이터 독립 검증 담당

모델 학습을 기다리지 않고 원본 데이터, 분할, 화자 표기와 중첩 기준을 검산할 수 있다. 모든 명령은 obs4에서 실행한다. 전체 파형 재해시는 디스크 읽기가 크므로 빠른 검증과 구분한다.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
sha256sum -c data/splits/SHA256SUMS data/splits/confirm.sha256 configs/ali.sha256 configs/middle.sha256 configs/stress.sha256
~/miniconda3/envs/own/bin/python -B tests/inventory_verify.py --maps --stress --prefix
bash scripts/reproduce.sh verify
```

1. data/inventory.json, data/splits/*.jsonl과 각 녹음의 원본 RTTM, TextGrid 또는 JSON을 비교한다. 표본 레이트, 채널 순서, 길이, 끊김, 잘린 라벨 및 중복을 먼저 기록한다. 메타데이터 ID를 그대로 실제 인원으로 보고하지 않는다.
2. 회의, 원본 파일, 채널별 PCM, replay 원본과 화자 ID 중복을 분리해 확인한다. N01은 A·B 반복 모두 한 원본이다. 추가 평가 ali.json과 middle.json은 파일 해시, 구간 시작 및 길이, 시각 변환을 직접 확인한다. 마이크별 시계에는 sweep 기준의 drift를 적용한다. 동시 녹음 여부가 불명확하면 미확인으로 남긴다.
3. annotation을 10 ms 중심 시각에서 독립 변환하고, 겹치는 동일 화자 구간을 합친 뒤 0·1·2인 이상 시간을 집계한다. 첫 30초와 중앙 구간을 구분한다. 화자별 개별 전력 근거가 없으면 weak 레이블은 비운다.
4. 출력은 experiments/intern 아래의 CSV로 분리한다. 열은 recording, source_id, speaker_alias, channel, sr, samples, overlap_s, hash_match, boundary_diff, issue다. 데이터 변경 없이 누락·중복·경계 차이에 원인, 표본 수와 재현 명령을 붙인다. 인접 구간과 다른 마이크를 표본 수로 중복 집계하지 않아야 완료다.
5. 모델 출력이 존재하면 [인터페이스](module_interfaces.md)에 따라 raw의 비트를 풀어 평가기와 비교한다. 실패 사례에는 recording, 시작과 끝 프레임, 기존 슬롯과 새 슬롯, 참조, gate, 적용 행동을 포함한다. 새 임계값을 평가셋에 맞추지 않는다.

## V14 독립 검산

obs4에서 `bash v14/recheck/run.sh`로 OV30 음성과 전사 873행의 manifest 및 녹음별 정수 집계를 다시 검증한다. 코드와 자료 구조는 [검산 보고서](../v14/recheck/README.md)를 따른다. 인턴은 새 회의 목록을 만들 때 exposure.json의 780개 원천에 해당하는 utterances.json, V12 CSS, 기존 합성 원천의 합집합과 대조한다. 별도 환경이라는 이유만으로 같은 녹음을 새 화자로 분류하지 않는다. 9개 녹음의 error_saving 합계는 2,903프레임이며 기준선 인원 0, 1, 2 이상으로 나눠 2,559, 658, −314가 재현돼야 한다. 차이가 있으면 시각 반올림, 슬롯 대응, 패딩 순서와 원본 변경을 조사한다.
