# V12 주석 규약 민감도 검사

[FastMSS 고정 버전](https://github.com/popcornell/FastMSS/blob/e3d6c157d5e02c41ba409e3c032e467158b11100/resources/notsofar1-channels_mfa_rttms.tar.gz)의 MFA RTTM과 원본 구간 및 단어 주석을 대조했다. 모델 점수를 산출하거나 경계·시계를 조정하지 않았다.

## 사용 범위

|행 집합|기존 수|MC RTTM 대체|원본 JSON 유지|해석|
|---|---:|---:|---:|---|
|train|75|52|23|혼합 주석|
|dev|4|2|2|혼합 주석|
|holdout|10|10|0|전 회의 강제 정렬 주석|

기존 순서와 모든 행을 보존했다. 각 행의 spk, annot, refsha만 변경했다. [coverage.json](coverage.json)의 segment_fallback은 해당 회의 RTTM이 원본 배포 압축 파일에 없다. 누락분에 이름이 비슷한 타 녹음의 주석을 붙이지 않았다. 원래 참가자와 방, 회의 분리 확인은 기존 manifest를 사용한다. 같은 사람이 별칭과 P 번호 두 개로 표시될 수 있으므로 이 보조 manifest로 사람 수를 다시 세면 안 된다. 기존 주석과의 비교에서는 음성·모델·결정·분모 규약을 고정하고 주석별 분모 수치 변화를 함께 보고한다.

## 연결 근거

* 로컬 `../../baseline/.artifacts/src/chime-utils/chime_utils/bin/org_tools.py` 31행과 202행에서 mc_plaza_0은 장치 번호 1, 인덱스 0, MC 접미 7이다. devices.json의 해당 장치, channels_num=7, ch0..6 파일 순서와 원음 헤더를 확인했다. 로컬 dgen/c8map.json의 sessions_map과 spk_map을 이용해 S{회의번호}107과 notsofar1_Pxxx 명단을 대조했다. 강제 정렬 64회의 전부 명단·세션이 일치했고 시간 범위 이탈은 없었다.
* 로컬 locks/nsf-forced.json에 등록된 압축 해시 및 1,222개 RTTM 목록을 검사하고 사용한 모든 RTTM을 압축 내부 바이트와 대조했다. train/dev 중 RTTM이 있는 54회의에는 로컬 240629.1_eval_small_with_GT와 240825.1_eval_full_with_GT에서 파싱한 원본 전사도 일치한다. holdout의 원본 버전은 240825.1_train이다.
* 모든 대응 MC 기기의 RTTM은 세션 ID를 제외하면 회의 내에서 같았다. 특정 마이크에 맞춰 물리적 전파 지연을 보정했다는 근거는 없다.

## 민감도 및 동기

[회의별 기록](label_check.csv)과 [집계](summary.json)는 10 ms bin 중심에 활성인 동일 ID를 사용했다. 원본 segment는 각 전사 구간, word는 word_timing 구간들의 합집합이며 간격을 메우지 않았다. holdout의 2,173개 전사 중 43개는 단어 시각이 없다.

|holdout 10회의|화자 활성 프레임|중첩 시간 프레임|원본 segment와 화자별 IoU 합산값|
|---|---:|---:|---:|
|segment|455,146|90,687|1|
|word|427,317|76,769|0.9389|
|FastMSS|405,186|65,532|0.8864|

IoU는 각 화자·회의의 교집합과 합집합을 각각 합산해 나눈 값이다. 강제 정렬과 단어 주석 간 IoU는 0.9110이다. 주석별 발화시간과 중첩량이 달라져 한 주석의 지표 개선을 그대로 모델 개선으로 해석할 수 없다.

화자별 이진 마스크에서 평균을 빼고 ±2초 내 교차상관의 합이 최대인 시간차를 조사했다. holdout 회의별 중앙값은 FastMSS에서 segment를 뺀 값이 0 ms, word를 뺀 값이 −20 ms다. ch0의 10 ms 로그 에너지와 FastMSS 발화 여부 사이에서는 에너지가 중앙값 20 ms 늦었다. 각 회의 진행률 20·50·80%에서 1초씩 ch0과 다른 마이크의 파형 교차상관을 ±80표본 범위에서 조사했다. 180회 절대 피크 시차의 중앙값은 3표본, 최대 5표본이었다. 전파 지연·반사·잡음이 혼재하므로 정확한 시계 오차나 녹음 전체 동기 보장이 되지 않는다.

## 재현

OBS4 루트에서 실행한다.

```bash
export THREADS=1
source env.sh
export TMPDIR="$PWD/v12/forced" XDG_CACHE_HOME="$PWD/v12/forced"
python -B v12/forced/build.py
python -B v12/forced/versions.py
python -B v12/forced/check.py
sha256sum -c v12/forced/manifest.sha256 v12/forced/inputs.sha256
```
