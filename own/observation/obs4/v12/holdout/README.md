# V12 실측 회의 분리 검증

[동결 manifest](holdout.json)는 로컬 OBS3 NOTSOFAR의 train_set/240825.1_train 아래 보유한 10회의 전부다. 회의별 mc_plaza_0 생음성 7개를 순서대로 연결한다. 총 1.035848시간, 방 4개, 참가자 별칭 8개다. 10회의 모두 4개 별칭이고 Jim이 전 회의에 등장한다. 총 40개의 독립 화자로 세면 안 된다. 메타데이터 보관 경로는 [입력 해시](inputs.sha256)에 있다. 기존 split을 변경하지 않았다.

* 선택 기준은 보유한 해당 디렉터리 전체와 V9 train+dev 간의 회의·별칭·방·파일 분리다. 오디오 및 전사 파일 해시와 정규화된 전사 시각·텍스트 조합이 V9 train/dev/test 어느 것과도 같지 않았다. 전사 내용이나 발화 특성으로 회의를 선별하지 않았다. 전 회의의 전사 ID가 참가자 명단과 일치하고 시작·종료 시간이 파일 길이 안에 있는지 검증했다. 모든 WAV는 16 kHz mono이며 회의 안에서 길이가 같다. 표본 단위 동기화와 주석 오차는 이 검사로 보장되지 않는다.
* **독립성 범위**는 OBS4에 이전 결과가 없는 회의 단위다. OBS3 manifest의 10개 모두 train 역할이다. 공식적으로도 train_set이므로 백본 사전학습 노출 가능성을 배제하지 못한다. V9 test에 8개 별칭 모두와 3개 방이 이미 등장했다. ROOM_10020만 V9 test와 방이 다르다. V9 train+dev와는 별칭과 방이 모두 분리된다. 이미 V9 test 결과를 본 연구 과정까지 고려하면 미관측 사람·환경에 대한 독립 반복은 입증할 수 없다. 대응 비교는 회의 단위로 수행하고 방 단위 민감도와 작은 표본 한계를 명시한다.
* [노출 검색](exposure.txt)은 V12 생성 전 OBS4 파일명 및 CSV·JSON(L)·TXT·Markdown·TSV·로그·Python 텍스트에서 각 회의 ID를 조사했다. 기존 재고 목록에만 등장했다. 회의명이 없는 캐시나 타 프로젝트의 이용 이력까지 증명할 수는 없다.
* 외부 로컬 저장소 nsf-audio의 WAV 160개는 sc 기기 파일이며 7채널 배열이 없다. nsf-forced는 RTTM, nsf-qa는 JSON만 있고 nsf-close에서 유효 파일을 확인하지 못했다. own/data/notsofar의 129개 회의 모두 V9 train+dev와 별칭이 겹친다. 기존 AISHELL-4 및 AliMeeting 20개씩은 이미 OBS4에서 일부라도 사용했다. 로컬 AMI의 기존 다채널 두 회의도 V11이 사용했다. LOCATA는 별도 위치추정 실험에 적합하고 WOLF는 직접 화자 주석을 확인하지 못해 이 회의군에 합치지 않았다.

OBS4 루트에서 재실행한다. 모델 추론 및 평가는 포함하지 않는다.

```bash
python v12/holdout/freeze.py
sha256sum -c v12/holdout/holdout.sha256 v12/holdout/inputs.sha256
python v12/holdout/exposure.py
```
