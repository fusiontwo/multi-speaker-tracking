# AMI Encoder Lab

## 실행

Ubuntu x86-64와 Conda 환경에서 프로젝트 폴더를 연다. 최초 한 번만 설치한다.

```bash
bash setup_conda.sh
conda activate ami-encoders
```

환경을 활성화한 후에는 아래 명령만 실행한다.

```bash
python main.py
```

AMI ES2002a의 Array1 8채널 샘플이 포함되어 있다. 처음 실행하면 가중치 로딩과 JAX 컴파일에 시간이 걸린다. 준비가 끝나면 66.96초부터 240 ms씩 세 번 처리한다. 화면에는 레이어별 IN과 OUT의 크기, 자료형, 앞 6개 값과 최종 임베딩이 나온다.

## 세 경로

각 인코더는 같은 PCM 청크를 받아 `step(chunk)`에서 float32 NumPy 배열 하나를 반환한다. 다른 인코더의 코드, 출력, 상태를 참조하지 않는다. 전체 실행에서는 같은 청크만 병렬 처리하고 다음 청크로 넘어간다.

| 인코더 | 입력과 연산 | 반환값 |
|---|---|---|
| [Spatial](encoder/spatial_encoder.py) | 마이크 8개와 좌표. 10 ms 이력과 현재 청크에서 크기·위상 패치를 만들고 5개 Transformer 블록과 CLS 분류 경로의 두 번째 ReLU까지 처리 | [1, 256] |
| [Acoustic](encoder/acoustic_encoder.py) | 기준 마이크에서 Log-Mel 24프레임을 3개 토큰으로 묶고 31개 Transformer 블록을 통과한 뒤 시간 평균 | [1, 512] |
| [Context](encoder/context_encoder.py) | 기준 마이크에서 별도 STFT, CNN 4층과 LSTM을 거쳐 마지막 완전한 프레임의 은닉 상태 추출 | [1, 128] |

Context는 발화와 침묵의 시간적 흐름을 표현한다. 화자 ID나 언어 의미를 예측하지 않는다. Acoustic은 화자 캐시를 쓰지 않으므로 출력에 표시되는 화자 슬롯 번호가 다음 청크에도 같은 사람을 뜻한다고 가정할 수 없다. 이 단계는 임베딩 추출까지이며 세 표현의 융합과 화자별 파형 복원은 포함하지 않는다.

## 설정

[main.py](main.py) 맨 위의 값만 바꾼다. 명령은 그대로 유지한다.

- `ENCODER = "all"`에서 하나만 보려면 `"spatial"`, `"acoustic"`, `"context"` 또는 `"input"`으로 바꾼다. 선택한 인코더만 불러온다.
- `DETAIL = "layers"`는 레이어 단위이며 `"ops"`는 블록 안의 Q, K, V 등도 보여 준다. `MATCH`에 `"spatial.block01"`처럼 이름의 일부를 적으면 해당 항목과 최종 벡터만 보인다.
- `FULL = True`이면 모든 원소를 출력한다. `SAVE = "outputs/run1"`처럼 새 폴더를 지정하면 청크마다 NPZ 파일 하나에 선택한 임베딩과 표시한 레이어의 입출력을 저장한다. 기본값은 파일을 만들지 않는다.
- 다른 회의가 필요하면 [preprocess/download.py](preprocess/download.py)의 MEETING을 지정하고 `python preprocess/download.py`를 실행한다. 그 후 main.py의 MEETING에 같은 ID를 넣는다. 원본은 `data/<ID>/audio/`에 저장된다. START는 원본 기준 초, CHUNKS는 청크 수다.

## 스트리밍 경계

16 kHz WAV를 3,840샘플 단위로 실시간 속도에 맞춰 읽는다. 청크 내부의 양방향 연산은 현재 240 ms가 모인 뒤 실행한다. 다음 청크, 전체 녹음 통계, 정답 주석은 쓰지 않는다. [입력 코드](preprocess/input_data.py)는 이전 청크의 끝 353샘플을 보존한다. 각 경로는 필요한 만큼만 사용한다.

Context의 512샘플 프레임은 청크마다 7개와 8개가 번갈아 완성된다. 홀수 번째 청크에서 남은 256샘플은 다음 청크로 넘기므로 마지막 은닉 상태의 시점은 청크 끝보다 16 ms 또는 0 ms 앞선다. 종료 시 남은 불완전한 프레임을 임의로 채우지 않는다. 새 녹음에서는 인스턴스를 다시 만들거나 Context의 `reset()`을 호출한다.

콘솔의 응답 시간은 청크 도착 예정 시점부터 읽기, 연산, 출력까지다. 초기 로딩·워밍업과 240 ms 수집 시간은 제외한다. 실제 마이크 입력이나 장치 지연을 측정한 값은 아니다. 응답이 240 ms를 넘으면 마감 초과로 집계한다. 전체 값 출력과 파일 저장 시 부담이 커진다.

공간 및 문맥 가중치는 동봉했다. 설치 시 음향 가중치 약 397 MB를 models/diarization/에 내려받는다. 기존 파일이 있으면 체크섬을 확인해 재사용한다. [원본 모델, 데이터 및 변경 내역](licenses/SOURCES.md)
