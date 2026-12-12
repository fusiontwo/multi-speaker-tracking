# GPT-6.2 Astra 텍스트 화자 식별

공개 NOTSOFAR-1의 같은 평가 발화 902개에 대해, 구독에 포함된 Codex의 GPT-6.2 Astra가 화자를 추정한다. 모델에 보내는 데이터는 해당 회의의 등록 전사, 직전 최대 10개의 무라벨 전사, 현재 발화의 전사다. 그림에는 Qwen 30B(주황), GPT-6.2 Astra(보라), SRP-PHAT(파랑), ECAPA-TDNN(초록) 순서로 실측값을 표시한다. 언어 모델 두 개는 서로 독립적으로 분류한다. 통합 결과표의 `L`은 Qwen 30B, `Astra`는 GPT-6.2 Astra다. 오류 중복은 네 모델의 여섯 쌍 모두에 대해 산출한다.

| 실행 조건 | 설정 |
|---|---|
| 추론 모델 | `gpt-6.2-astra`, reasoning effort `max`, 표준 속도 |
| 입력 격리 | 발화당 독립적인 임시 세션, 빈 작업 디렉터리, 파일·네트워크 도구 사용을 검출하면 중단 |
| 재현 가능성 | 기존 지시문·입력 JSON·후보 순서를 고정. Qwen 30B 입력 해시와 대조. 서비스가 제공하는 모델 ID를 기록하며 서버 가중치 스냅샷·난수 시드·temperature는 지정할 수 없음 |
| 출력 | 자유 생성한 최종 문자열을 보관. 등록 목록 밖의 출력도 해당 발화의 오류로 집계 |
| 사용량 | ChatGPT 로그인으로 포함 사용량을 확인. 각 호출 전에 사용량 95% 도달, 구독 사용 불가 또는 추가 크레딧 보유 상태를 감지하면 신규 요청을 중지 |
| 채점 | 47개 회의 단위로 10,000회 대응 부트스트랩. 같은 발화에서 Qwen 30B가 틀리고 Astra가 맞힌 수와 반대의 경우를 별도로 계산 |

서비스의 추가 지시문과 내부 추론 토큰을 포함하는 조건이다. Qwen의 greedy 디코딩과 8토큰 제한과는 차이가 있다. 독립 세션에서 실제 발생한 항목 종류, 서비스 보고 토큰 수, 화자 ID 원응답, 입력 해시를 발화별로 저장한다. 모델 수준의 재현에는 제공자 버전과 비결정성이 영향을 준다.

## 실행

프로젝트 루트에서 실행한다. 로컬 Python 표준 라이브러리, ChatGPT에 로그인한 Codex CLI, 기존 프로젝트의 평가 환경이 필요하다. 처음 두 개의 실제 요청은 전체 결과에 한 번씩만 포함한다. 실행 중단 후 같은 설정으로 재시작하면 완료한 행부터 복구한다.

```bash
python llm-only/frontier/run.py --smoke --workers 1
python llm-only/frontier/run.py --workers 10
OPENBLAS_NUM_THREADS=1 evaluation/.venv/bin/python llm-only/frontier/evaluate.py
OPENBLAS_NUM_THREADS=1 evaluation/.venv/bin/python llm-only/frontier/publish.py
```

`results/utterances/`에는 완료한 발화의 응답이 원자적으로 기록된다. 전체 실행을 끝내면 `results/predictions.csv`, `details.jsonl`, `receipt.json`이 생성된다. 검증 후 6종의 PDF·SVG·PNG를 공통 그림 디렉터리에 게시한다. [모델·구독 한도 안내](https://developers.openai.com/codex/pricing) · [기존 30B 보고서](../../reports/study_30b.md)
