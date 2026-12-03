# Qwen3 4B·30B 언어 모델 비교

기존 4B 실험과 같은 47개 회의, 902개 발화에서 텍스트 모델 교체 효과를 측정한다. 입력은 화자당 등록 전사 3개, 직전 최대 10개 무라벨 전사, 현재 전사다. 기존 지시문, 후보 순서, 최대 생성 길이 8토큰, greedy 디코딩과 오류 처리 기준을 사용한다.

| 실행 | 체크포인트 | 정밀도·실행기 |
|---|---|---|
| 기존 결과 | Qwen3-4B-Instruct-2507 | BF16, Transformers |
| 대조군 | Qwen3-4B-Instruct-2507 | Q4_K_M, llama.cpp |
| 비교 모델 | Qwen3-30B-A3B-Instruct-2507 | Q4_K_M, llama.cpp |

30B는 총 30.5B 중 토큰당 3.3B를 활성화하는 MoE 모델이다. 두 GGUF 실행은 동일한 CPU 실행기와 양자화 방식을 사용한다. 결과 차이에는 모델 구조 및 학습 차이도 반영된다. 모델별 revision과 파일 SHA-256은 [config.json](config.json)에 기록한다. [30B 원본](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) · [30B 변환본](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF) · [4B 변환본](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF)

### 재현

프로젝트 루트에서 실행한다. 기존 L 토크나이저와 가상환경, 고정된 공통 매니페스트가 필요하다. 추론기는 로컬 루프백 주소에서 실행하며 입력은 L 전용 매니페스트에서만 읽는다.

```bash
llm-only/.venv/bin/python llm-only/comparison-30b/setup.py
for model in 4b-control 30b; do
  llm-only/.venv/bin/python llm-only/comparison-30b/run.py "$model" --smoke
  llm-only/.venv/bin/python llm-only/comparison-30b/run.py "$model"
  llm-only/.venv/bin/python llm-only/scripts/verify_prompts.py --results "llm-only/comparison-30b/results/$model"
done
OPENBLAS_NUM_THREADS=1 evaluation/.venv/bin/python llm-only/comparison-30b/evaluate.py
OPENBLAS_NUM_THREADS=1 evaluation/.venv/bin/python llm-only/comparison-30b/verify_scores.py
```

완료한 발화는 실행별 `results/<model>/details.jsonl`에 원응답·토큰·프롬프트 해시와 함께 기록한다. 재실행 시 설정과 기록된 키를 확인하고 다음 발화부터 진행한다. 전체 추론 후 동일 스키마의 `predictions.csv`와 해시를 저장한다.

평가는 세 실행의 발화 키·경계·프롬프트 해시·등록 ID·출력 상태를 대조한다. 47개 회의를 같은 방식으로 10,000회 복원추출해 SAE, 조건별 SAE와 전체 SAE의 차이, 실행 간 대응 차이의 95% 신뢰구간을 산출한다. 언어적 모호성은 기존에 동결한 자동 판정을 사용한다. [발화 선정 규약](../../reports/protocol.md)

여섯 주 그림은 30B의 발화별 출력과 원래 S·V 출력을 다시 채점해 PDF·SVG·PNG로 생성한다. [30B 그림 보관본](results/original-30b/figures) · [30B 그래프 입력](../../evaluation/results/lsv-30b) · [보관된 4B 그림](results/original-4b/figures) · [모델 간 대응 비교](results/paired_comparisons.csv)
