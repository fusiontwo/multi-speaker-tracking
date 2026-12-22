2026-12-18 03:51 KST. PID 3527353 stopped by SIGINT after last progress at 2250/9975 of all-20 AISHELL stage per user instruction. No GPU worker left. Earlier N01, N11, NOTSOFAR, all synthetic caches complete. Only independent CPU work continues. Raw log logs/acoustic.log. The interrupted portion has no usable saved acoustic predictions. If later authorized, the original whole-meeting command from obs4 is `NEMO_GPU=0 models/nemo.sh inference/acoustic.py test >logs/acoustic_full_retry.log 2>&1`. No automatic restart. CPU prefix artifacts use separate names.

추가 경로는 GPU 사용이 다시 허용된 경우에만 수동으로 실행한다. 입력 중 완료 파일은 건너뛰고 4회의씩 저장한다. batch 크기가 바뀌므로 원래 20회의 일괄 실행과 수치가 일치한다고 가정하지 않는다. OBS4에서 기존 셸의 CUDA_VISIBLE_DEVICES를 수동 변경하지 않아도 models/nemo.sh가 명시된 장치만 사용한다.

```bash
NEMO_GPU=0 models/nemo.sh inference/acoustic.py test-batched >logs/acoustic_batched_retry.log 2>&1
bash scripts/score_full.sh
```

주 실험 원래 범위는 `NEMO_GPU=0 models/nemo.sh inference/acoustic.py synth train dev test`이다. 현재 synth, train, dev는 완료되어 있다. 원래 test는 20회의 동시 배치이며 시작 구간 및 중앙 CPU 평가 파일명과 구분된다. 신규 GPU 실행과 자동 재개는 하지 않았다.
