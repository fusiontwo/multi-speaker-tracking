#!/usr/bin/env bash
# P15 evaluation of the PhaseCoder-1.5M INDEPENDENT RETRAIN (reduced scale) checkpoint selected by the registered rule
# (train/state.json "final"), through the unchanged 6M paper-faithful pipeline; CPU only (no GPU lease).
# A = env/phasecoder (cores 8-11), B = env/phasecoder-independent (cores 12-15, set P15_EVAL_B=0 to skip), then score,
# independent re-score and the record. Outputs: .artifacts/outputs/phasecoder-1p5m-retrain-20261202/eval/
set -u
cd /home/yereum/proj/multi-speaker/own/baseline
E=.artifacts/outputs/phasecoder-1p5m-retrain-20261202/eval
mkdir -p $E
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
W=recipes/phasecoder_1p5m_eval_20261202.py
run() {  # label env cores
  nice -n 10 taskset -c $3 .artifacts/env/$2/bin/python -I -B $W infer-locata --label $1 > $E/infer-locata-$1.log 2>&1 && \
  nice -n 10 taskset -c $3 .artifacts/env/$2/bin/python -I -B $W infer-rsl --label $1 > $E/infer-rsl-$1.log 2>&1
  echo "infer $1 exit=$? $(date -Is)"
}
echo "start $(date -Is)"
run A phasecoder 8-11 &
PA=$!
if [ "${P15_EVAL_B:-1}" = "1" ]; then run B phasecoder-independent 12-15 & PB=$!; wait $PB; fi
wait $PA
nice -n 10 .artifacts/env/phasecoder/bin/python -I -B $W score > $E/score.log 2>&1; echo "score exit=$? $(date -Is)"
for L in A B; do
  if [ -f $E/$L/rsl/rsl-test.npz ]; then
    nice -n 10 .artifacts/env/phasecoder/bin/python -I -B recipes/phasecoder_1p5m_rescore_20261202.py $E $L > $E/rescore-$L.json 2> $E/rescore-$L.log
    echo "rescore $L exit=$? $(date -Is)"
  fi
done
python3 -I -B recipes/phasecoder_1p5m_record_20261202.py > $E/record.log 2>&1; echo "record exit=$? $(date -Is)"
echo "done $(date -Is)"
