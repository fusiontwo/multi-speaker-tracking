set -e
cd "$1"
for spec in "AliMeeting alimeeting 233219688 67236202 233059830" "AISHELL aishell 271958442 79203067 271842452"; do
  set -- $spec
  url="https://huggingface.co/aplaquet/IS2024-powerset-calibration/resolve/f16484dff77dfee6ded6897880dfc9c786b1b49c/model_inference/pretrained_checkpoint_@$1.SpeakerDiarization.Benchmark.test@$2.inf.parquet"
  curl --interface wlp9s0 -sS -L -m 1200 -A "generic-client" -r 0-$(($4-1)) -o head_$2.bin "$url"
  curl --interface wlp9s0 -sS -L -m 300 -A "generic-client" -r $5-$(($3-1)) -o end_$2.bin "$url"
  truncate -s $3 sparse_$2.parquet
  dd if=head_$2.bin of=sparse_$2.parquet conv=notrunc status=none
  dd if=end_$2.bin of=sparse_$2.parquet bs=65536 oflag=seek_bytes seek=$5 conv=notrunc status=none
  rm head_$2.bin
  ls -la sparse_$2.parquet end_$2.bin
done
echo DONE
