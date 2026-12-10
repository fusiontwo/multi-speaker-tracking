#!/bin/bash
# LibriSpeech train-clean-100 (CC BY 4.0, openslr 12) for a possible SPATEX fixed-4 retraining (directive 4.4). md5 from openslr md5sum.txt.
set -u
D=/home/yereum/speech-official-XyMSS1/data/librispeech-train-clean-100
cd $D
curl -sSL --interface wlp9s0 -o md5sum.txt https://www.openslr.org/resources/12/md5sum.txt
for try in 1 2 3 4; do
  curl -sSL --interface wlp9s0 -C - --retry 3 -o train-clean-100.tar.gz https://www.openslr.org/resources/12/train-clean-100.tar.gz
  grep " train-clean-100.tar.gz" md5sum.txt | md5sum -c && break
done
grep " train-clean-100.tar.gz" md5sum.txt | md5sum -c || { echo MD5 FAIL; exit 1; }
mkdir -p extracted && tar -xzf train-clean-100.tar.gz -C extracted --no-same-owner && echo "$(date +%T) extracted"
