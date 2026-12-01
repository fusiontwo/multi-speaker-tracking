#!/usr/bin/env bash
# Retry the AMI files that returned HTTP 403, one at a time with a pause. Appends to out/ami_edinburgh_sha256_retry.txt
host=groups.inf.ed.ac.uk
ip=$(dig +short +time=3 +tries=2 -b 192.168.0.20 @192.168.0.1 $host | grep -E '^[0-9.]+$' | head -1)
for s in "$@"; do
  for attempt in 1 2 3; do
    sleep 30
    url="https://$host/ami/AMICorpusMirror/amicorpus/$s/audio/$s.Array1-01.wav"
    code=$(curl -sS --interface wlp9s0 --max-time 900 --resolve "$host:443:$ip" -o >(sha256sum | cut -d' ' -f1 > /tmp/claude-1000/-home-yereum-proj-multi-speaker-own-baseline/af27eff5-70bb-414b-b42b-de1b66439377/scratchpad/ami_$s.sha) -w '%{http_code}' "$url")
    sleep 2
    if [ "$code" = 200 ]; then echo "$s $(cat /tmp/claude-1000/-home-yereum-proj-multi-speaker-own-baseline/af27eff5-70bb-414b-b42b-de1b66439377/scratchpad/ami_$s.sha) $url"; break; else echo "# $s attempt $attempt HTTP $code" >&2; fi
  done
done
