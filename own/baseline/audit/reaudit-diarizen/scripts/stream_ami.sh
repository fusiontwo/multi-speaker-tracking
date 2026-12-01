#!/usr/bin/env bash
# Stream the official Edinburgh AMI Array1-01 test WAVs and hash them (nothing is stored). Output: out/ami_edinburgh_sha256.txt
host=groups.inf.ed.ac.uk
ip=$(dig +short +time=3 +tries=2 -b 192.168.0.20 @192.168.0.1 $host | grep -E '^[0-9.]+$' | head -1)
for s in EN2002a EN2002b EN2002c EN2002d ES2004a ES2004b ES2004c ES2004d IS1009a IS1009b IS1009c IS1009d TS3003a TS3003b TS3003c TS3003d; do
  url="https://$host/ami/AMICorpusMirror/amicorpus/$s/audio/$s.Array1-01.wav"
  h=$(curl -sS -f --interface wlp9s0 --max-time 900 --resolve "$host:443:$ip" "$url" | sha256sum | cut -d' ' -f1)
  echo "$s $h $url"
done
