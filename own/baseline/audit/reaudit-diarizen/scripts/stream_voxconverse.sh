#!/usr/bin/env bash
host=mm.kaist.ac.kr
ip=$(dig +short +time=3 +tries=2 -b 192.168.0.20 @192.168.0.1 $host | grep -E '^[0-9.]+$' | head -1)
curl -sS -f --interface wlp9s0 --max-time 7200 --resolve "$host:443:$ip" "https://$host/datasets/voxconverse/data/voxconverse_test_wav.zip" | nice -n 19 python3 -I scripts/zip_stream_hash.py out/voxconverse_archive_hashes.json out/voxconverse/zip_tail.bin 4272764397
