#!/usr/bin/env bash
host=speech-lab-share-data.oss-cn-shanghai.aliyuncs.com
ip=$(dig +short +time=3 +tries=2 -b 192.168.0.20 @192.168.0.1 $host | grep -E '^[0-9.]+$' | head -1)
curl -sS -f --interface wlp9s0 --max-time 7200 --resolve "$host:443:$ip" "https://$host/AliMeeting/openlr/Test_Ali.tar.gz" | nice -n 19 python3 -I scripts/alimeeting_archive_hash.py out/alimeeting_archive_hashes.json
