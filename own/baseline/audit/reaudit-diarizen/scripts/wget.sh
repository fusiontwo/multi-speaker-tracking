#!/usr/bin/env bash
# Read-only fetch over Wi-Fi: resolve with the Wi-Fi router's DNS, then curl bound to wlp9s0. Usage: wget.sh <url> <out>
url=$1; out=$2
host=$(echo "$url" | sed -E 's#^https?://([^/]+)/.*#\1#')
ip=$(dig +short +time=3 +tries=2 -b 192.168.0.20 @192.168.0.1 "$host" | grep -E '^[0-9.]+$' | head -1)
[ -n "$ip" ] || { echo "no DNS for $host" >&2; exit 2; }
curl -sS -L --interface wlp9s0 --max-time ${CURL_MAX_TIME:-120} --resolve "$host:443:$ip" -o "$out" -w "%{http_code} $host $ip\n" "$url"
