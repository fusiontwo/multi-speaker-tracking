#!/usr/bin/env bash
# Fetch the official RSL2019 archive (Zenodo record 4925958) for the PhaseCoder paper-faithful evaluation
# (PROTOCOL.md "Registered 2026-12-02 ... PhaseCoder paper-faithful"). Parallel HTTP range requests over both links,
# ordered reassembly, then MD5 (Zenodo) and SHA-256 (project inventory) verification. Read-only use afterwards.
set -euo pipefail
URL=https://zenodo.org/records/4925958/files/RSL2019.tar.gz
SIZE=18450132997
MD5=dd52ddd1fd51211cbe4919e9ecf7b401
SHA=068678d948cc71eb98fb5ffa2e750ababa3c38ab6a4a64f2d68720d67323a762
DEST=/home/yereum/speech-official-XyMSS1/data/rsl2019-archive-20261202
CHUNK=$((64*1024*1024))
mkdir -p "$DEST/parts"
N=$(( (SIZE + CHUNK - 1) / CHUNK ))
echo "start $(date -Is) chunks=$N"
fetch() {
  i=$1; s=$(( i * CHUNK )); e=$(( s + CHUNK - 1 )); [ $e -ge $SIZE ] && e=$(( SIZE - 1 ))
  want=$(( e - s + 1 )); f="$DEST/parts/$(printf %05d $i)"
  if [ -f "$f" ] && [ "$(stat -c %s "$f")" -eq $want ]; then return 0; fi
  if [ $(( i % 4 )) -eq 3 ]; then IF=eno1; else IF=wlp9s0; fi
  for try in 1 2 3 4 5 6 7 8; do
    if curl --interface $IF -s -L --fail --max-time 900 -r $s-$e -o "$f.tmp" "$URL" && [ "$(stat -c %s "$f.tmp")" -eq $want ]; then
      mv "$f.tmp" "$f"; return 0; fi
    sleep $(( try * 5 ))
  done
  echo "FAILED chunk $i"; return 1
}
export -f fetch; export URL SIZE CHUNK DEST
seq 0 $((N-1)) | xargs -P 12 -I{} bash -c 'fetch {}'
echo "downloaded $(date -Is)"
OUTF="$DEST/RSL2019.tar.gz"
: > "$OUTF.tmp"
for i in $(seq 0 $((N-1))); do cat "$DEST/parts/$(printf %05d $i)" >> "$OUTF.tmp"; done
[ "$(stat -c %s "$OUTF.tmp")" -eq $SIZE ]
got_md5=$(md5sum "$OUTF.tmp" | cut -d' ' -f1); got_sha=$(sha256sum "$OUTF.tmp" | cut -d' ' -f1)
echo "md5 $got_md5 sha256 $got_sha"
[ "$got_md5" = "$MD5" ] && [ "$got_sha" = "$SHA" ]
mv "$OUTF.tmp" "$OUTF"
rm -r "$DEST/parts"   # own temporary range parts of this fetch only
printf '{"url":"%s","bytes":%s,"md5":"%s","sha256":"%s","verified_kst":"%s"}\n' "$URL" $SIZE "$got_md5" "$got_sha" "$(TZ=Asia/Seoul date -Is)" > "$DEST/verified.json"
echo "done $(date -Is)"
