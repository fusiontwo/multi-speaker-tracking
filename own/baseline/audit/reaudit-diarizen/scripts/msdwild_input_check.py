"""MSDWild few.val inputs: parse the central directory of the official archive (tail fetched by HTTP range from the URL in
locks/msdwild-official.json) and compare CRC32 / size of wav/<uid>.wav with the local input files named by the manifest.
Usage: python3 -I msdwild_input_check.py <artifacts> <baseline> <zip tail> <total bytes> <out.json>"""
import json, struct, sys, zlib
from pathlib import Path
root, base, tail_p, total, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
tail = tail_p.read_bytes(); off0 = total - len(tail)
e = tail.rfind(b'PK\x05\x06'); assert e >= 0
cd_size, cd_off = struct.unpack('<II', tail[e + 12:e + 20]); n = struct.unpack('<H', tail[e + 10:e + 12])[0]
if cd_off == 0xFFFFFFFF or n == 0xFFFF:
    l = tail.rfind(b'PK\x06\x07', 0, e); z = struct.unpack('<Q', tail[l + 8:l + 16])[0] - off0
    assert tail[z:z + 4] == b'PK\x06\x06'
    n, cd_size, cd_off = struct.unpack('<QQQ', tail[z + 32:z + 56])
p = cd_off - off0; assert p >= 0, 'central directory not inside the fetched tail'
entries = {}
for _ in range(n):
    assert tail[p:p + 4] == b'PK\x01\x02'
    crc, csize, usize = struct.unpack('<III', tail[p + 16:p + 28]); fl, el, cl = struct.unpack('<HHH', tail[p + 28:p + 34])
    name = tail[p + 46:p + 46 + fl].decode('utf-8', 'replace'); extra = tail[p + 46 + fl:p + 46 + fl + el]
    if usize == 0xFFFFFFFF:
        q = 0
        while q < len(extra):
            hid, hl = struct.unpack('<HH', extra[q:q + 4])
            if hid == 1: usize = struct.unpack('<Q', extra[q + 4:q + 12])[0]; break
            q += 4 + hl
    entries[name] = (crc, usize); p += 46 + fl + el + cl
lock = json.loads((base / 'locks/msdwild-official.json').read_text())
rows = json.loads((root / 'data/diarization-benchmarks/msdwild/manifest.json').read_text())
bad, lockbad = [], []
for r in rows:
    name = next((k for k in entries if k.endswith('wav/' + r['uid'] + '.wav')), None)
    data = Path(r['file']).read_bytes()
    c = f'{zlib.crc32(data):08x}'
    if name is None or entries[name][0] != int(c, 16) or entries[name][1] != len(data):
        bad.append(r['uid'])
    if lock['files'][r['uid']]['crc32'] != c or r['zip_crc32'] != c:
        lockbad.append(r['uid'])
res = dict(archive_bytes=total, lock_bytes=lock['bytes'], central_entries=len(entries), wav_entries=sum(k.endswith('.wav') for k in entries),
           manifest_rows=len(rows), local_not_equal_official_crc_size=bad, lock_or_manifest_crc_differs=lockbad)
json.dump(res, open(out, 'w'), indent=1); print(res)
