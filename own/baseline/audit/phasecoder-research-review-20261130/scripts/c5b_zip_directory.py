"""Check 5a: list every eval Task 3-6 recording in the official LOCATA eval.zip central directory (HTTP range GETs of the
directory only, no audio) and compare with the frozen holdout list and the inventory (names, sizes, CRC-32).
Writes out/c5b_zip_directory.json."""
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

URL = 'https://zenodo.org/records/3630471/files/eval.zip'
UA = 'research-client (read-only)'
PKG = Path('/home/yereum/proj/multi-speaker/own/baseline')
OUT = (PKG / '.artifacts').resolve() / 'outputs/phasecoder-research-20261130'


class RangeFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos, self.n = url, size, 0, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        k = min(len(b), self.size - self.pos)
        if k <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{self.pos + k - 1}', 'User-Agent': UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        self.n += 1
        return len(data)


req = urllib.request.Request(URL, method='HEAD', headers={'User-Agent': UA})
with urllib.request.urlopen(req, timeout=60) as r:
    size = int(r.headers['Content-Length'])
f = RangeFile(URL, size)
z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 18))
infos = z.infolist()
recs_all = sorted({'/'.join(i.filename.split('/')[:3]) for i in infos
                   if re.match(r'eval/task[3-6]/recording\d+/', i.filename)})
recs_b2 = sorted({'/'.join(i.filename.split('/')[:3]) for i in infos
                  if re.match(r'eval/task[3-6]/recording\d+/benchmark2/', i.filename)})
arrays = {}
for i in infos:
    m = re.match(r'(eval/task[3-6]/recording\d+)/([^/]+)/', i.filename)
    if m:
        arrays.setdefault(m.group(1), set()).add(m.group(2))
frozen = json.loads((OUT / 'frozen-design.json').read_text())['holdout']['locata']
inv = {m['name']: (m['size'], m['crc32']) for m in json.loads((OUT / 'inventory.json').read_text())['members']}
zipm = {i.filename: (i.file_size, f'{i.CRC:08x}') for i in infos if i.filename in inv}
res = dict(zip_bytes=size, range_requests=f.n, members_total=len(infos), task3_6_recordings_any_array=recs_all,
           task3_6_recordings_with_benchmark2=recs_b2, arrays_per_recording={k: sorted(v) for k, v in arrays.items()},
           frozen_holdout_equals_benchmark2_list=sorted(frozen) == recs_b2,
           inventory_members=len(inv), inventory_members_matching_zip=sum(zipm.get(k) == v for k, v in inv.items()))
(PKG / 'audit/phasecoder-research-review-20261130/out/c5b_zip_directory.json').write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps({k: v for k, v in res.items() if k != 'arrays_per_recording'}, indent=1))
