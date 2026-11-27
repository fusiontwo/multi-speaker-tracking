"""Inspect the RSL release's MATLAB data, scripts and README without executing them."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

import numpy as np
from scipy.io import loadmat, whosmat

from verify_audio_archive import OrderedRanges, ROOT, SOURCES, fetch_range

base = Path(__file__).resolve().parents[1]
inputs = base/'evidence/inputs'


class MetadataRanges(OrderedRanges):
    def fetch(self, offset):
        last = min(self.size, offset+self.block_bytes)-1
        key = f'{offset:012}-{last:012}.*.bin'
        for folder in (ROOT/'staging/rsl2019-ranges', Path('/dev/shm')/f'official-rsl-ranges-{os.getuid()}'):
            for path in folder.glob(key):
                data = path.read_bytes()
                assert len(data) == last-offset+1 and hashlib.sha256(data).hexdigest() == path.name.split('.')[1]
                return data
        return fetch_range(self.url, self.size, offset, last)


def inspect(pilot):
    destination = inputs/('phase-rsl-archive-metadata'+('-pilot' if pilot else '')+'.json')
    raw_dir = ROOT/'docs/rsl2019-archive-members'
    url, length, md5 = SOURCES['rsl2019']
    origin = json.loads((ROOT/'data/rsl2019-origin/manifest.json').read_bytes())
    assert (origin['url'], origin['archive_bytes'], origin['archive_md5']) == (url, length, md5)
    rows = []
    stream = MetadataRanges(url, length, workers=1 if pilot else 4)
    try:
        with io.BufferedReader(stream, 1<<20) as buf:
            with tarfile.open(fileobj=buf, mode='r|gz') as archive:
                for member in archive:
                    relative = Path(member.name)
                    if not member.isfile() or relative.suffix.lower() not in ('.m', '.mat', '.txt'):
                        continue
                    assert relative.parts[0] == 'RSL2019' and '..' not in relative.parts
                    data = archive.extractfile(member).read()
                    assert len(data) == member.size
                    path = raw_dir/relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.exists():
                        assert path.read_bytes() == data
                    else:
                        pending = path.with_suffix(path.suffix+'.pending')
                        pending.write_bytes(data)
                        pending.replace(path)
                    row = dict(member=member.name, bytes=member.size, sha256=hashlib.sha256(data).hexdigest())
                    if relative.suffix.lower() == '.mat':
                        row['variables'] = []
                        for name, shape, kind in whosmat(io.BytesIO(data)):
                            var = dict(name=name, shape=shape, kind=kind)
                            if np.prod(shape) <= 256 and kind in ('double','single','uint32','int32','uint16','int16'):
                                values = loadmat(io.BytesIO(data), variable_names=[name])[name]
                                var['values'] = values.ravel().tolist()
                            row['variables'].append(var)
                    rows.append(row)
                    print(len(rows), member.name, flush=True)
                    if pilot:
                        assert member.name == 'RSL2019/100cm/RSL_100_270/f01.mat'
                        assert [(v['name'],v['shape']) for v in row['variables']] == [('length0',(30,1))]
                        break
            if not pilot:
                while buf.read(1<<20):
                    pass
                assert stream.md5.hexdigest() == md5 and stream.sha.hexdigest() == origin['archive_sha256']
                assert len({r['member'] for r in rows}) == len(rows)
                counts = json.loads((inputs/'phase-rsl-complete-corpus-inventory.json').read_bytes())['other_archive_members']
                for suffix in ('.m','.mat','.txt'):
                    assert sum(Path(r['member']).suffix.lower()==suffix for r in rows) == counts[suffix+':other']
    finally:
        stream.pool.shutdown(cancel_futures=True)
    assert rows
    record = dict(pilot=pilot, archive_url=url, archive_bytes=length, complete_archive_checked=not pilot,
                  compressed_prefix_or_archive_sha256=stream.sha.hexdigest(), archive_publisher_md5=md5,
                  checked_member_directory=str(raw_dir), members=rows)
    pending = destination.with_suffix('.pending')
    pending.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    pending.replace(destination)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    inspect(parser.parse_args().pilot)
