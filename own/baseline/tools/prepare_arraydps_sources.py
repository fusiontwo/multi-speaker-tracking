"""Fetch only the original WSJ utterances named in MERL's two official test lists."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import time
import zipfile
import zlib

import requests
import soundfile as sf

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
MIRROR = json.loads((BASE / 'evidence/inputs/arraydps-source-coverage.json').read_text())
MERL = 'https://www.merl.com/research/highlights/deep-clustering/create-speaker-mixtures.zip'
MERL_SHA = '6833b01fe2f7b7c63c2e197c56eeb07686b7386e9796543789ad60b4fd34eb63'
PREFIX = 'wsj0_prepared_sph2pipe/'


def read_range(start, end):
    for attempt in range(5):
        try:
            response = requests.get(MIRROR['archive_url'], headers={'Range': f'bytes={start}-{end}'}, timeout=(20, 90))
            response.raise_for_status()
            want = f"bytes {start}-{end}/{MIRROR['archive_bytes']}"
            if response.headers.get('Content-Range') != want or len(response.content) != end - start + 1:
                raise ValueError('Incomplete remote ZIP range')
            return response.content
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def get_group(group):
    result = []
    start = group[0].header_offset
    last = group[-1]
    end = last.header_offset + last.compress_size + 1024
    data = read_range(start, end)
    for entry in group:
        pos = entry.header_offset - start
        assert data[pos:pos + 4] == b'PK\x03\x04' and entry.compress_type == zipfile.ZIP_DEFLATED
        name_len, extra_len = struct.unpack_from('<HH', data, pos + 26)
        pos += 30
        assert data[pos:pos + name_len].decode() == entry.filename
        pos += name_len + extra_len
        wav = zlib.decompress(data[pos:pos + entry.compress_size], -15)
        assert len(wav) == entry.file_size and zlib.crc32(wav) == entry.CRC
        info = sf.info(io.BytesIO(wav))
        assert (info.samplerate, info.channels, info.subtype) == (16000, 1, 'PCM_16')
        name = entry.filename.removeprefix(PREFIX)
        dest = ROOT / 'data/arraydps' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            assert dest.read_bytes() == wav
        else:
            dest.write_bytes(wav)
        result.append(dict(path=name, bytes=len(wav), frames=info.frames, sha256=hashlib.sha256(wav).hexdigest(), crc32=f'{entry.CRC:08x}'))
    return result


def main():
    release = ROOT / 'docs/merl-create-speaker-mixtures.zip'
    if not release.is_file():
        response = requests.get(MERL, timeout=90)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest() == MERL_SHA
        release.write_bytes(response.content)
    assert hashlib.sha256(release.read_bytes()).hexdigest() == MERL_SHA
    all_paths = set()
    splits = {}
    with zipfile.ZipFile(release) as archive:
        for speakers in (2, 3):
            name = f'mix_{speakers}_spk_tt.txt'
            content = archive.read(name)
            rows = [line.split() for line in content.decode().splitlines()]
            assert len(rows) == 3000 and all(len(row) == 2 * speakers for row in rows)
            paths = {p for row in rows for p in row[::2]}
            assert all(Path(p).parts[0] == 'wsj0' and '..' not in Path(p).parts for p in paths)
            all_paths.update(paths)
            splits[name] = dict(mixtures=len(rows), distinct_originals=len(paths), sha256=hashlib.sha256(content).hexdigest())
    start = MIRROR['archive_bytes'] - (6 << 20)
    central = read_range(start, MIRROR['archive_bytes'] - 1)
    with zipfile.ZipFile(io.BytesIO(central)) as archive:
        entries = [archive.getinfo(PREFIX + p) for p in all_paths]
    for entry in entries:
        entry.header_offset += start
    groups = []
    for entry in sorted(entries, key=lambda e: e.header_offset):
        if not groups or entry.header_offset - groups[-1][0].header_offset > 6 << 20:
            groups.append([])
        groups[-1].append(entry)
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for group_rows in pool.map(get_group, groups):
            rows.extend(group_rows)
            print(len(rows), '/', len(entries), flush=True)
    assert len(rows) == len(all_paths)
    manifest = ROOT / 'data/arraydps/merl-originals.json'
    manifest.write_text(json.dumps(sorted(rows, key=lambda r: r['path']), indent=2) + '\n')
    evidence = dict(merl_url=MERL, merl_zip_sha256=MERL_SHA, lists=splits, mirror=MIRROR['archive_url'],
                    central_directory_range=[start, MIRROR['archive_bytes'] - 1], range_sha256=hashlib.sha256(central).hexdigest(),
                    verified_originals=len(rows), bytes=sum(row['bytes'] for row in rows),
                    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), sample_rate=16000, channels=1,
                    provenance='Public conversion into WAV of WSJ0. Individual distributor-published LDC PCM hashes unavailable.')
    (BASE / 'evidence/inputs/arraydps-merl-originals.json').write_text(json.dumps(evidence, indent=2) + '\n')


if __name__ == '__main__':
    main()
