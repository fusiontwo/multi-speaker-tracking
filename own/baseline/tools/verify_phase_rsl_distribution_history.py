"""Trace alternative RSL2019 distributions and check the stereo member against an original array recording."""
import concurrent.futures
import hashlib
import json
import re
import struct
from pathlib import Path

import requests

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
evidence = base / 'evidence/inputs'
site = 'bidishasharma/bidishasharma.github.io'
document = 'RSL2019/index.html'


def fetch(url, **kwargs):
    response = requests.get(url, timeout=(6, 20), **kwargs)
    response.raise_for_status()
    return response


def revision(commit):
    sha = commit['sha']
    url = f'https://raw.githubusercontent.com/{site}/{sha}/{document}'
    page = fetch(url).content
    heading = re.search(rb'Link to Download the database:', page, re.IGNORECASE)
    region = page[heading.end():].split(b'</blockquote>', 1)[0] if heading else b''
    destinations = sorted({s.decode() for s in re.findall(rb'https?://[^\s"<>]+', region)})
    return dict(commit=sha, date=commit['commit']['committer']['date'], url=url,
                html_sha256=hashlib.sha256(page).hexdigest(), distribution=destinations)


def check_download(url):
    try:
        with requests.get(url, stream=True, timeout=(6, 12), headers={'Range': 'bytes=0-4095'}) as r:
            parts = []
            for chunk in r.iter_content(65536):
                parts.append(chunk)
                if len(parts) >= 32 or 'html' not in r.headers.get('Content-Type', '').lower():
                    break
            prefix = b''.join(parts)
            title = re.search(rb'<title[^>]*>(.*?)</title>', prefix, re.IGNORECASE | re.DOTALL)
            return dict(status=r.status_code, content_type=r.headers.get('Content-Type'),
                        title=title[1].decode(errors='replace').strip() if title else None,
                        content_range=r.headers.get('Content-Range'), inspected_bytes=len(prefix),
                        prefix_sha256=hashlib.sha256(prefix).hexdigest())
    except requests.RequestException as exc:
        return dict(error=type(exc).__name__)


def wave_chunks(path):
    with path.open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
        f.seek(0)
        magic, size, form = struct.unpack('<4sI4s', f.read(12))
        assert magic == b'RIFF' and form == b'WAVE' and size + 8 == path.stat().st_size
        chunks = []
        info = {}
        while f.tell() < size + 8:
            tag, length = struct.unpack('<4sI', f.read(8))
            chunks.append([tag.decode(), length])
            if tag == b'fmt ':
                fmt, channels, rate, byte_rate, block_align, bits = struct.unpack('<HHIIHH', f.read(16))
                assert byte_rate == rate * block_align and bits * channels == 8 * block_align
                f.seek(length - 16, 1)
            elif tag == b'LIST' and length <= 65536:
                data = f.read(length)
                if data[:4] == b'INFO':
                    pos = 4
                    while pos < length:
                        field, n = struct.unpack_from('<4sI', data, pos)
                        pos += 8
                        assert pos + n <= length
                        info[field.decode()] = data[pos:pos+n].rstrip(b'\x00').decode()
                        pos += n + n % 2
            else:
                f.seek(length, 1)
            f.seek(length % 2, 1)
        assert f.tell() == size + 8
    lengths = [n for k, n in chunks if k == 'data']
    assert len(lengths) == 1 and lengths[0] % block_align == 0
    return dict(sha256=sha, format=fmt, channels=channels, rate=rate, bits=bits,
                frames=lengths[0] // block_align, chunks=chunks, info=info)


def main():
    previous = json.loads((evidence/'phase-rsl-utterance-inventory.json').read_bytes())['stereo_member']
    name = 'phase-rsl-dev-fractional'
    outputs = [root/'outputs'/v/'unavailable-2ch.wav' for v in (name, name+'-independent')]
    stereo = wave_chunks(outputs[0])
    assert stereo == wave_chunks(outputs[1])
    for field in ('sha256','rate','channels'):
        assert stereo[field] == previous[field]
    assert stereo['frames'] == previous['samples']
    raw = root/'data/rsl2019-origin'
    manifest = json.loads((raw/'manifest.json').read_bytes())
    sample = sorted(manifest['files'], key=lambda item: item['member'])[0]
    control = wave_chunks(raw/Path(sample['member']).name)
    assert control['sha256'] == sample['sha256'] and control['channels'] == 6
    api = f'https://api.github.com/repos/{site}/commits'
    page = fetch(api, params={'path':document, 'per_page':100})
    assert 'next' not in page.links
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        history = list(pool.map(revision, page.json()))
    urls = sorted({u for row in history for u in row['distribution']})
    probes = {u:check_download(u) for u in urls if 'dropbox.com' in u or 'nus.edu.sg' in u}
    zenodo = 'https://zenodo.org/api/records/4925958'
    version_rows = fetch(zenodo+'/versions').json()['hits']
    current = fetch(zenodo).json()
    files = [{k:v[k] for k in ('key','size','checksum')} for v in current['files']]
    assert any(x['checksum'] == 'md5:'+manifest['archive_md5'] for x in files)
    hub = 'https://huggingface.co/api/datasets/labhamlet/rsl2019'
    releases = [r['id'] for r in fetch(hub+'/commits/main').json()]
    trees = {rev:[f['path'] for f in fetch(hub+'/tree/'+rev, params={'recursive':'true'}).json()] for rev in releases}
    report = dict(member=previous['name'], independent_locations=[str(p.relative_to(root)) for p in outputs],
                  stereo=stereo, original_array_control=dict(member=sample['member'], **control),
                  historical_pages=history, alternative_locations=probes, zenodo_api=zenodo,
                  versions=[r['id'] for r in version_rows['hits']], version_count=version_rows['total'],
                  files=files, candidate_mirror=hub, candidate_files=trees,
                  scope='The two copies contain the same two-channel RIFF with a consistent block alignment and '
                        'data length. Embedded title and software are metadata, not a four-channel recording. '
                        'An unavailable historical download cannot establish its past contents.')
    (evidence/'phase-rsl-distribution-history.json').write_text(json.dumps(report, indent=2)+'\n')
    print(len(history), urls, probes, stereo['info'], control['channels'])


if __name__ == '__main__':
    main()
