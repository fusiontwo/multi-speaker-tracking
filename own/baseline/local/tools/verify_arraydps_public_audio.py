"""Inspect original WAV containers in two published SMS-WSJ test demonstrations."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path, PurePosixPath
import posixpath
from urllib.parse import urljoin
import wave

import requests


class Media(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ('src', 'href') and value and value.endswith('.wav'):
                self.paths.add(value)


revision = '0bb1f86ef82ae6fd271ab5460cb84c025c8e186e'
base_url = f'https://raw.githubusercontent.com/zqwang7/zqwang7.github.io/{revision}/'
pages = ['demos/SMSWSJ_demo/taslp20_SMSWSJ_demo.html', 'demos/UNSSOR-demo/UNSSOR_SMSWSJ_demo.html']
sources = {}
members = []
for page in pages:
    response = requests.get(urljoin(base_url, page), timeout=40)
    response.raise_for_status()
    media = Media()
    media.feed(response.text)
    roster = []
    for link in sorted(media.paths):
        p = PurePosixPath(posixpath.normpath(posixpath.join(posixpath.dirname(page), link)))
        if p.parent.name in ('Mixture', 'DirectSound', 'Clean_Speaker_Images'):
            roster.append(str(p))
            members.append((page, p))
    sources[page] = dict(sha256=hashlib.sha256(response.content).hexdigest(),
                         files=len(roster), roles=dict(Counter(PurePosixPath(p).parent.name for p in roster)))
    assert sources[page]['roles']['Mixture'] == 10 and len(roster) == 30


def inspect(item):
    page, p = item
    response = requests.get(urljoin(base_url, str(p)), timeout=60)
    response.raise_for_status()
    content = response.content
    with wave.open(io.BytesIO(content)) as audio:
        return dict(page=page, file=str(p), role=p.parent.name, channels=audio.getnchannels(),
                    rate=audio.getframerate(), frames=audio.getnframes(), sample_width=audio.getsampwidth(),
                    bytes=len(content), sha256=hashlib.sha256(content).hexdigest())


with ThreadPoolExecutor(max_workers=4) as pool:
    rows = list(pool.map(inspect, members))
report = dict(repository='zqwang7/zqwang7.github.io', revision=revision, pages=sources, files=rows,
              channels=dict(Counter(row['channels'] for row in rows)))
dest = Path(__file__).resolve().parents[1] / 'evidence/inputs/arraydps-other-demos.json'
dest.write_text(json.dumps(report, indent=2) + '\n')
print(len(rows), report['channels'])
