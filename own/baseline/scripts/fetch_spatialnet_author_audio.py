"""Acquire each playable WAV linked from the SpatialNet authors' published demonstration."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.parse import urlparse

import soundfile as sf

from evaluation.io import digest

INDEX=Path('docs/sources/asset_search/publisher_access/index.json')
OUT=Path('data_external/spatialnet_author_audio')


def get(url):
    name=Path(urlparse(url).path).name
    path=OUT/name
    if not path.exists():
        tmp=path.with_suffix('.partial')
        command=['curl','-fsSL','--retry','2','--max-time','50','--referer','https://audio.westlake.edu.cn/Research/SpatialNet.htm','-o',str(tmp),url]
        subprocess.run(command,check=True)
        with sf.SoundFile(tmp) as w:
            if w.format!='WAV' or len(w)<1600:raise ValueError('Invalid publisher audio '+name)
        tmp.replace(path)
    info=sf.info(path)
    if info.format!='WAV' or not info.frames:raise ValueError('Unexpected public example format')
    return dict(url=url,path=str(path),bytes=path.stat().st_size,sha256=digest(path),
                channels=info.channels,frames=info.frames,sample_rate=info.samplerate,subtype=info.subtype)


def main():
    OUT.mkdir(exist_ok=True)
    page=json.loads(INDEX.read_text())['pages']['spatialnet_live']
    if page['status']!=200 or digest(page['path'])!=page['sha256']:raise ValueError('Unverified publisher page')
    waves=page['wave_links']
    if len(waves)!=110 or len(set(waves))!=110:raise ValueError('Publisher catalog changed')
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(get,waves))
    inventory=dict(official_page=page['url'],html_sha256=page['sha256'],assets=rows,total_bytes=sum(r['bytes'] for r in rows))
    (OUT/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print(len(rows),inventory['total_bytes'],flush=True)


if __name__=='__main__':main()
