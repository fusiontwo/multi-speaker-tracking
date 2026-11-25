"""Compare each official Edinburgh source WAV with the independently extracted AMI release."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import requests
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
records=json.loads((root/'data/ami/manifest.json').read_text())
def digest_pcm(p):
    h=hashlib.sha256()
    with sf.SoundFile(p) as audio:
        assert audio.samplerate==16000 and audio.channels==1
        for x in audio.blocks(blocksize=1<<17,dtype='int16'):
            h.update(x.astype('<i2',copy=False).tobytes())
    return h.hexdigest()
def get(entry):
    local=root/'data/ami'/entry['file']
    url=f"https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{entry['session']}/audio/{local.name}"
    h=hashlib.sha256()
    for n in range(3):
        try:
            with requests.get(url,stream=True,timeout=(15,75)) as resp,tempfile.TemporaryFile() as wave:
                resp.raise_for_status()
                h=hashlib.sha256()
                for block in resp.iter_content(1<<20):
                    h.update(block);wave.write(block)
                wave.seek(0)
                remote=digest_pcm(wave)
            break
        except (requests.RequestException,RuntimeError):
            if n==2:raise
    actual=digest_pcm(local)
    row=dict(session=entry['session'],channel=entry['channel'],url=url,official_wav_sha256=h.hexdigest(),
             official_pcm_sha256=remote,local_pcm_sha256=actual,match=remote==actual)
    print(row['session'],row['channel'],row['match'],flush=True)
    return row
with ThreadPoolExecutor(5) as workers: rows=list(workers.map(get,records))
dest=base/'evidence/inputs/ami-provider.json'
dest.write_text(json.dumps(rows,indent=2)+'\n')
assert all(r['match'] for r in rows)
