"""Re-extract microphone one from the original AliMeeting archive and verify existing mono inputs."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import wave

import numpy as np
from verify_alimeeting import CRC, Ranges, SHA256, URL, pcm_hash


class HashReader:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        block = self.source.read(size)
        self.digest.update(block)
        return block


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
folder = root/'data/alimeeting'
manifest = json.loads((folder/'manifest.json').read_text())
expected = {r['member']:r for r in manifest['files'] if r['channels']==8}
assert manifest['archive_sha256']==SHA256 and len(expected)==20
ranges = Ranges()
verified = {}
with io.BufferedReader(ranges,1<<20) as stream:
    with tarfile.open(fileobj=stream,mode='r|gz') as archive:
        for member in archive:
            if member.name not in expected:
                continue
            row = expected[member.name]
            reader = HashReader(archive.extractfile(member))
            full, selected = hashlib.sha256(), hashlib.sha256()
            frames = 0
            with wave.open(reader, 'rb') as audio:
                assert (audio.getnchannels(),audio.getsampwidth(),audio.getframerate())==(8,2,16000)
                while block := audio.readframes(65536):
                    matrix = np.frombuffer(block,dtype='<i2').reshape(-1,8)
                    frames += len(matrix)
                    full.update(block)
                    selected.update(matrix[:,0].tobytes())
            while reader.read(1<<20):
                pass
            assert reader.digest.hexdigest()==row['original_wav_sha256'] and full.hexdigest()==row['pcm_sha256']
            mono = pcm_hash(folder/row['file'])
            assert mono==dict(pcm_sha256=selected.hexdigest(), frames=frames, channels=1) and frames==row['frames']
            assert row['file'] not in verified
            verified[row['file']] = dict(member=member.name,frames=frames,original_wav_sha256=reader.digest.hexdigest(),
                                         multichannel_pcm_sha256=full.hexdigest(),selected_pcm_sha256=selected.hexdigest())
            print(len(verified), row['file'], selected.hexdigest(),flush=True)
    while stream.read(1<<20):
        pass
assert ranges.crc==CRC and ranges.sha.hexdigest()==SHA256 and len(verified)==20
report = dict(url=URL,archive_sha256=SHA256,crc64_ecma=CRC,channel=0,files=verified)
(base/'evidence/inputs/alimeeting-microphone1.json').write_text(json.dumps(report,indent=2)+'\n')
