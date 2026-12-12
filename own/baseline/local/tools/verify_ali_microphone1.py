"""Verify AliMeeting microphone one and optionally the eight-channel mean used by MOSS."""
import argparse
from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
import tarfile
import wave

import numpy as np
import soundfile as sf
from verify_alimeeting import CRC, Ranges, SHA256, URL, pcm_hash


class HashReader:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        block = self.source.read(size)
        self.digest.update(block)
        return block


def publish(path, value):
    if path.exists() and json.loads(path.read_bytes()) == value:
        return
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2) + '\n')
    pending.replace(path)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--with-moss-mean', action='store_true')
parser.add_argument('--verified-members-only', action='store_true',
                    help='Stop after matching all 20 far-field WAV bytes to the existing full-archive audit.')
args = parser.parse_args()
if args.verified_members_only and not args.with_moss_mean:
    parser.error('--verified-members-only requires --with-moss-mean')
base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
folder = root/'data/alimeeting'
manifest = json.loads((folder/'manifest.json').read_text())
expected = {r['member']:r for r in manifest['files'] if r['channels']==8}
assert manifest['archive_sha256']==SHA256 and len(expected)==20
ranges = Ranges()
verified = {}
means = {}
prior_path = base/'evidence/inputs/alimeeting-microphone1.json'
if args.verified_members_only:
    prior = json.loads(prior_path.read_bytes())
    assert prior['url']==URL and prior['archive_sha256']==SHA256 and prior['crc64_ecma']==CRC
    assert set(prior['files'])=={r['file'] for r in expected.values()}
    assert all(prior['files'][r['file']]['original_wav_sha256']==r['original_wav_sha256'] for r in expected.values())
if args.with_moss_mean:
    metadata = folder/'moss-far-mean.jsonl'
    mean_inputs = {item['file_name']: item for line in metadata.read_text().splitlines() if (item := json.loads(line))}
    assert set(mean_inputs) == {Path(row['file']).name for row in expected.values()}
with io.BufferedReader(ranges,1<<20) as stream:
    with tarfile.open(fileobj=stream,mode='r|gz') as archive:
        for member in archive:
            if member.name not in expected:
                continue
            row = expected[member.name]
            reader = HashReader(archive.extractfile(member))
            full, selected = hashlib.sha256(), hashlib.sha256()
            frames = 0
            name = Path(row['file']).name
            local = folder/'far_mean'/name
            if args.with_moss_mean:
                with local.open('rb') as handle:
                    assert hashlib.file_digest(handle,'sha256').hexdigest()==mean_inputs[name]['sha256']
                mean_digest = hashlib.sha256()
            with wave.open(reader, 'rb') as audio, (sf.SoundFile(local) if args.with_moss_mean else nullcontext()) as mean:
                assert (audio.getnchannels(),audio.getsampwidth(),audio.getframerate())==(8,2,16000)
                if mean is not None:
                    assert (mean.channels,mean.samplerate,mean.subtype,len(mean)) == (1,16000,'PCM_24',row['frames'])
                while block := audio.readframes(65536):
                    matrix = np.frombuffer(block,dtype='<i2').reshape(-1,8)
                    frames += len(matrix)
                    full.update(block)
                    selected.update(matrix[:,0].tobytes())
                    if mean is not None:
                        # libsndfile returns left-justified signed PCM. The mean of eight int16 values
                        # therefore has the exact int32 representation sum * (2**16 / 8).
                        exact = matrix.sum(axis=1,dtype=np.int32) * 8192
                        actual = mean.read(len(matrix),dtype='int32')
                        differences = np.flatnonzero(actual != exact)
                        if differences.size:
                            i = int(differences[0])
                            raise ValueError(f'{name} frame {frames-len(matrix)+i}: expected {exact[i]}, read {actual[i]}')
                        mean_digest.update(exact.astype('<i4',copy=False).tobytes())
            while reader.read(1<<20):
                pass
            assert reader.digest.hexdigest()==row['original_wav_sha256'] and full.hexdigest()==row['pcm_sha256']
            mono = pcm_hash(folder/row['file'])
            assert mono==dict(pcm_sha256=selected.hexdigest(), frames=frames, channels=1) and frames==row['frames']
            assert row['file'] not in verified
            verified[row['file']] = dict(member=member.name,frames=frames,original_wav_sha256=reader.digest.hexdigest(),
                                         multichannel_pcm_sha256=full.hexdigest(),selected_pcm_sha256=selected.hexdigest())
            if args.with_moss_mean:
                assert mean_inputs[name]['frames']==frames
                means[name] = dict(frames=frames,member=member.name,original_wav_sha256=reader.digest.hexdigest(),
                                   mean_flac_sha256=mean_inputs[name]['sha256'],exact_mean_i32le_sha256=mean_digest.hexdigest())
                if args.verified_members_only:
                    assert verified[row['file']]==prior['files'][row['file']]
                    checkpoint = root/'staging/moss-alimeeting-mean-members'
                    checkpoint.mkdir(exist_ok=True)
                    item = checkpoint/(Path(name).stem+'.json')
                    if item.exists():
                        assert json.loads(item.read_bytes())==means[name]
                    else:
                        publish(item,means[name])
            print(len(verified), row['file'], selected.hexdigest(),flush=True)
            if args.verified_members_only and len(verified)==len(expected):
                break
    if not args.verified_members_only:
        while stream.read(1<<20):
            pass
assert len(verified)==20
report = dict(url=URL,archive_sha256=SHA256,crc64_ecma=CRC,channel=0,files=verified)
if args.verified_members_only:
    assert report==prior
else:
    assert ranges.crc==CRC and ranges.sha.hexdigest()==SHA256
    publish(prior_path, report)
if args.with_moss_mean:
    assert len(means)==20
    report = dict(url=URL,archive_sha256=SHA256,crc64_ecma=CRC,metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
                  frames=sum(r['frames'] for r in means.values()),channels_per_frame=8,different_samples=0,files=means)
    if args.verified_members_only:
        report['archive_verification']='Member WAV SHA-256 matched the previous full-archive SHA-256 and CRC64 audit'
        report['full_archive_receipt_sha256']=hashlib.sha256(prior_path.read_bytes()).hexdigest()
    publish(base/'evidence/inputs/moss-alimeeting-channel-mean.json', report)
