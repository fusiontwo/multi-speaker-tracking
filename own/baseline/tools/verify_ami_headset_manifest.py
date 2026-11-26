"""Compare both AMI splits with the headset WAV checksums in the pinned 171-meeting mirror."""
import hashlib
import json
from pathlib import Path
import requests

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
repository = 'ggfox00000/dia-AMICorpus-all'
revision = 'a249db53de253a3a0a864c93a51d613159dfec7c'
api = f'https://huggingface.co/api/datasets/{repository}/tree/{revision}/amicorpus'
manifest = f'https://huggingface.co/datasets/{repository}/resolve/{revision}/amiBuild-151237-Tue-Apr-21-2026.manifest.txt'


def main():
    listing = requests.get(api, params={'recursive':'true','limit':1000}, timeout=40)
    listing.raise_for_status()
    assert 'next' not in listing.links
    assets = {r['path']:r for r in listing.json() if r['path'].endswith('.Mix-Headset.wav')}
    chooser = requests.get(manifest, timeout=40)
    chooser.raise_for_status()
    prefix = 'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror//'
    urls = {line.strip().removeprefix(prefix):line.strip() for line in chooser.text.splitlines()
            if line.strip().startswith(prefix) and line.strip().endswith('.Mix-Headset.wav')}
    assert len(assets) == 171 and assets.keys() == urls.keys()
    records = []
    for split,dirname,expected in [('dev','ami-dev',18),('test','ami',16)]:
        directory = root/'data'/dirname
        members = [r for r in json.loads((directory/'manifest.json').read_bytes()) if r['channel']=='ihm']
        assert len(members) == len({r['session'] for r in members}) == expected
        for entry in sorted(members, key=lambda r:r['session']):
            path = directory/entry['file']
            uid = entry['session']
            key = f'amicorpus/{uid}/audio/{uid}.Mix-Headset.wav'
            member = assets[key]
            assert path.stat().st_size == member['size'] == member['lfs']['size']
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream,'sha256').hexdigest()
            assert digest == entry['sha256'] == member['lfs']['oid']
            records.append(dict(split=split, meeting=uid, original_url=urls[key], mirror_path=key,
                                bytes=member['size'], local_wav_sha256=digest, mirror_lfs_sha256=member['lfs']['oid']))
    assert len({r['meeting'] for r in records}) == 34
    result = dict(mirror=repository, revision=revision, tree_url=listing.url, manifest_url=manifest,
                  manifest_sha256=hashlib.sha256(chooser.content).hexdigest(), listed_wavs=len(assets),
                  verified_bytes=sum(r['bytes'] for r in records), recordings=records)
    dest = base/'evidence/inputs/ami-ihm-34-mirror.json'
    temp = dest.with_suffix('.pending')
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(dest)
    print(len(records), result['verified_bytes'])


if __name__ == '__main__':
    main()
