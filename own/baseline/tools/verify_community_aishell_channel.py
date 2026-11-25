"""Trace the published AISHELL benchmark name and verify channel selection against original multichannel PCM."""
import hashlib
import json
from pathlib import Path

import numpy as np
from pyannote.audio import Audio
from pyannote.core import Segment
import requests
import soundfile as sf
import yaml

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
repo = 'FrenchKrab/IS2023-powerset-diarization'
revision = '6e87578f24891d5b61e0dcd0e5ab4a085a65e251'
classic_repo = 'pyannote/hf-speaker-diarization-3.1'
classic_revision = '0c6d72ac70c2dca2b11b236f5ca3d54d0c133109'
name = 'AISHELL.SpeakerDiarization.Benchmark.test'
docs = root/'docs'


def original(repository, commit, file, destination):
    pointer = requests.get(f'https://api.github.com/repos/{repository}/contents/{file}',params={'ref':commit},timeout=30)
    pointer.raise_for_status()
    pointer = pointer.json()
    if not destination.is_file():
        response = requests.get(f'https://raw.githubusercontent.com/{repository}/{commit}/{file}',timeout=30)
        response.raise_for_status()
        destination.write_bytes(response.content)
    raw = destination.read_bytes()
    assert len(raw)==pointer['size'] and hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==pointer['sha']
    return raw.decode(), hashlib.sha256(raw).hexdigest()


author,author_sha=original(repo,revision,'README.md',docs/'pyannote-powerset-readme.md')
single=[l for l in author.splitlines() if 'AISHELL-4 (*channel 1*)' in l]
assert len(single)==2 and all(name+'.eval' in l for l in single)
mixed_path='eval/powerset/pretrained/AISHELL.SpeakerDiarization.MixBenchmark.test.eval'
_,mix_sha=original(repo,revision,mixed_path,docs/'pyannote-powerset-AISHELLMix.eval')
classic,classic_sha=original(classic_repo,classic_revision,'README.md',docs/'pyannote-classic-aishell-readme.md')
legacy_row=next(l for l in classic.splitlines() if '[AISHELL-4]' in l)
assert name+'.eval' in legacy_row and '12.2' in legacy_row
model_card=root/'models/community/README.md'
current_row=next(l for l in model_card.read_text().splitlines() if '[AISHELL-4]' in l)
assert current_row.split('|')[2].strip()=='12.2' and current_row.split('|')[3].strip()=='11.7'
pilot=root/'outputs/community-aishell-channel1-native-pilot/protocol/database.yml'
registry=yaml.safe_load(pilot.read_text())
assert registry['Protocols']['Evalaishell4']['SpeakerDiarization']['Benchmark']['test']['channel']==0
from pyannote.database import registry as database, FileFinder
database.load_database(pilot)
example,=list(database.get_protocol('Evalaishell4.SpeakerDiarization.Benchmark',preprocessors={'audio':FileFinder()}).test())
assert example['channel']==0 and Path(example['audio']).resolve().stem==example['uri']
decode=Audio(sample_rate=16000,mono='downmix')
roster={}
for row in json.loads((base/'locks/aishell4.json').read_text())['files']:
    if not row['rfilename'].endswith('.flac'):
        continue
    path=root/'data/aishell4'/row['rfilename']
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==row['lfs']['sha256']
    excerpts=[]
    with sf.SoundFile(path) as f:
        assert f.channels==8 and f.samplerate==16000 and f.subtype=='PCM_16'
        for frame in (0,f.frames//2,f.frames-16000):
            f.seek(frame)
            raw=f.read(16000,dtype='float32',always_2d=True)
            selected,rate=decode.crop({'audio':str(path),'channel':0},Segment(frame/16000,(frame+16000)/16000))
            actual=selected.squeeze(0).cpu().numpy()
            assert rate==16000 and np.array_equal(actual,raw[:,0])
            excerpts.append(dict(frame=frame,pcm_float_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                                 differs_from_downmix=int(np.count_nonzero(actual!=raw.mean(axis=1)))))
    roster[path.stem]=dict(original_sha256=row['lfs']['sha256'],excerpts=excerpts)
assert len(roster)==20 and example['uri'] in roster
report=dict(author_repository=repo,author_revision=revision,author_readme_sha256=author_sha,
            channel_one_protocol=name,separate_mix_protocol_sha256=mix_sha,legacy_revision=classic_revision,
            legacy_readme_sha256=classic_sha,community_card_sha256=hashlib.sha256(model_card.read_bytes()).hexdigest(),
            inference='The Community-1 card compares against the 12.2 legacy result under the same dataset name.',
            pilot_registry_sha256=hashlib.sha256(pilot.read_bytes()).hexdigest(),pilot_uri=example['uri'],rows=roster)
(base/'evidence/inputs/community-aishell-channel.json').write_text(json.dumps(report,indent=2)+'\n')
print(len(roster),'files;',sum(len(v['excerpts']) for v in roster.values()),'excerpts bit-identical to microphone 1.')
