"""Compare native file decoding and verified microphone-one PCM through the complete benchmark."""
import hashlib
import json
from pathlib import Path

import soundfile as sf
import yaml


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
pilot_info = read(base/'evidence/inputs/community-aishell-channel-pilot.json')
uid = pilot_info['uri']
files = {}
for key,run in [('original','community-aishell-channel1-native-pilot'),('seekable','community-aishell-channel1-wav-pilot')]:
    folder=root/'outputs'/run
    cfg=read(folder/'protocol.json')
    source,=read(folder/'recordings.json')
    assert cfg['pilot'] and cfg['device']=='cpu' and source['uri']==uid and source['input_sha256']==pilot_info['source_sha256']
    assert cfg['source_commit']==pilot_info['native']['source_commit'] and cfg['uem_sha256']==pilot_info['uem_sha256']
    assert source['reference_sha256']==pilot_info['reference_sha256']
    registry=folder/'protocol/database.yml'
    assert cfg['registry_sha256']==digest(registry)
    section=yaml.safe_load(registry.read_text())['Protocols']['Evalaishell4']['SpeakerDiarization']['Benchmark']['test']
    assert section['channel']==0
    score=read(folder/'score.json')
    report=folder/score['official_csv']
    assert score['in_memory'] and score['scorer']=='DiarizationErrorRate' and digest(report)==score['csv_sha256']
    rttm=folder/source['observation_file']
    assert digest(rttm)==source['output_sha256']
    output=rttm.parent.parent/'json'/(uid+'.json')
    files[key]=dict(DER_percent=score['DER_percent'],csv_sha256=digest(report),rttm_sha256=digest(rttm),
                    json_sha256=digest(output),source_commit=cfg['source_commit'],python=cfg['python'])
    if key=='seekable':
        assert cfg['seekable_microphone1'] and source['audio_channel']==0
        selected=source['seekable_microphone1']
        pcm=hashlib.sha256()
        original=Path(source['source'])
        assert digest(original)==source['input_sha256']
        with sf.SoundFile(original) as audio:
            assert audio.subtype=='PCM_16' and audio.channels==8 and audio.frames==selected['frames']
            for block in audio.blocks(blocksize=65536,dtype='int16',always_2d=True):
                pcm.update(block[:,0].astype('<i2',copy=False).tobytes())
        assert pcm.hexdigest()==selected['pcm_sha256']
result=dict(uri=uid,raw_input_sha256=pilot_info['source_sha256'],seekable_input=selected,outputs=files,
            identical={k:files['original'][k]==files['seekable'][k] for k in ('DER_percent','csv_sha256','rttm_sha256','json_sha256')})
(base/'evidence/inputs/community-aishell-microphone1-encodings.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['identical'],flush=True)
