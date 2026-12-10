"""Verify the first successful original-audio SGLang request and compare its text to Transformers."""
from pathlib import Path
import json
import re

from moss_serving_runtime import artifacts as root, base, digest as sha


def read(path):
    return json.loads(path.read_bytes())


def main():
    evidence=base/'evidence/inputs'
    control=evidence/'moss-movies-prefix-current.json'
    hf=read(control)
    folders=[root/'outputs'/('moss-native-serving-prefix-'+suffix) for suffix in ('first','cutlass','compiled')]
    commands=[read(d/'command.json') for d in folders]
    keys=('source_revision','checkpoint_revision','checkpoint_sha256','source_audio','audio_sha256','form','hf_control_sha256')
    assert all(all(cmd[k]==commands[0][k] for k in keys) for cmd in commands)
    for folder,cmd in zip(folders,commands,strict=True):
        assert sha(folder/'packages.json')==cmd['packages_sha256'] and sha(control)==cmd['hf_control_sha256']
    assert commands[-1]['checkpoint_revision']==hf['checkpoint'] and sha(Path(commands[-1]['source_audio']))==hf['audio_sha256']
    assert commands[-1]['cutlass_lock_sha256']==commands[1]['cutlass_lock_sha256']==sha(base/'locks/moss-native-cutlass.json')
    assert commands[-1]['ninja_lock_sha256']==sha(base/'locks/moss-native-ninja.json')
    before,middle,after=[(d/'server.log').read_text() for d in folders]
    assert "No module named 'cutlass'" in before
    assert "'ninja'" in read(folders[1]/'response.json')['detail'] and '500 Internal Server Error' in middle
    assert 'POST /v1/audio/transcriptions HTTP/1.1" 200 OK' in after
    prefills=re.findall(r'Prefill batch, #new-seq: 1, #new-token: (\d+), #cached-token: (\d+)',after)
    assert prefills==[(str(hf['prompt_len']),'0')]
    response=read(folders[2]/'response.json')
    result=read(folders[2]/'completed.json')
    assert sha(folders[2]/'response.json')==result['response_sha256'] and result['identical_text']
    assert response['text']==hf['text'] and len(hf['text'])==result['common_prefix_characters']
    assert int(commands[-1]['form']['max_new_tokens'])==hf['generated_tokens']==96
    report=dict(sample=hf['sample'],source_audio_sha256=hf['audio_sha256'],checkpoint=hf['checkpoint'],
                source_revision=commands[-1]['source_revision'],prompt_tokens=hf['prompt_len'],
                cached_prompt_tokens=0,max_new_tokens=96,matching_unicode_characters=len(response['text']),
                transformers_control_sha256=sha(control),request_seconds=result['request_seconds'],
                scope='Matched bounded text. The HTTP API supplies decoded text, without a token-level receipt.',
                attempts=[dict(folder=d.name,command_sha256=sha(d/'command.json'),log_sha256=sha(d/'server.log'),
                               response_sha256=sha(d/'response.json') if (d/'response.json').exists() else None) for d in folders])
    destination=evidence/'moss-native-movies-response.json'
    pending=destination.with_suffix('.pending')
    pending.write_text(json.dumps(report,indent=2)+'\n')
    pending.replace(destination)
    print(report['sample'],report['prompt_tokens'],report['matching_unicode_characters'])


if __name__=='__main__':
    main()
