"""Compare a bounded, original-audio SGLang-Omni transcription with a saved HF prefix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import requests


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
inputs = base / 'evidence/inputs'
sys.path.insert(0,str(base/'tools'))
from moss_serving_runtime import cutlass_lock, ninja_lock, serving_environment


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(runtime, destination, cutlass=False, ninja=False):
    proof = read(inputs / 'moss-movies-prefix-current.json')
    source = read(inputs / 'moss-serving-ci-sources.json')
    checkout = root / 'src' / ('sglang-omni-' + source['revision'][:12])
    audio = root / 'data/moss-movies/validation' / proof['sample']
    prompt = read(base / 'locks/moss-paper-prompts.json')['prompts']['movies']
    assert sha(audio) == proof['audio_sha256']
    assert hashlib.sha256(prompt.encode()).hexdigest() == proof['prompt_sha256']
    for name, digest in source['implementation'].items():
        assert sha(checkout / name) == digest
    checkpoint = root / 'models/moss/model-00000-of-00001.safetensors'
    weights = read(base / 'locks/hub.json')['moss']
    assert sha(checkpoint) == weights['files'][checkpoint.name]['sha256']
    environment = serving_environment(runtime, with_cutlass=cutlass, with_ninja=ninja)
    if ninja:
        # Limit concurrent compiler memory on the shared evaluation machine.
        environment['MAX_JOBS']='1'
    env_python = runtime / 'venv/bin/python'
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'packages.json').write_bytes(subprocess.check_output(
        [env_python, '-c', 'import importlib.metadata as m,json; print(json.dumps(sorted(set((d.metadata["Name"],d.version,str(d._path)) for d in m.distributions() if d.metadata["Name"]))))'],
        env=environment))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    endpoint = f'http://127.0.0.1:{port}'
    command = [str(runtime / 'venv/bin/sgl-omni'), 'serve', '--model-path', str(checkpoint.parent),
               '--host', '127.0.0.1', '--port', str(port), '--asr.engine.max_running_requests', '1',
               '--asr.engine.cuda_graph_max_bs', '1', '--asr.engine.enable_torch_compile', 'false',
               '--asr.engine.disable_cuda_graph', 'true', '--asr.factory.context_length', '4096',
               '--asr.factory.encoder_cache_size_bytes', '0', '--asr.factory.encoder_max_batch_size', '1',
               '--mem-fraction-static', '0.65', '--skip-server-warmup']
    # This is a one-request diagnostic. The 4096 context holds the complete prompt plus the 96-token control.
    form = dict(model=checkpoint.parent.name, prompt=prompt, temperature='0', max_new_tokens='96', response_format='json')
    provenance = dict(command=command, source_revision=source['revision'], python=str(env_python), packages_sha256=sha(destination/'packages.json'),
                      checkpoint_revision=weights['revision'],checkpoint_sha256=weights['files'][checkpoint.name]['sha256'],
                      source_audio=str(audio), audio_sha256=sha(audio),form=form, hf_control_sha256=sha(inputs/'moss-movies-prefix-current.json'))
    if cutlass:
        provenance['cutlass_lock_sha256']=sha(cutlass_lock)
    if ninja:
        provenance['ninja_lock_sha256']=sha(ninja_lock)
        provenance['max_build_jobs']=int(environment['MAX_JOBS'])
    (destination/'command.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+'\n')
    started = time.monotonic()
    with (destination/'server.log').open('wb') as log, requests.Session() as client:
        client.trust_env = False
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment, start_new_session=True)
        try:
            while time.monotonic()-started < 900:
                if server.poll() is not None:
                    raise RuntimeError(f'Serving process exited with {server.returncode}. See {log.name}')
                try:
                    response = client.get(endpoint+'/health', timeout=2)
                    if response.ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError('Local one-request serving startup exceeded 900 seconds.')
            ready = time.monotonic()
            with audio.open('rb') as file:
                answer = client.post(endpoint+'/v1/audio/transcriptions', data=form,
                                     files={'file':(audio.name,file,'audio/flac')}, timeout=(5,600))
            (destination/'response.json').write_bytes(answer.content)
            answer.raise_for_status()
            content = answer.json()
            text = content['text']
            common = os.path.commonprefix([proof['text'],text])
            result = dict(ready_seconds=ready-started,request_seconds=time.monotonic()-ready,response_sha256=sha(destination/'response.json'),
                          hf_characters=len(proof['text']), serving_characters=len(text),common_prefix_characters=len(common),
                          identical_text=text==proof['text'], usage=content.get('usage'))
            (destination/'completed.json').write_text(json.dumps(result, indent=2)+'\n')
            print(result, flush=True)
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--cutlass',action='store_true')
    parser.add_argument('--ninja',action='store_true')
    args = parser.parse_args()
    run(args.runtime.resolve(), args.destination.resolve(), args.cutlass, args.ninja)
