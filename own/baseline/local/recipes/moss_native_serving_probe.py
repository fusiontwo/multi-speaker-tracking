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


def compare_ci_requests(client, endpoint, audio, form, destination):
    """Change the budget field and then the prompt following the published collaborator CI request."""
    ci = read(inputs/'moss-serving-comparison.json')
    cohort = ci['cohorts']['movies']
    assert cohort['ci_requested_max_new_tokens'] is None and cohort['ci_default_instruction']=='timestamps'
    assert cohort['raw_instruction']=='movies' and ci['ci_default_temperature']==float(form['temperature'])
    normal = audio.with_name('val_000001.flac')
    rows = []
    for wave in (audio,normal):
        baseline = root/'outputs/moss-movies-paper'/(wave.stem+'.json')
        prior = read(baseline)
        assert sha(wave)==prior['input_sha256'] and prior['generation']['max_new_tokens']==5120
        if wave==normal:
            second = read(root/'outputs/moss-movies-independent'/baseline.name)
            assert second['input_sha256']==sha(wave) and prior['raw_text']==second['raw_text']
            assert second['generation']['generated_tokens']<ci['ci_unset_short_request_floor_tokens']
        # The capped clip already has a complete native explicit-budget response.
        instructions = ('paper','ci_default') if wave==audio else ('paper_5120','paper','ci_default')
        for instruction in instructions:
            request = dict(form)
            if instruction!='paper_5120':
                del request['max_new_tokens']
            if instruction=='ci_default':
                del request['prompt']
            started = time.monotonic()
            with wave.open('rb') as stream:
                reply = client.post(endpoint+'/v1/audio/transcriptions', data=request,
                                    files={'file':(wave.name,stream,'audio/flac')}, timeout=(5,600))
            path = destination/(wave.stem+'-'+instruction+'.json')
            path.write_bytes(reply.content)
            reply.raise_for_status()
            decoded = reply.json()['text']
            rows.append(dict(wave=wave.name, audio_sha256=sha(wave), instruction=instruction, form=request,
                             request_seconds=time.monotonic()-started, response_file=path.name, response_sha256=sha(path),
                             hf_control_sha256=sha(baseline), common_hf_characters=len(os.path.commonprefix([prior['raw_text'],decoded])),
                             serving_characters=len(decoded), hf_characters=len(prior['raw_text'])))
            (destination/'requests.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    return dict(complete_requests=len(rows),requests_sha256=sha(destination/'requests.json'))


def run(runtime, destination, cutlass=False, ninja=False, full_movie=False, ci_controls=False, podcast=False,
        reuse_movie_memory=False):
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
    expected=proof['text']
    max_tokens=proof['generated_tokens']
    context_length=4096
    movie_control={}
    if full_movie or ci_controls:
        prefix=root/'outputs/moss-native-serving-prefix-compiled'
        success=read(prefix/'completed.json')
        assert success['identical_text'] and sha(prefix/'response.json')==success['response_sha256']
        assert read(prefix/'response.json')['text']==expected
        baseline=root/'outputs/moss-movies-paper'/(audio.stem+'.json')
        prediction=read(baseline)
        assert sha(baseline)==proof['original_prediction_sha256'] and prediction['input_sha256']==proof['audio_sha256']
        assert prediction['generation']['prompt_sha256']==proof['prompt_sha256'] and prediction['generation']['do_sample'] is False
        expected=prediction['raw_text']
        max_tokens=prediction['generation']['max_new_tokens']
        context_length=8192
        assert max_tokens==5120 and max_tokens+proof['prompt_len']<context_length
        movie_control=dict(prefix_receipt_sha256=sha(prefix/'completed.json'),full_raw_control_sha256=sha(baseline))
    if ci_controls:
        parent = root/'outputs/moss-native-serving-full-movie'
        success = read(parent/'completed.json')
        assert sha(parent/'response.json')==success['response_sha256'] and success['identical_text']
        assert read(parent/'response.json')['text']==expected
        movie_control.update(full_native_control_sha256=sha(parent/'completed.json'),request_controls='budget then prompt')
    if podcast:
        comparison=inputs/'moss-podcast-terminal-paired-episodes.json'
        early,=[r for r in read(comparison)['rows'] if r['file']=='audio/val_000011.wav']
        frontend=inputs/'moss-podcast-native-request-full.json'
        aligned=read(frontend)['rows'][early['file']]
        audio=root/'data/moss-google/validation'/early['file']
        hf=root/'outputs/moss-google'/(audio.stem+'.json')
        assert sha(audio)==aligned['audio_sha256']==early['input_sha256'] and sha(hf)==early['run_output_sha256'][0]
        assert aligned['identical_features'] and aligned['identical_prompt_ids'] and early['model_argmax_is_eos']
        ci=read(inputs/'moss-serving-comparison.json')['cohorts']['google']
        max_tokens=ci['ci_requested_max_new_tokens']
        context_length=read(frontend)['context']
        assert max_tokens==aligned['requested_output_tokens']==65536 and context_length==131072
        assert ci['ci_default_instruction']=='timestamps' and read(hf)['generation']['prompt']=='timestamps'
        expected=read(hf)['raw_text']
        movie_control=dict(hf_control_sha256=sha(comparison),full_raw_control_sha256=sha(hf),
                           frontend_sha256=sha(frontend),hf_input_tokens=aligned['hf_ids'],
                           diagnostic='Single complete GoogleTime WAV. Record any capacity restriction in server.log.')
    if reuse_movie_memory:
        assert podcast
        initial = root/'outputs/moss-native-serving-podcast11'
        assert 'CUDA out of memory' in read(initial/'response.json')['detail']
        assert 'MOSS-TD audio encode failed' in (initial/'server.log').read_text()
        initial_cmd = read(initial/'command.json')
        assert initial_cmd['audio_sha256'] == sha(audio)
        movie_control['previous_oom_log_sha256'] = sha(initial/'server.log')
        movie_control['memory_control_source'] = sha(root/'outputs/moss-native-serving-full-movie/command.json')
    environment = serving_environment(runtime, with_cutlass=cutlass, with_ninja=ninja)
    if ninja:
        # Limit concurrent compiler memory on the shared evaluation machine.
        environment['MAX_JOBS']='1'
    env_python = runtime / 'venv/bin/python'
    destination.mkdir(parents=True, exist_ok=False)
    if reuse_movie_memory:
        observer = base/'recipes/moss_serving_observer'
        verified = read(inputs/'moss-podcast-server-memory-control.json')
        assert verified['unchanged_movie_adapter_payload'] and verified['observer_sha256']==sha(observer/'sitecustomize.py')
        observations = destination/'observations'
        observations.mkdir()
        environment['PYTHONPATH'] = str(observer)+os.pathsep+environment['PYTHONPATH']
        environment['MOSS_SERVING_OBSERVATIONS'] = str(observations)
        movie_control['observer_sha256'] = verified['observer_sha256']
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
               '--asr.engine.disable_cuda_graph', 'true', '--asr.factory.context_length', str(context_length),
               '--asr.factory.encoder_cache_size_bytes', '0', '--asr.factory.encoder_max_batch_size', '1',
               '--mem-fraction-static', '0.80' if podcast and not reuse_movie_memory else '0.65', '--skip-server-warmup']
    form = dict(model=checkpoint.parent.name, prompt=prompt, temperature='0', max_new_tokens=str(max_tokens), response_format='json')
    if podcast:
        form=dict(model=checkpoint.parent.name, max_new_tokens=str(max_tokens), response_format='verbose_json')
    if reuse_movie_memory:
        earlier = initial_cmd['command']
        changed = {i for i, (before, after) in enumerate(zip(earlier, command, strict=True)) if before != after}
        assert changed <= {command.index('--port')+1, command.index('--mem-fraction-static')+1}
        assert initial_cmd['form'] == form
    provenance = dict(command=command, source_revision=source['revision'], python=str(env_python), packages_sha256=sha(destination/'packages.json'),
                      checkpoint_revision=weights['revision'],checkpoint_sha256=weights['files'][checkpoint.name]['sha256'],
                      source_audio=str(audio), audio_sha256=sha(audio),form=form, hf_control_sha256=sha(inputs/'moss-movies-prefix-current.json'))
    provenance.update(movie_control)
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
            if ci_controls:
                result=compare_ci_requests(client,endpoint,audio,form,destination)
                (destination/'completed.json').write_text(json.dumps(result,indent=2)+'\n')
                print(result,flush=True)
                return
            with audio.open('rb') as file:
                answer = client.post(endpoint+'/v1/audio/transcriptions', data=form,
                                     files={'file':(audio.name,file,'audio/wav' if podcast else 'audio/flac')},
                                     timeout=(5,1800 if full_movie or podcast else 600))
            (destination/'response.json').write_bytes(answer.content)
            answer.raise_for_status()
            content = answer.json()
            text = content['text']
            common = os.path.commonprefix([expected,text])
            result = dict(ready_seconds=ready-started,request_seconds=time.monotonic()-ready,response_sha256=sha(destination/'response.json'),
                          hf_characters=len(expected), serving_characters=len(text),common_prefix_characters=len(common),
                          identical_text=text==expected, usage=content.get('usage'))
            if podcast:
                result.update(segments=len(content['segments']),last_segment=content['segments'][-1] if content['segments'] else None,
                              serving_terminal_characters=text[-80:],hf_terminal_characters=expected[-80:])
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
    parser.add_argument('--reuse-movie-memory',action='store_true',help='For the failed Podcast 11 encoder, use the same memory reservation as the successful Movies server.')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--full-movie',action='store_true',help='Compare the full 5,120-token Movies request on the same original audio.')
    mode.add_argument('--ci-controls',action='store_true',help='Isolate the collaborator CI request on the capped clip and a normal control.')
    mode.add_argument('--podcast-eos-control',action='store_true',help='Run the complete original Podcast episode 11 with its collaborator CI output budget.')
    args = parser.parse_args()
    run(args.runtime.resolve(), args.destination.resolve(), args.cutlass, args.ninja, args.full_movie, args.ci_controls,
        args.podcast_eos_control, args.reuse_movie_memory)
