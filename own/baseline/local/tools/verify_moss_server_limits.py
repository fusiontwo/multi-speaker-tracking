"""Validate admission and result observers with the native builder on original audio and measure the Podcast KV constraint."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from moss_serving_runtime import artifacts as root, base, digest as sha, serving_environment


def read(path):
    return json.loads(path.read_bytes())


def inspect():
    from transformers import AutoProcessor
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang_omni.models.moss_transcribe_diarize import request_builders, stages
    from sglang_omni.proto.request import OmniRequest, StagePayload
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler

    inputs = base/'evidence/inputs'
    capture = Path(os.environ['MOSS_SERVING_OBSERVATIONS'])
    film = read(inputs/'moss-movies-prefix-current.json')
    with stages.missing_additional_chat_templates_compat():
        processor = AutoProcessor.from_pretrained(root/'models/moss', trust_remote_code=True, local_files_only=True)
    factory = request_builders.make_moss_transcribe_diarize_scheduler_adapters
    limits = OmniScheduler.prepare_request_limits
    allocator = SimpleNamespace(page_size=1)
    allocator.max_new_tokens_for_memory = BaseTokenToKVPoolAllocator.max_new_tokens_for_memory.__get__(allocator)

    def scheduler(pool, context):
        max_len = min(pool, context)-1
        state = SimpleNamespace(max_req_len=max_len, max_req_input_len=max_len-1, max_total_num_tokens=pool,
                                max_new_tokens_limit=None, kv_shard_widening=1, sliding_window_size=None,
                                chunked_prefill_size=None, page_size=1, token_to_kv_pool_allocator=allocator)
        state.init_req_max_new_tokens = Scheduler.init_req_max_new_tokens.__get__(state)
        return state

    path = root/'data/moss-movies/validation'/film['sample']
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == film['audio_sha256']
    prompt = read(base/'locks/moss-paper-prompts.json')['prompts']['movies']
    observed = {}
    for enabled in (False, True):
        make = factory if enabled else factory.__wrapped__
        prepare = limits if enabled else limits.__wrapped__
        build, adapt = make(processor, processor.tokenizer, max_new_tokens=5120, context_length=4096)
        request = StagePayload(request_id='movie-control', request=OmniRequest(inputs={'audio_bytes':raw,'prompt':prompt},
                               params={'temperature':0.,'max_new_tokens':96}), data={})
        case = build(request)
        assert len(case.req.origin_input_ids) == film['prompt_len']
        assert prepare(scheduler(4096,4096),case) is None and case.max_new_tokens==96
        # Fix only time and the existing generated IDs for this CPU adapter regression.
        case.engine_start_s = 0.
        case.output_ids = film['generated_ids']
        case.finish_reason = 'length'
        response = adapt(case)
        observed[enabled] = response.data
    assert observed[False] == observed[True] and observed[True]['text']==film['text']
    assert read(capture/'movie-control-generation.json')['token_ids']==film['generated_ids']
    assert read(capture/'movie-control-admission.json')['applied']==96

    failed = root/'outputs/moss-native-serving-podcast11'
    logfile = failed/'server.log'
    log = logfile.read_text()
    assert 'MOSS-TD audio encode failed' in log and 'attn_output, _ = self.out_proj(attn_output)' in log
    assert '500 Internal Server Error' in log and 'Prefill batch, #new-seq:' not in log
    detail = read(failed/'response.json')['detail']
    sizes = re.search(r'Tried to allocate ([\d.]+) MiB.*?which ([\d.]+) MiB is free', detail)
    free = re.search(r'Memory pool end. avail mem=([\d.]+) GB',log)
    pool = int(re.search(r'KV Cache is allocated. dtype: torch.bfloat16, #tokens: (\d+)', log)[1])
    config = read(root/'models/moss/config.json')
    frontend = read(inputs/'moss-podcast-native-request-full.json')
    command = read(failed/'command.json')
    assert command['form']['max_new_tokens']=='65536'
    cases = {}
    for name, row in frontend['rows'].items():
        prior = read(root/'outputs/moss-google'/(Path(name).stem+'.json'))
        assert row['identical_prompt_ids'] and prior['input_sha256']==row['audio_sha256']
        n = row['native_ids']
        assert n == prior['generation']['prompt_tokens'] and row['requested_output_tokens']==65536
        req = SimpleNamespace(rid=Path(name).stem, origin_input_ids=range(n),
                              sampling_params=SimpleNamespace(max_new_tokens=65536,min_new_tokens=0))
        case = SimpleNamespace(req=req,max_new_tokens=65536)
        assert limits(scheduler(pool,frontend['context']),case) is None
        item=read(capture/(req.rid+'-admission.json'))
        assert item['input_tokens']==n and 0 < case.max_new_tokens <= 65536
        cases[name]=dict(input_tokens=n, generated_hf=prior['generation']['generated_tokens'],
                         output_cap_for_dense_single_request=case.max_new_tokens)
    early=frontend['rows']['audio/val_000011.wav']
    assert sha(Path(command['source_audio']))==command['audio_sha256']==early['audio_sha256']
    assert early['feature_shapes'][0]==early['feature_shapes'][1]==[95,80,3000]
    dims=config['audio_config']
    layer_bytes=95*dims['max_source_positions']*dims['d_model']*2
    result=dict(failed_command_sha256=sha(failed/'command.json'),failed_response_sha256=sha(failed/'response.json'),
                failed_log_sha256=sha(logfile),failed_stage='Whisper encoder self-attention output projection before LM prefill',
                requested_MiB=float(sizes[1]),available_MiB=float(sizes[2]),pool_tokens=pool,
                free_GB_after_pool=float(free[1]),audio_chunks=early['chunks'],
                one_encoder_hidden_tensor_bytes=layer_bytes, encoder_ffn_tensor_bytes=layer_bytes*dims['encoder_ffn_dim']//dims['d_model'],
                runtime=str(sys.executable),scheduler_source_sha256=sha(Path(sys.modules[Scheduler.__module__].__file__)),
                omni_scheduler_sha256=sha(Path(sys.modules[OmniScheduler.__module__].__file__)),
                observer_sha256=sha(base/'recipes/moss_serving_observer/sitecustomize.py'),
                checked_original_movie_audio=film['audio_sha256'],unchanged_movie_adapter_payload=True,
                checked_movie_ids=len(film['generated_ids']),cases=cases,
                scope='The first Podcast request failed before native admission or generation. CPU replay uses the measured physical pool with dense single-shard, page-size-one admission. Per-request live limits are recorded separately.')
    dest=inputs/'moss-podcast-server-memory-control.json'
    if dest.exists():
        assert read(dest)==result
    else:
        with dest.open('x') as stream:
            stream.write(json.dumps(result,indent=2)+'\n')
    print(result['failed_stage'], pool, cases['audio/val_000011.wav'], flush=True)


if __name__=='__main__':
    if os.environ.get('MOSS_SERVING_OBSERVATIONS'):
        inspect()
    else:
        work=Path('/dev/shm')/f'moss-serving-pilot-{os.getuid()}'
        env=serving_environment(work,with_cutlass=True,with_ninja=True)
        env['PYTHONPATH']=str(base/'recipes/moss_serving_observer')+os.pathsep+env['PYTHONPATH']
        with tempfile.TemporaryDirectory() as capture:
            env['MOSS_SERVING_OBSERVATIONS']=capture
            subprocess.run([work/'venv/bin/python',__file__],env=env,check=True)
