"""Observe the admission and result of a local MOSS server request without changing its inputs or outputs."""
from functools import wraps
import hashlib
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import struct
import sys


def save(request_id, event, fields):
    # The server creates a unique identifier for each request, including prefill controls.
    if not request_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in request_id):
        raise ValueError('Unexpected serving request ID')
    directory = Path(os.environ['MOSS_SERVING_OBSERVATIONS'])
    path = directory / f'{request_id}-{event}.json'
    fields['request_id'] = request_id
    with path.open('x') as stream:
        json.dump(fields, stream, ensure_ascii=False)
        stream.write('\n')


def observe_scheduler(module):
    original = module.OmniScheduler.prepare_request_limits

    @wraps(original)
    def prepare(scheduler, req_data):
        req = req_data.req
        requested = req.sampling_params.max_new_tokens
        error = original(scheduler, req_data)
        save(req.rid, 'admission', dict(requested=requested,
             applied=req.sampling_params.max_new_tokens, input_tokens=len(req.origin_input_ids),
             scheduler_max_req_len=scheduler.max_req_len, pool_tokens=scheduler.max_total_num_tokens,
             page_size=scheduler.page_size, error=error))
        return error

    module.OmniScheduler.prepare_request_limits = prepare


def observe_adapter(module):
    original = module.make_moss_transcribe_diarize_scheduler_adapters

    @wraps(original)
    def make(*args, **kwargs):
        builder, original_result = original(*args, **kwargs)

        @wraps(original_result)
        def result(data):
            payload = original_result(data)
            output = payload.data
            ids = output['token_ids']
            save(payload.request_id, 'generation', dict(finish_reason=output['finish_reason'],
                 prompt_tokens=output['prompt_tokens'], completion_tokens=output['completion_tokens'],
                 applied_max_new_tokens=data.max_new_tokens, token_ids=ids,
                 token_ids_i64le_sha256=hashlib.sha256(struct.pack(f'<{len(ids)}q', *ids)).hexdigest(),
                 text_sha256=hashlib.sha256(output['text'].encode()).hexdigest()))
            return payload

        return builder, result

    module.make_moss_transcribe_diarize_scheduler_adapters = make


class Observer:
    targets = {'sglang_omni.scheduling.omni_scheduler': observe_scheduler,
               'sglang_omni.models.moss_transcribe_diarize.request_builders': observe_adapter}

    @classmethod
    def find_spec(cls, fullname, path, target=None):
        if fullname not in cls.targets:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        execute = spec.loader.exec_module

        def execute_and_observe(module):
            execute(module)
            cls.targets[fullname](module)

        spec.loader.exec_module = execute_and_observe
        return spec


if os.environ.get('MOSS_SERVING_OBSERVATIONS'):
    sys.meta_path.insert(0, Observer)
