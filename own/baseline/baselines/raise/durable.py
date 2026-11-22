"""Durable RAISE stages, separating algorithmic rejection from execution failure.

No model, route, answer or timing is synthesized here. A failed backend is never
converted into a successful DIRECT answer. Successful API stages survive restart.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from evaluation.io import digest


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


class StageStore:
    def __init__(self, directory, protocol_sha256, synchronize=lambda: None,
                 reset_peak=lambda: None, peak_bytes=lambda: None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.protocol_sha256 = protocol_sha256
        self.synchronize, self.reset_peak, self.peak_bytes = synchronize, reset_peak, peak_bytes

    def run(self, name, dependencies, function):
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in name):
            raise ValueError('Unsafe stage name')
        path = self.directory / (name + '.json')
        signature = fingerprint(dict(protocol=self.protocol_sha256, dependencies=dependencies))
        if path.exists():
            receipt = json.loads(path.read_text())
            if receipt['signature'] != signature or receipt['status'] != 'completed':
                raise ValueError('Cached stage protocol mismatch')
            for artifact, expected in receipt['artifacts'].items():
                if digest(artifact) != expected:
                    raise ValueError('Cached stage artifact changed')
            if fingerprint(receipt['result']) != receipt['result_sha256']:
                raise ValueError('Cached stage result changed')
            return receipt
        attempts = sorted(self.directory.glob(name + '_attempt_*.json'))
        attempt = self.directory / f'{name}_attempt_{len(attempts):04d}.json'
        receipt = dict(stage=name, signature=signature, status='running',
                       started_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(attempt, receipt)
        self.synchronize(); self.reset_peak()
        start = time.perf_counter()
        try:
            result, artifacts = function()
            self.synchronize()
            receipt.update(status='completed', seconds=time.perf_counter()-start,
                           peak_gpu_allocated_bytes=self.peak_bytes(), result=result,
                           result_sha256=fingerprint(result),
                           artifacts={str(p):digest(p) for p in artifacts})
            atomic_json(attempt, receipt)
            atomic_json(path, receipt)
            return receipt
        except Exception as error:
            # Never serialize arbitrary exception text, request headers or keys.
            receipt.update(status='failed', seconds=time.perf_counter()-start,
                           exception_type=type(error).__name__)
            atomic_json(attempt, receipt)
            raise


def candidate_descriptions(raw, count):
    """Only output-format/semantic rejection permits the IMAGINE fallback."""
    try:
        descriptions = json.loads(raw)
    except json.JSONDecodeError:
        return None, 'invalid_candidate_json'
    if not isinstance(descriptions, list) or len(descriptions) != count:
        return None, 'candidate_count_or_type'
    if any(x is None or x == 'NONE' for x in descriptions):
        return None, 'candidate_maps_to_NONE'
    if any(not isinstance(x, str) or not x.strip() for x in descriptions):
        return None, 'invalid_candidate_description'
    return descriptions, None


def route_workflow(store, callbacks, input_signature, choices, energy_threshold=.01,
                   candidate_parser=None):
    """Callbacks execute the actual backends; receipts include every successful stage.

    Runtime, network, OOM and nonfinite-output errors propagate. Rejection of a
    candidate description or finite low-energy extraction is a logged fallback.
    """
    stages = []

    def stage(name, dependencies, function):
        receipt = store.run(name, dependencies, function)
        stages.append(name)
        return receipt['result']

    route_result = stage('router', input_signature, callbacks['router'])
    route = route_result['route']
    if route not in ('DIRECT', 'IMAGINE', 'EXTRACT'):
        raise ValueError('Invalid semantic route')
    effective, reason, evidence = route, None, []
    if route == 'IMAGINE':
        validation = stage('candidate_validation', input_signature, callbacks['validate'])
        descriptions, reason = (candidate_descriptions(validation['raw'], len(choices))
            if candidate_parser is None else candidate_parser(validation['raw'], len(choices), choices))
        if reason is None:
            for index, prompt in enumerate(descriptions):
                result = stage(f'reference_{index}', dict(input=input_signature, prompt=prompt),
                               lambda i=index, p=prompt: callbacks['generate'](i, p))
                evidence.append(result)
        else:
            effective = 'DIRECT'
    elif route == 'EXTRACT':
        description = stage('description', input_signature, callbacks['describe'])
        extraction = stage('extraction', dict(input=input_signature, description=description),
                           lambda: callbacks['extract'](description['raw']))
        energy = extraction['rms']
        import math
        if not isinstance(energy, (int, float)) or not math.isfinite(energy) or energy < 0:
            raise ValueError('Invalid extracted energy; execution failure, not low energy')
        if energy < energy_threshold:
            effective, reason = 'DIRECT', 'low_extracted_energy'
        else:
            evidence = [extraction]
    answer = stage('answer', dict(input=input_signature, effective_route=effective, evidence=evidence),
                   lambda: callbacks['answer'](effective, evidence))
    return dict(requested_route=route, effective_route=effective, fallback_reason=reason,
                answer=answer['answer'], stages=stages, router=route_result)
