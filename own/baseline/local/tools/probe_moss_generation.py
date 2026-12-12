"""Capture the official model inputs and first 96 greedy tokens of the capped Movies clip."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from moss_transcribe_diarize.inference_utils import prepare_inputs

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
sys.path.insert(0, str(base / 'recipes'))
from moss import ReleaseDecoder, build_transcription_messages, generate_transcription


def tensor_record(tensor):
    cpu = tensor.detach().cpu().contiguous()
    return dict(shape=list(cpu.shape), dtype=str(cpu.dtype),
                sha256=hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest())


def probe(serving_cpu_features=False):
    decoder = ReleaseDecoder('cuda')
    sample = 'audio/val_000145.flac'
    wav = root / 'data/moss-movies/validation' / sample
    completed = root / 'outputs/moss-movies-paper/val_000145.json'
    earlier = json.loads(completed.read_text())
    sha = hashlib.sha256(wav.read_bytes()).hexdigest()
    assert sha == earlier['input_sha256'] and earlier['generation']['generated_tokens'] == 5120
    prompt = decoder.prompts['movies']
    assert hashlib.sha256(prompt.encode()).hexdigest() == earlier['generation']['prompt_sha256']
    messages = build_transcription_messages(str(wav.resolve()), prompt=prompt)
    original = decoder.model.generate
    evidence = dict(sample=sample, audio_sha256=sha, checkpoint=decoder.runtime['checkpoint'],
                    original_prediction_sha256=hashlib.sha256(completed.read_bytes()).hexdigest(),
                    prompt_sha256=earlier['generation']['prompt_sha256'], dtype=str(decoder.dtype),
                    device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    packages={p:importlib.metadata.version(p) for p in ('transformers', 'tokenizers', 'huggingface-hub')})
    if serving_cpu_features:
        control = json.loads((base/'evidence/inputs/moss-movies-prefix-current.json').read_text())
        frontend = json.loads((base/'evidence/inputs/moss-movies-features-cpu.json').read_text())
        verified = next(r for r in frontend['rows'] if r['id']==wav.stem)
        replacement = prepare_inputs(decoder.processor, messages, device=torch.device('cpu'))['input_features']
        assert tensor_record(replacement)['sha256']==verified['serving_reference_sha256']==verified['serving_fast_sha256']
        assert control['audio_sha256']==sha and control['checkpoint']==decoder.runtime['checkpoint']

    def observed(**kwargs):
        if serving_cpu_features:
            incoming = {k:tensor_record(v) for k,v in kwargs.items() if torch.is_tensor(v)}
            assert incoming==control['inputs']
            evidence['original_inputs'] = incoming
            kwargs['input_features'] = replacement.to(kwargs['input_features'].device)
        evidence['inputs'] = {k:tensor_record(v) for k,v in kwargs.items() if torch.is_tensor(v)}
        outputs = original(**kwargs)
        n = kwargs['input_ids'].shape[1]
        evidence['generated_ids'] = outputs[0, n:].tolist()
        return outputs

    with patch.object(decoder.model, 'generate', observed):
        result = generate_transcription(decoder.model, decoder.processor, messages, max_new_tokens=96,
                                        do_sample=False, device=decoder.device, dtype=decoder.dtype)
    evidence.update(result)
    if serving_cpu_features:
        old, new = control['generated_ids'], evidence['generated_ids']
        common = next((i for i,(a,b) in enumerate(zip(old,new)) if a!=b), min(len(old),len(new)))
        evidence.update(serving_commit=frontend['serving_commit'], common_prefix_tokens=common,
                        first_different_token_index=common if old!=new else None,
                        original_prefix_sha256=hashlib.sha256((base/'evidence/inputs/moss-movies-prefix-current.json').read_bytes()).hexdigest())
    evidence['matches_full_run_text_prefix'] = earlier['raw_text'].startswith(result['text'])
    assert len(evidence['generated_ids']) == result['generated_tokens']
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--serving-cpu-features',action='store_true',help='substitute only the verified SGLang CPU log-mel tensor')
    args = parser.parse_args()
    evidence = probe(args.serving_cpu_features)
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n')
    print(evidence['packages'], evidence['generated_tokens'], evidence['matches_full_run_text_prefix'])
