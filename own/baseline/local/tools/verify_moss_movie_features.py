"""Compare the released Movies processor with the collaborator's pinned Whisper front end on identical raw PCM."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor
from moss_transcribe_diarize.inference_utils import build_transcription_messages, load_audio_item, prepare_inputs


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
parser.add_argument('--pilot', action='store_true', help='compare the first clip and the clip that reached the generation limit')
parser.add_argument('--cuda-fp32', action='store_true', help='control using CUDA preprocessing outside the release bfloat16 autocast')
args = parser.parse_args()
if args.cuda_fp32 and args.device != 'cuda':
    parser.error('--cuda-fp32 requires --device cuda')
lock = json.loads((base/'locks/moss-scorer.json').read_text())
commit = lock['revision']
name = 'sglang_omni/models/moss_transcribe_diarize/fast_features.py'
module = root/'src/sglang-eval'/name
expected = lock['files'][name]
assert hashlib.sha256(module.read_bytes()).hexdigest() == expected
spec = importlib.util.spec_from_file_location('moss_fast_features', module)
serving = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serving)
processor = AutoProcessor.from_pretrained(root/'models/moss', trust_remote_code=True, local_files_only=True)
extractor = serving.TrimmedWhisperFbank(processor.feature_extractor)
fast_enabled = extractor.self_check()
if args.device == 'cuda':
    torch.cuda.set_per_process_memory_fraction(0.05)
data = root/'data/moss-movies/validation'
roster = [json.loads(line) for line in (data/'metadata.jsonl').read_text().splitlines()]
assert len(roster) == len({r['file_name'] for r in roster}) == 800
prompt = json.loads((base/'locks/moss-paper-prompts.json').read_text())['prompts']['movies']
rows = []
for index, row in enumerate(roster):
    if args.pilot and index not in (0, 145):
        continue
    path = data/row['file_name']
    raw = hashlib.sha256(path.read_bytes()).hexdigest()
    previous = json.loads((root/'outputs/moss-movies-paper'/(path.stem+'.json')).read_text())
    assert previous['input_sha256'] == raw and previous['generation']['prompt_sha256'] == hashlib.sha256(prompt.encode()).hexdigest()
    pcm, rate = sf.read(path, dtype='int16')
    assert rate == 16000 and pcm.ndim == 1 and len(pcm) <= extractor.n_samples
    signal = pcm.astype(np.float32) / 32768
    assert np.array_equal(signal, load_audio_item(str(path), rate))
    context = torch.amp.autocast('cuda', dtype=torch.bfloat16) if args.device == 'cuda' and not args.cuda_fp32 else nullcontext()
    with context:
        inputs = prepare_inputs(processor, build_transcription_messages(str(path), prompt=prompt), device=torch.device(args.device))
    tokens = inputs['input_ids'].shape[1]
    assert tokens == previous['generation'].get('prompt_tokens', tokens)
    features, = inputs['input_features'].detach().cpu().numpy()
    reference = extractor.reference(signal)
    assert features.shape == reference.shape == (80, 3000)
    difference = np.abs(features-reference)
    result = dict(id=path.stem, raw_sha256=raw, pcm_sha256=hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest(),
                  frames=len(signal), prompt_tokens=tokens, release_features_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                  serving_reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                  different_values=int(np.count_nonzero(difference)), max_abs_difference=float(difference.max()))
    if args.device == 'cuda' and not args.cuda_fp32 and path.stem == 'val_000145':
        capture = json.loads((base/'evidence/inputs/moss-movies-prefix-current.json').read_text())
        assert capture['audio_sha256'] == raw and capture['inputs']['input_features']['sha256'] == result['release_features_sha256']
        result['matches_generation_input_capture'] = True
    if args.device == 'cuda':
        encoder_input = torch.from_numpy(features).to(torch.bfloat16)
        serving_input = torch.from_numpy(reference).to(torch.bfloat16)
        result['different_bfloat16_encoder_values'] = int(torch.count_nonzero(encoder_input!=serving_input))
        result['encoder_bfloat16_sha256'] = hashlib.sha256(encoder_input.view(torch.int16).numpy().tobytes()).hexdigest()
        result['serving_bfloat16_sha256'] = hashlib.sha256(serving_input.view(torch.int16).numpy().tobytes()).hexdigest()
    if fast_enabled:
        fast = extractor.compute(signal)
        result['serving_fast_sha256'] = hashlib.sha256(fast.tobytes()).hexdigest()
        result['fast_vs_reference_different_values'] = int(np.count_nonzero(fast != reference))
    rows.append(result)
report = dict(device=args.device, pilot=args.pilot, serving_commit=commit, module_sha256=expected,
              fast_self_check_passed=fast_enabled, recordings=len(rows), pcm_samples=sum(r['frames'] for r in rows),
              feature_values=len(rows)*80*3000, different_values=sum(r['different_values'] for r in rows),
              max_abs_difference=max(r['max_abs_difference'] for r in rows), rows=rows)
suffix = '-pilot' if args.pilot else ''
if args.device == 'cuda':
    report['bfloat16_autocast'] = not args.cuda_fp32
    report['different_bfloat16_encoder_values'] = sum(r['different_bfloat16_encoder_values'] for r in rows)
    suffix = ('-fp32' if args.cuda_fp32 else '-autocast') + suffix
dest = base/'evidence/inputs'/f'moss-movies-features-{args.device}{suffix}.json'
dest.write_text(json.dumps(report, indent=2)+'\n')
print({k:v for k,v in report.items() if k!='rows'},flush=True)
