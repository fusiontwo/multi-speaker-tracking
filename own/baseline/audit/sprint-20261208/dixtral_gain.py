"""Change only Plaza/Beth's waveform level and generate the first 100 decoder tokens."""
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
import time

import numpy as np
import torch
from transformers import WhisperFeatureExtractor
from transformers.modeling_outputs import BaseModelOutput

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from dixtral_frontend import captured_array

sys.path.insert(0, str(ROOT / '.artifacts/src/dixtral/src'))
from models.dixtral.modeling_dixtral import DixtralConfig, DixtralForConditionalGeneration


def inputs():
    run = ROOT / 'audit/completion-20261203/dixtral/run-mq68ljcc'
    capture = json.loads((run / 'observed-inputs.json').read_bytes())
    runtime = json.loads((run / 'runtime.json').read_bytes())
    assert str(torch.__version__) == runtime['packages']['torch']
    assert len(capture['native_batches'][1]) == 2
    slot = 1
    cut, speaker = capture['native_batches'][1][slot]
    assert speaker == 'Beth' and 'plaza' in cut
    reference_cut = capture['native_batches'][0][0][0]
    assert 'meetup' in reference_cut
    pcm, reference = [captured_array(run, capture['audio'][key]).reshape(-1) for key in (cut, reference_cut)]
    assert pcm.shape == reference.shape
    gain = np.sqrt(np.mean(reference.astype(float)**2) / np.mean(pcm.astype(float)**2))
    assert 0 < gain < 1
    batch = {}
    for key, spec in capture['calls'][1].items():
        array = np.array(captured_array(run, spec))
        batch[key] = torch.from_numpy(array).view(getattr(torch, spec['dtype'].split('.')[-1])).reshape(spec['shape'])
    weights = ROOT / '.artifacts/models/dixtral'
    extractor = WhisperFeatureExtractor.from_pretrained(weights, local_files_only=True)
    normalized = extractor(np.asarray(pcm * np.float32(gain)), sampling_rate=16000, return_tensors='np',
                           padding=True, truncation=False, pad_to_multiple_of=480000)['input_features']
    replacement = torch.from_numpy(normalized.reshape(128, 12, 3000).transpose(1, 0, 2).copy())
    ids = [json.loads(line)['continuation'][:100] for line in (run/'generated.jsonl').read_text().splitlines()][2:4]
    cycle = ids[slot][47:58]
    assert ids[slot][47:80] == cycle * 3

    report = dict(checkpoint=runtime['checkpoint'], source=runtime['code'], gain=float(gain),
                  gain_db=float(20*np.log10(gain)), sample_count=pcm.size, original_plaza_cycle=cycle, variants={})
    return batch, replacement, ids, report


@torch.inference_mode()
def compare(batch, replacement, ids, report, generate, destination):
    slot = 1
    cycle = report['original_plaza_cycle']
    for variant in ('original', 'matched_level'):
        if variant == 'matched_level':
            batch['input_features'][12:24] = replacement
        tick = time.monotonic()
        generated = generate(batch)
        replies = generated[:, batch['input_ids'].shape[1]:].tolist()
        gen = replies[slot]
        assert len(replies) == 2 and all(len(row) == 100 for row in replies)
        starts = [i for i in range(len(gen)-len(cycle)*3+1) if gen[i:i+len(cycle)*3] == cycle*3]
        report['variants'][variant] = dict(seconds=time.monotonic()-tick, tokens=gen,
            captured_first100=gen==ids[slot], companion_matches_capture=replies[0]==ids[0],
            companion_token_sha256=hashlib.sha256(np.asarray(replies[0],dtype='<i8').tobytes()).hexdigest(),
            first_three_cycles_at=starts[:1])
        if report['device'] == 'CUDA original':
            assert replies[0] == ids[0]
            if variant == 'original':
                assert gen == ids[slot]
        if variant == 'original' and not starts:
            break
    if len(report['variants']) == 2:
        assert (report['variants']['original']['companion_token_sha256'] ==
                report['variants']['matched_level']['companion_token_sha256'])
    pending = destination.with_suffix('.pending')
    pending.write_text(json.dumps(report, indent=2)+'\n')
    pending.replace(destination)


def observe_gpu():
    native_generate = DixtralForConditionalGeneration.generate
    def measure(model, *args, **kwargs):
        assert not args and not model.training and not model.generation_config.do_sample
        batch, replacement, ids, report = inputs()
        assert all(kwargs[k].is_cuda for k in batch)
        for k, v in batch.items():
            assert v.dtype == kwargs[k].dtype and v.shape == kwargs[k].shape
            batch[k] = v.to(kwargs[k].device)
        report['device'] = 'CUDA original'
        def generate(tensors):
            return native_generate(model, **dict(kwargs, **tensors, max_new_tokens=100))
        compare(batch, replacement, ids, report, generate, HERE/'dixtral-native-gain.json')
        raise SystemExit(0)
    with patch.object(DixtralForConditionalGeneration,'generate',measure):
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0],run_name='__main__')


@torch.inference_mode()
def cpu():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    batch, replacement, ids, report = inputs()
    weights = ROOT / '.artifacts/models/dixtral'
    config = DixtralConfig.from_pretrained(weights)
    net, info = DixtralForConditionalGeneration.from_pretrained(
        weights, config=config, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map={'': 'cpu'}, local_files_only=True, output_loading_info=True)
    assert not any(info.values()), info
    net.eval()
    # The captured FP32 activity mask promotes FDDT outputs before LayerNorm.
    # CPU LayerNorm requires FP32 parameters for these inputs. Widening its
    # stored BF16 values is exact and preserves the captured mask.
    for module in net.audio_tower.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.float()
    # Encoded windows are independent in the published architecture. Bound host
    # memory by sending the original 30-second windows through the encoder singly.
    encode = net.audio_tower.forward
    binding = hashlib.sha256(Path(__file__).read_bytes() + json.dumps(
        [report['checkpoint'],str(torch.__version__),report['source']],sort_keys=True).encode()).hexdigest()
    cache = ROOT/'.artifacts/outputs/dixtral-sprint-rms-20261208'/binding
    cache.mkdir(parents=True, exist_ok=True)
    def encode_windows(input_features, stno_mask):
        chunks = []
        for x, m in zip(input_features, stno_mask, strict=True):
            digest = hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes())
            digest.update(m.contiguous().view(torch.uint8).numpy().tobytes())
            path = cache/(digest.hexdigest()+'.pt')
            if path.exists():
                hidden = torch.load(path, map_location='cpu', weights_only=True)
            else:
                hidden = encode(x[None], stno_mask=m[None]).last_hidden_state
                pending = path.with_suffix('.pending')
                torch.save(hidden, pending)
                pending.replace(path)
            assert hidden.shape == (1, net.config.audio_config.max_source_positions, net.config.audio_config.d_model)
            assert hidden.isfinite().all()
            chunks.append(hidden)
        return BaseModelOutput(last_hidden_state=torch.cat(chunks))
    net.audio_tower.forward = encode_windows
    report['device'] = 'CPU BF16 SDPA'
    def generate(tensors):
        with torch.autocast('cpu', dtype=torch.bfloat16, cache_enabled=False):
            return net.generate(**tensors, do_sample=False, max_new_tokens=100)
    compare(batch, replacement, ids, report, generate, HERE/'dixtral-gain.json')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        observe_gpu()
    else:
        cpu()
