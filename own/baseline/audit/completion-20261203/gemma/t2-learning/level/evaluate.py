"""Evaluate the paper's fixed monaural gain on the frozen real T2 endpoint."""
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from learn import CODE, G, GEM, OUT, actual, evaluate, h, install, read, sha, store
from rescore import audit


def main():
    endpoint = read(HERE.parent / 'result.json')
    checkpoint = Path(endpoint['checkpoint'])
    assert sha(checkpoint) == endpoint['sha256']
    control = read(HERE.parent / 'upstream.json')
    roster = read(HERE.parent / 'roster.json')
    fingerprint = h(repr([endpoint['sha256'], sha(HERE / 'registration.md'),
                          sha(Path(__file__)), sha(HERE.parent / 'learn.py'),
                          sha(HERE.parent / 'rescore.py'), sha(CODE / 'sharing.py'),
                          sha(CODE / 'pllm_gemma3n.py'), control['roster_sha256']]).encode())
    final = HERE / 'result.json'
    if final.exists():
        assert read(final)['fingerprint'] == fingerprint
        return

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model, tokenizer, fe, ids = G.load_backbone(str(actual.SNAP), 'cpu', False)
    spatial = G.SpatialGemma3n(model, lora=True)
    language = model.model.language_model
    install(language)
    adapter = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    assert adapter['next_update'] == 8
    trainables = {k: p for k, p in language.named_parameters() if p.requires_grad}
    assert trainables.keys() == adapter['lora'].keys()
    for param in [*trainables.values(), *spatial.proj.parameters()]:
        param.data = param.data.float()
    language.load_state_dict(adapter['lora'], strict=False)
    spatial.proj.load_state_dict(adapter['proj'], strict=True)
    del adapter

    token_ids = {}
    pairs = []
    inputs_report = []
    for index, row in enumerate(sorted(control['pairs']['val'], key=lambda v: v['id'])):
        path = OUT / (row['id'] + '.npz')
        assert sha(path) == row['bundle']
        with np.load(path, allow_pickle=False) as data:
            mono = data['mono']
            assert h(mono.tobytes()) == row['mono']
            # Apply the paper's gain to the channel mean in float, without clipping.
            scaled = (mono.astype(np.float64) * 10 ** (10 / 20)).astype(np.float32)
            raw, mask = G.features(fe, mono)
            gain, gain_mask = G.features(fe, scaled)
            assert torch.equal(mask, gain_mask) and torch.isfinite(gain).all()
            sample = dict(id=row['id'], acoustic=(gain, mask))
            for name in ('native', 'rotated'):
                v = row['conditions'][name]
                arr = data[name]
                assert h(arr.tobytes()) == v['spatial_sha256']
                prompt, answer = G.encode_example(tokenizer, ids, roster['system'], roster['question'], v['answer'])
                assert token_ids.setdefault(v['answer'], answer[0]) == answer[0]
                sample[name] = dict(x=torch.from_numpy(arr.astype('f4')), answer=v['answer'], prompt=torch.tensor([prompt]))
            assert torch.equal(sample['native']['prompt'], sample['rotated']['prompt'])
            pairs.append(sample)
            a, b = raw.to(model.dtype), gain.to(model.dtype)
            inputs_report.append(dict(id=row['id'], original=row['mono'], gained=h(scaled.tobytes()),
                                      mask=h(mask.numpy().tobytes()), changed_features=int((a != b).sum()),
                                      max_delta=float((a.float()-b.float()).abs().max())))
            if index == 0:
                replay = evaluate('val', 'level-replay-0dB', model, spatial, tokenizer, ids,
                                  [dict(sample, acoustic=(raw, mask))], token_ids, fingerprint)
                previous = next(p for p in endpoint['endpoint']['val']['pairs'] if p['id'] == row['id'])
                for name, output in replay['pairs'][0]['outputs'].items():
                    assert all(output[k] == previous['outputs'][name][k]
                               for k in ('expected', 'first', 'greedy_token_id', 'yes_logit', 'no_logit', 'projected_sha256'))

    scored = evaluate('val', 'level-paper-10dB', model, spatial, tokenizer, ids, pairs, token_ids, fingerprint)
    independent = audit('val', 'level-paper-10dB', scored,
                        Tokenizer.from_file(str(actual.SNAP/'tokenizer.json')), roster)
    assert len(inputs_report) == 4 and all(r['changed_features'] > 0 for r in inputs_report)
    store(final, dict(fingerprint=fingerprint, checkpoint=endpoint['sha256'], inputs=inputs_report,
                      reproduced_0db_control=pairs[0]['id'], original_correct=endpoint['endpoint']['val']['correct'],
                      corrected_gain=scored['correct'], independent=independent, total=4, official_sft_cells=0))


if __name__ == '__main__':
    main()
