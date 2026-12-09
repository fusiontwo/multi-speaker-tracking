"""Verify the last sensitive acoustic chunk at the native decoder's actual audio positions."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import queue  # Resolve stdlib queue before loading archived launchers.
import runpy
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = HERE/'dixtral-encoder-exchange.json'
CHUNK = 4
sys.path.insert(0, str(HERE.parent/'resolution-20261207'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def observe():
    import numpy as np
    import torch
    from models.dixtral.modeling_dixtral import DixtralForConditionalGeneration as Model
    from dixtral_exchange import captured, folder, returned
    expected = json.loads((HERE.parent/'resolution-20261207/dixtral-chunks.json').read_bytes())
    runtime = json.loads((folder/'runtime.json').read_bytes())
    generate = Model.generate

    @torch.inference_mode()
    def measure(model, *args, **kwargs):
        assert not args and not model.training and not model.generation_config.do_sample
        assert runtime['packages']['torch'] == str(torch.__version__)
        panels = []
        for idx in (0, 1):
            panel = {}
            for name, spec in captured['calls'][idx].items():
                path = folder/spec['path']
                assert sha(path) == spec['file_sha256']
                raw = np.load(path, allow_pickle=False)
                assert hashlib.sha256(raw.tobytes()).hexdigest() == spec['bytes_sha256']
                panel[name] = torch.from_numpy(raw).view(getattr(torch, spec['dtype'].split('.')[-1])).reshape(
                    spec['shape']).to(kwargs[name].device)
                if idx == 0:
                    assert torch.equal(panel[name], kwargs[name])
            panels.append(panel)
        slots = (0, 1)
        snapshots = {}
        cases = {}
        for mode in ('native', 'projected_exchange'):
            for i, slot in enumerate(slots):
                panel = panels[i]
                assert captured['native_batches'][i][slot][1] == 'Beth'
                assert panel['input_features'].shape[0] == 24
                mask = panel['input_ids'] == model.config.audio_token_id
                assert mask.sum(1).tolist() == [4500,4500]
                pos = slot*12 + CHUNK
                record = {}
                def encoder(module, inputs, output):
                    h = output.last_hidden_state
                    assert h.shape[:2] == (24,1500) and 'encoder' not in record
                    record['encoder'] = h[pos].detach().cpu()

                def projection(module, inputs, output):
                    assert output.size(0) == 2*4500 and 'projection' not in record
                    chunk = output.reshape(24,375,-1)[pos]
                    record['projection'] = chunk.detach().cpu()
                    if mode == 'projected_exchange':
                        assert torch.equal(record['projection'], snapshots[i]['projection'])
                        changed = output.clone()
                        changed.reshape(24,375,-1)[pos].copy_(snapshots[1-i]['projection'])
                        return changed

                def decoder_input(module, inputs, named):
                    embeds = named.get('inputs_embeds')
                    if embeds is None or embeds.shape[:2] != mask.shape:
                        return
                    assert 'inserted' not in record
                    record['inserted'] = embeds[slot,mask[slot]][375*CHUNK:375*(CHUNK+1)].detach().cpu()

                with ExitStack() as stack:
                    stack.enter_context(model.audio_tower.register_forward_hook(encoder))
                    stack.enter_context(model.multi_modal_projector.register_forward_hook(projection))
                    stack.enter_context(model.language_model.register_forward_pre_hook(decoder_input, with_kwargs=True))
                    output = generate(model, **dict(kwargs, **panel, max_new_tokens=100))
                if mode == 'native':
                    snapshots[i] = record
                assert torch.equal(record['encoder'], snapshots[i]['encoder'])
                donor = i if mode == 'native' else 1-i
                projected = snapshots[donor]['projection']
                assert torch.equal(record['inserted'], projected.to(record['inserted'].dtype))
                replies = output[:,panel['input_ids'].shape[1]:].tolist()
                assert len(replies[slot]) == 100
                assert replies[1-slot] == returned[2*i+1-slot]['continuation'][:100]
                witness = expected['controls'][f'{i}_native' if mode == 'native' else f'{i}_only_04']
                token_hash = hashlib.sha256(np.asarray(replies[slot], dtype='<i8').tobytes()).hexdigest()
                cases[f'{i}_{mode}'] = dict(tokens=replies[slot], hash=token_hash,
                    previous_feature_run_sha256=witness['sha256'], equal=token_hash==witness['sha256'],
                    actual_decoder_input_matches=True, companion_matches=True)
                if mode == 'native':
                    assert replies[slot] == returned[2*i+slot]['continuation'][:100]
        compare = {}
        archive = ROOT/'.artifacts/outputs/dixtral-encoder-exchange-20261209'
        archive.mkdir(exist_ok=True)
        for name in ('encoder','projection'):
            tensors = [snapshots[i][name] for i in (0,1)]
            values = [x.double() for x in tensors]
            assert all(torch.isfinite(x).all() for x in values)
            locations = []
            for microphone, tensor in zip(('Meetup','Plaza'), tensors, strict=True):
                dst = archive/f'{microphone}-{name}.npy'
                storage = tensor.contiguous().view(torch.uint8).numpy()
                if dst.exists():
                    np.testing.assert_array_equal(np.load(dst,allow_pickle=False),storage)
                else:
                    pending = dst.with_suffix('.pending')
                    with pending.open('wb') as stream:
                        np.save(stream,storage,allow_pickle=False)
                    pending.replace(dst)
                locations.append(dict(path=str(dst.relative_to(ROOT)), file_sha256=sha(dst)))
            compare[name] = dict(archives=locations,shape=list(tensors[0].shape), dtype=str(tensors[0].dtype),
                hashes=[hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest() for x in tensors],
                rms=[float(x.square().mean().sqrt()) for x in values],
                rms_difference=float((values[0]-values[1]).square().mean().sqrt()),
                mean_frame_cosine=float(torch.nn.functional.cosine_similarity(*values,dim=-1).mean()))
        result = dict(checkpoint=runtime['checkpoint'], source=runtime['code'], torch=str(torch.__version__),
                      chunk=CHUNK, capture=sha(folder/'observed-inputs.json'), microphones=['Meetup','Plaza'],
                      previous_control=sha(HERE.parent/'resolution-20261207/dixtral-chunks.json'),
                      comparison=compare, cases=cases)
        pending = DEST.with_suffix('.pending')
        pending.write_text(json.dumps(result,indent=2)+'\n')
        pending.replace(DEST)
        raise SystemExit(0)

    with patch.object(Model, 'generate', measure):
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    if sys.argv[1:] == ['--after-gemma']:
        sys.path.insert(0,str(HERE))
        from dixtral_after_gemma import command
        import serial
        while not (HERE/'gemma-terminal/result.json').is_file() or not (HERE/'spatex-backward-scale-cuda.json').is_file():
            time.sleep(45)
        cmd = command(False)
        assert cmd[-1] == '--worker' and Path(cmd[-2]).name == 'dixtral_after_gemma.py'
        cmd[-2:] = [str(Path(__file__).resolve()), '--launch']
        serial.resume_receipt('dix6', 20, cmd, DEST)
    elif sys.argv[1:] == ['--launch']:
        from dixtral_exchange import launch
        weights = list((ROOT/'.artifacts/models/dixtral').glob('model-*.safetensors'))
        assert len(weights) == 2 and all(os.statvfs(p).f_flag & os.ST_RDONLY for p in weights)
        launch(Path(__file__), DEST)
    else:
        observe()
