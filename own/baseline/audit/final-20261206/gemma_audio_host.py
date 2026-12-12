"""Stage the frozen Gemma audio encoder from one immutable set of CPU tensors."""
import hashlib
import json
import os
import time

import torch


class NativeAudioForward(torch.nn.Module):
    """Call the original encoder implementation while its real weights are substituted."""

    def __init__(self, encoder, native):
        super().__init__()
        self.encoder = encoder
        self.native = native

    def forward(self, *args, **kwargs):
        return self.native(*args, **kwargs)


def tensor_sha(tensor):
    raw = tensor.detach().contiguous().flatten().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw).hexdigest()


def install(tower, native, legacy, device, folder, revision):
    runner = NativeAudioForward(tower, native)
    folder.mkdir(exist_ok=True)
    checked = False
    reuse = not (folder / 'rejected.json').exists()

    def staged(*args, **kwargs):
        nonlocal checked, reuse
        if not reuse:
            return legacy(*args, **kwargs)
        if tower.training or any(p.requires_grad for p in tower.parameters()):
            raise ValueError('The audio encoder must be frozen during spatial SFT')
        if any(t.requires_grad for t in (*args, *kwargs.values()) if isinstance(t, torch.Tensor)):
            raise ValueError('Audio inputs must be constant during spatial SFT')
        receipt = None
        compare = not checked
        if compare:
            # The old backbone loader initially places the encoder on CUDA.
            tower.to('cpu')
            receipt = next((p for i in range(3) if not (p := folder / f'comparison-{i}.json').exists()), None)
            checked = True
        with torch.no_grad():
            if compare:
                torch.cuda.synchronize(device)
                start = time.monotonic()
                cpu_before = torch.get_rng_state()
                cuda_before = torch.cuda.get_rng_state(device)
                reference = legacy(*args, **kwargs)
                torch.cuda.synchronize(device)
                old_seconds = time.monotonic() - start
                cpu_after = torch.get_rng_state()
                cuda_after = torch.cuda.get_rng_state(device)
                torch.set_rng_state(cpu_before)
                torch.cuda.set_rng_state(cuda_before, device)
                start = time.monotonic()

            host = dict(runner.named_parameters())
            host.update(runner.named_buffers())
            on_device = {name: tensor.to(device) for name, tensor in host.items()}
            output = torch.func.functional_call(runner, on_device, args, kwargs, strict=True)
            del on_device
            if not compare:
                return output

            torch.cuda.synchronize(device)
            new_seconds = time.monotonic() - start
            same_rng = torch.equal(torch.get_rng_state(), cpu_after) and torch.equal(torch.cuda.get_rng_state(device), cuda_after)
            same_outputs = len(reference) == len(output) == 2 and all(
                x.dtype == y.dtype and x.device == y.device and torch.equal(x, y)
                for x, y in zip(reference, output))
            if not same_rng or not same_outputs:
                torch.set_rng_state(cpu_after)
                torch.cuda.set_rng_state(cuda_after, device)
                reuse = False
                receipt = folder / 'rejected.json'
            if receipt is None:
                return output
            from gemma_journal import read_commits
            journal, _, _ = read_commits(folder.parent / 'commits.jsonl')
            last = journal[-1]['step'] if journal else 0
            evidence = dict(last_committed_step=last, pid=os.getpid(), revision=revision,
                            torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
                            host_bytes=sum(t.numel() * t.element_size() for t in host.values()),
                            host_parameter_count=len(list(runner.parameters())), host_buffer_count=len(list(runner.buffers())),
                            inputs=[tensor_sha(t) for t in (*args, *kwargs.values()) if isinstance(t, torch.Tensor)],
                            native_outputs=[tensor_sha(t) for t in reference], staged_outputs=[tensor_sha(t) for t in output],
                            same_outputs=same_outputs, same_rng=same_rng,
                            reference_seconds=old_seconds, retained_host_seconds=new_seconds)
            temp = receipt.with_suffix('.pending')
            temp.write_text(json.dumps(evidence, indent=2) + '\n')
            temp.replace(receipt)
            return output if reuse else reference

    tower.forward = staged
    from gemma_audio_reuse import install as reuse_outputs
    reuse_outputs(tower, folder, device, revision, tensor_sha)
