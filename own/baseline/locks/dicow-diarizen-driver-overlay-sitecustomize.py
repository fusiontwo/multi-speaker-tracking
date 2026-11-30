# DiCoW official segment driver under torch 2.8 (hardware-forced: the DiariZen release's torch 2.1.1 has no RTX 5080 kernels).
# torch >= 2.6 loads checkpoints with weights_only=True and rejects these types stored in the pyannote/DiariZen checkpoints;
# allowlisting them only permits their deserialization (weights unchanged). recipes/ami.py:89-91 does the same for every scored
# DiariZen run. No official code is changed.
try:
    import torch
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    torch.serialization.add_safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion])
except Exception as error:  # never run unpatched silently
    raise SystemExit(f'sitecustomize: could not allowlist checkpoint types: {error!r}')
