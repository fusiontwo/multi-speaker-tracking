"""Load the calibration checkpoint with torch weights_only=True; omegaconf classes replaced by inert stand-ins."""
import sys, types, typing, collections
import torch
from torch.torch_version import TorchVersion
from pyannote.audio.core.task import Specifications, Resolution, Problem

def _stub(modname, clsname):
    mod = sys.modules.get(modname) or types.ModuleType(modname)
    sys.modules[modname] = mod
    cls = type(clsname, (), {'__setstate__': lambda self, st: self.__dict__.update(st if isinstance(st, dict) else {'state': st}),
                             '__module__': modname})
    setattr(mod, clsname, cls)
    return cls

def load(path):
    for m in ('omegaconf',):
        sys.modules.setdefault(m, types.ModuleType(m))
    stubs = [_stub('omegaconf.listconfig', 'ListConfig'), _stub('omegaconf.base', 'Metadata'), _stub('omegaconf.nodes', 'AnyNode'),
             _stub('omegaconf.base', 'ContainerMetadata')]
    with torch.serialization.safe_globals([Specifications, Resolution, Problem, typing.Any, collections.defaultdict, TorchVersion,
                                           list, int, dict] + stubs):
        return torch.load(path, map_location='cpu', weights_only=True)

if __name__ == '__main__':
    ck = load(sys.argv[1])
    print(ck.keys())
    print({k: (v if not isinstance(v, dict) else list(v.keys())) for k, v in ck.items() if k != 'state_dict' and k != 'optimizer_states'})
    print(ck['hyper_parameters'])
    print(ck['pyannote.audio'])
    print(sum(v.numel() for v in ck['state_dict'].values()))
