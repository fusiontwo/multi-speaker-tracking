"""Apply a CUDA allocator limit before executing the official evaluation entry point."""
import json
import os
from pathlib import Path
import runpy
import sys

import torch

fraction = float(os.environ.get('REPRO_CUDA_MEMORY_FRACTION') or os.environ['DICOW_CUDA_MEMORY_FRACTION'])
assert 0 < fraction <= 1 and torch.cuda.is_available()
torch.cuda.set_per_process_memory_fraction(fraction)
script = Path(sys.argv.pop(1)).resolve()
sys.argv[0] = str(script)
sys.path[0] = str(script.parent)
try:
    runpy.run_path(str(script),run_name='__main__')
finally:
    usage = dict(python=sys.executable,script=str(script),allocator_fraction=fraction,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    Path(os.environ['EXPERIMENT_PATH'],'cuda-memory.json').write_text(json.dumps(usage,indent=2)+'\n')
