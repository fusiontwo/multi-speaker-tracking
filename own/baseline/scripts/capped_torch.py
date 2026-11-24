"""Set the admitted allocator budget before a model configures CUDA."""
import os
from pathlib import Path
import runpy
import sys


def configure():
    value = os.environ.get("BASELINE_TORCH_LIMIT_MIB")
    if value:
        import torch
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory
            fraction = min(1.0, int(value) * 1024**2 / total)
            torch.cuda.set_per_process_memory_fraction(fraction)


def main():
    mode, entry, *rest = sys.argv[1:]
    sys.path.insert(0, os.getcwd())
    configure()
    sys.argv = [entry, *rest]
    if mode == "-m":
        runpy.run_module(entry, run_name="__main__", alter_sys=True)
    elif mode == "-c":
        sys.argv[0] = "-c"
        exec(compile(entry, "<string>", "exec"), {"__name__": "__main__", "__package__": None})
    elif mode == "--file":
        sys.path.insert(0, str(Path(entry).resolve().parent))
        runpy.run_path(entry, run_name="__main__")
    else:
        raise ValueError(f"Unknown Python entry mode: {mode}")


if __name__ == "__main__":
    main()
