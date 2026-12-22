import numpy as np, sys, time
from data.scenes import RAW, manifest, atomic
from models.phase_shards import encode_scene
from models.phase import PhaseCoder
from inference import actions_cache

if __name__ == "__main__":
    actions_cache.t = time.time()
    if sys.argv[1] == "nemo":
        import torch
        from inference.acoustic import compact, Nemotron

        free, total = torch.cuda.mem_get_info()
        assert free > 2100 * 2**20
        torch.cuda.set_per_process_memory_fraction(1700 * 2**20 / total)
        model = Nemotron("0.32", "cuda")
    else:
        model = PhaseCoder()
    for i in range(len(manifest("synth", "confirm")) // 16):
        name = f"confirm_{i:04}"
        with np.load(RAW / f"audio_{name}.npz") as data:
            if sys.argv[1] == "nemo":
                atomic(
                    RAW / f"ac_{name}.npz",
                    **compact(model.infer(data["x"][:, :, 0].copy())),
                )
            else:
                atomic(
                    RAW / f"pc_{name}.npz",
                    **encode_scene(model, data["x"], data["xyz"]),
                )
                actions_cache.cache({"id": "audio_" + name})
            print(name, flush=True)
