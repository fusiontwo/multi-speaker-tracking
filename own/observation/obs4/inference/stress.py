import torch, sys
from data.scenes import RAW, atomic, np

torch.set_num_threads(1)
if sys.argv[1] == "ac":
    from inference.acoustic import Nemotron, compact

    m = Nemotron()
else:
    from models.phase_shards import encode_scene
    from models.phase import PhaseCoder
    from models.spatial import observe
    from inference import actions_cache
    import time

    actions_cache.t = time.time()
    m = PhaseCoder()
for i in range(4):
    name = f"stress_{i:04}"
    d = np.load(RAW / f"audio_{name}.npz")
    if sys.argv[1] == "ac":
        atomic(RAW / f"ac_{name}.npz", **compact(m.infer(d["x"][:, :, 0].copy())))
    else:
        atomic(RAW / f"pc_{name}.npz", **encode_scene(m, d["x"], d["xyz"]))
        atomic(
            RAW / f"maps_{name}.npz",
            features=np.stack(
                [observe(x.reshape(-1, 3840, 8), g) for x, g in zip(d["x"], d["xyz"])]
            ),
        )
        actions_cache.cache({"id": "audio_" + name})
    print(name, flush=True)
