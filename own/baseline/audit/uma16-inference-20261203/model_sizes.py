"""Count loaded neural parameters and inventory weight-bearing files for the research interface."""
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ART = (BASE / ".artifacts").resolve()
MODELS = ART / "models"


def load_components(name):
    import torch
    sys.path.insert(0, str(BASE / "recipes"))
    if name in {"community", "diarizen", "diarizen-v2"}:
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        root = MODELS / name
        with torch.serialization.safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion]):
            if name == "community":
                from pyannote.audio import Pipeline
                pipe = Pipeline.from_pretrained(root)
                files = [root / part / "pytorch_model.bin" for part in ("segmentation", "embedding")]
            else:
                from diarizen.pipelines.inference import DiariZenPipeline
                files = [root / "pytorch_model.bin", MODELS / "embedding/pytorch_model.bin"]
                pipe = DiariZenPipeline(root, str(files[1]), config_parse=None)
        return {"segmentation": pipe._segmentation.model, "embedding": pipe._embedding.model_}, files + sorted((root / "plda").glob("*.npz"))
    if name == "lseend":
        import hyperpyyaml
        from lseend_ami import SOURCE, load_model
        cfg = hyperpyyaml.load_hyperpyyaml((SOURCE / "conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml").read_text())
        return {"model": load_model(cfg)}, [MODELS / "lseend/ami.ckpt"]
    if name == "nemotron":
        from nemo.collections.asr.models import SortformerEncLabelModel
        ckpt = MODELS / "nemotron/Nemotron-3-Diarization.nemo"
        return {"model": SortformerEncLabelModel.restore_from(str(ckpt), map_location="cpu", strict=False)}, [ckpt]
    if name == "spatex-fixed4":
        tree = ART / "src/spatex"
        sys.path.insert(0, str(tree))
        from src.training.network_TACDeFTAN2 import Net
        folder = ART / "outputs/spatex-fixed4-retrain-20261202/run"
        params = json.loads((folder / "config.json").read_bytes())["model_params"]
        ckpt = folder / "1.pt"
        net = Net(**params).eval()
        net.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu")["model_state_dict"], strict=True)
        return {"model": net}, [ckpt]
    if name == "spatex":
        import spatex_research_20261130 as s
        sys.path.insert(0, str(s.TREE))
        return {"model": s.load(torch, "cpu")}, [s.CKPT]
    root = MODELS / name
    if name == "dicow":
        sys.path.insert(0, str(MODELS))
        from dicow.modeling_dicow import DiCoWForConditionalGeneration
        model = DiCoWForConditionalGeneration.from_pretrained(root, local_files_only=True)
    elif name == "dixtral":
        from transformers import AutoModel
        tree = ART / "src/dixtral"
        sys.path[:0] = [str(tree), str(tree / "src")]
        pin = json.loads((BASE / "locks/hub.json").read_bytes())[name]
        root = ART / "hub" / ("models--" + pin["id"].replace("/", "--")) / "snapshots" / pin["revision"]
        model = AutoModel.from_pretrained(root, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)
    else:
        raise ValueError(name)
    return {"model": model}, sorted(root.glob("*.safetensors"))


def measure(name):
    if name == "phasecoder":
        import jax
        from flax import nnx
        sys.path.insert(0, str(BASE / "recipes"))
        import phasecoder_validity_20261130 as phase
        restored = phase.Model()
        leaves = jax.tree_util.tree_leaves(nnx.state(restored.model, nnx.Param))
        counts = {"encoder": sum(x.size for x in leaves)}
        paths = sorted(p for p in phase.tb.CKPT.rglob("*") if p.is_file())
        restored.check_checkpoint_unchanged()
    elif name == "phasecoder-1p5m":
        import numpy as np
        folder = ART / "outputs/phasecoder-1p5m-retrain-20261202/train"
        state = json.loads((folder / "state.json").read_bytes())
        last = next(c for c in state["checkpoints"] if c["tag"] == state["final"])
        paths = [folder / last["params"]]
        with np.load(paths[0], allow_pickle=False) as arrays:
            names = arrays["__names__"]
            assert len(names) == len(arrays.files) - 1
            counts = {"encoder": sum(arrays[k].size for k in arrays.files if k != "__names__")}
    else:
        components, paths = load_components(name)
        counts = {k: sum(p.numel() for p in module.parameters()) for k, module in components.items()}
    files = {str(p.relative_to(ART)): p.stat().st_size for p in paths}
    return {"model": name, "interpreter": sys.executable, "components": counts, "parameters": sum(counts.values()),
            "files_bytes": files, "checkpoint_bytes": sum(files.values())}


if __name__ == "__main__":
    name = sys.argv[1]
    with tempfile.TemporaryDirectory() as temp:
        os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", PYANNOTE_METRICS_ENABLED="0",
                          HF_MODULES_CACHE=temp, HF_HUB_CACHE=str(ART / "hub"))
        receipt = measure(name)
    path = HERE / ("size-" + name + ".json")
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(name, receipt["parameters"], receipt["checkpoint_bytes"])
