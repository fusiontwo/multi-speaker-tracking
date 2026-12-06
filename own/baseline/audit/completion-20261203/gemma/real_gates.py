"""Verify actual licensed tensor inventory then run the PhaseCoder audio/spatial/LLM route."""
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / ".artifacts"
REV = "c1221e9c62e34a43ab7ffacd1be0ea71f126ef10"
OUT = ART / "outputs/phasecoder-llm-20261202"
SNAP = OUT / "model" / ("gemma-3n-E4B-it@" + REV)
sys.path[:0] = [str(ART/"env/gemma-e4b-vision-overlay"),str(HERE),str(OUT/"scripts")]


def save(name, data):
    path = HERE / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def inventory():
    import pllm_gemma_run as driver
    assert driver.revision(SNAP) == REV
    receipt = json.loads((SNAP/"licensed-snapshot.json").read_bytes())
    index = json.loads((SNAP/"model.safetensors.index.json").read_bytes())["weight_map"]
    tensors = {}
    for name, item in receipt["files"].items():
        assert digest(SNAP/name) == item["sha256"]
        if not name.endswith(".safetensors"):
            continue
        with (SNAP/name).open("rb") as stream:
            size, = struct.unpack("<Q",stream.read(8))
            header = json.loads(stream.read(size))
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            assert key not in tensors and index[key] == name
            tensors[key] = dict(shape=meta["shape"],dtype=meta["dtype"],elements=math.prod(meta["shape"]))
    assert set(tensors) == set(index)
    config = json.loads((SNAP/"config.json").read_bytes())
    assert config["model_type"] == "gemma3n"
    groups = {}
    for name,item in tensors.items():
        group = ".".join(name.split(".")[:2])
        groups[group] = groups.get(group,0) + item["elements"]
    save("weights.json",dict(revision=REV,snapshot_sha256=digest(SNAP/"licensed-snapshot.json"),
         shards={k:v["sha256"] for k,v in receipt["files"].items() if k.endswith(".safetensors")},
         tensor_count=len(tensors),stored_elements=sum(groups.values()),groups=groups,
         audio_config=config["audio_config"],vision_config=config["vision_config"],text_config=config["text_config"]))
    return groups


def gates():
    import torch
    import timm
    import torchvision
    import pllm_gemma3n_licensed as G
    from transformers import AutoConfig
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261202)
    start = time.monotonic()
    base, tok, fe, ids = G.load_backbone(str(SNAP),"cpu",False)
    base.eval()
    conf = AutoConfig.from_pretrained(SNAP,local_files_only=True)
    assert conf.audio_token_id == 262273 and conf.boa_token_id == 256000 and conf.eoa_token_id == 262272
    assert len(set(ids.values())) == len(ids) and ids["bsa"] != ids["esa"]
    vision_count = sum(p.numel() for p in base.model.vision_tower.parameters())
    assert vision_count > 0
    pre_count = sum(p.numel() for p in base.parameters())
    bundle = G.SpatialGemma3n(base,lora=True)
    lm = base.model.language_model
    trainables = {key:p for key,p in base.named_parameters() if p.requires_grad}
    assert trainables and all("lora_" in key for key in trainables)
    for p in trainables.values():
        p.data = p.data.float()
    lora_count = sum(p.numel() for p in trainables.values())
    modules = sorted(k.split(".lora_A.")[0] for k in trainables if ".lora_A." in k)
    assert len(modules) == 7 * conf.text_config.num_hidden_layers
    store = G.Store("train")
    sid,q = next((sid,q) for sid,scene in store.scenes.items() for q in scene["qa"] if q["task"]=="T1")
    spatial = store.spatial(sid)[None]
    assert spatial.shape == (1,188,256)
    mono = store.dry_mono(sid)
    f,m = G.features(fe,mono)
    prompt,ans = G.encode_example(tok,ids,G.C.PROMPTS["T1"]["system"],q["user"],q["answer"])
    i = prompt.index(ids["bsa"])
    seq = [ids["bsa"]] + [G.SPATIAL_PH]*188 + [ids["esa"],conf.boa_token_id] + [conf.audio_token_id]*188 + [conf.eoa_token_id]
    assert prompt[i:i+len(seq)] == seq and prompt.count(G.SPATIAL_PH)==188 and prompt.count(conf.audio_token_id)==188
    x = torch.tensor([prompt+ans])
    mask = torch.ones_like(x)
    pos = mask.cumsum(1)-1
    labels = torch.full_like(x,-100)
    labels[:,len(prompt):] = x[:,len(prompt):]
    assert len(ans)>0 and labels.ne(-100).sum().item()==len(ans)
    receipt = dict(revision=REV,actual_base_parameters=pre_count,vision_parameters=vision_count,
                   audio_parameters=sum(p.numel() for p in base.model.audio_tower.parameters()),
                   language_lora_modules=modules,lora_parameters=lora_count,
                   projector_shapes=[list(p.shape) for p in bundle.proj.parameters()],
                   training_scene=sid,spatial_sha256=hashlib.sha256(spatial.numpy().tobytes()).hexdigest(),
                   mono_sha256=hashlib.sha256(mono.tobytes()).hexdigest(),prompt_ids=prompt,answer_ids=ans,
                   token_ids=ids,position_first_last=[0,pos[0,-1].item()],masked_prompt_positions=len(prompt),
                   fbank_shape=list(f.shape),audio_mask_true=int(m.sum()),timm=timm.__version__,torchvision=torchvision.__version__,
                   checkpoint_loading_disagreements=0,weights_receipt_sha256=digest(HERE/"weights.json"))
    save("g1.json",receipt)
    def call(features):
        with torch.autocast("cpu",dtype=torch.bfloat16):
            return bundle.forward(x,mask,f.to(torch.bfloat16),m,features,labels=labels,position_ids=pos)
    with torch.inference_mode():
        bundle.model.eval()
        bundle.proj.eval()
        normal = call(spatial).logits[0,len(prompt)-1].float().clone()
        zero = call(torch.zeros_like(spatial)).logits[0,len(prompt)-1].float().clone()
        maximum = float((normal-zero).abs().max())
        assert maximum>0 and torch.isfinite(normal).all() and torch.isfinite(zero).all()
    lm.train()
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    bundle.proj.train()
    base.config.use_cache = False
    result = call(spatial)
    loss = result.loss
    assert torch.isfinite(loss)
    loss.backward()
    grads = {k:float(p.grad.norm()) if p.grad is not None else None for k,p in trainables.items()}
    project = {k:float(p.grad.norm()) if p.grad is not None else None for k,p in bundle.proj.named_parameters()}
    assert all(v is not None and math.isfinite(v) for v in grads.values())
    assert any(v>0 for k,v in grads.items() if ".lora_B." in k)
    assert all(v is not None and v>0 and math.isfinite(v) for v in project.values())
    assert all(p.grad is None for p in base.parameters() if not p.requires_grad)
    save("g2.json",dict(g1_sha256=digest(HERE/"g1.json"),loss=loss.item(),lora_gradient_norms=grads,
         projector_gradient_norms=project,zero_spatial_last_prompt_logit_max_delta=maximum,
         hook_calls=bundle.hook_calls,frozen_with_grad=0,optimizer_updates=0,device="cpu",elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    while not (SNAP/"licensed-snapshot.json").is_file():
        time.sleep(15)
    inventory()
    while True:
        line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
        if int(line.split()[1])*1024 >= 20*1024**3:
            break
        time.sleep(20)
    gates()
