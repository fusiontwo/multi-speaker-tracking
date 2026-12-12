"""Isolate the published packed Whisper computation on the capped Movies recording."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoProcessor, WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder
from moss_transcribe_diarize.inference_utils import build_transcription_messages, prepare_inputs


base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
evidence=base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def comparison(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    delta=(a.float()-b.float()).abs()
    return dict(values=a.numel(),changed=int(torch.count_nonzero(a!=b)),maximum_absolute=float(delta.max()),
                mean_absolute=float(delta.mean()),huggingface_sha256=digest(a),packed_sha256=digest(b))


def packed_class():
    lock=read(evidence/'moss-serving-ci-sources.json')
    name='sglang_omni/models/moss_transcribe_diarize/whisper_encoder.py'
    path=root/'src'/('sglang-omni-'+lock['revision'][:12])/name
    assert sha(path)==lock['implementation'][name]
    # All SGLang imports in this file are type annotations. Execute the verified class unchanged.
    tree=ast.parse(path.read_bytes())
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) or isinstance(n,ast.ImportFrom) and n.module=='__future__']
    assert len(nodes)==2 and nodes[-1].name=='PackedWhisperEncoder'
    namespace={'F':F,'torch':torch}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['PackedWhisperEncoder'],sha(path)


@torch.inference_mode()
def run(device):
    model_dir=root/'models/moss'
    package=read(base/'locks/hub.json')['moss']
    filename='model-00000-of-00001.safetensors'
    checkpoint=model_dir/filename
    assert sha(checkpoint)==package['files'][filename]['sha256']
    config=WhisperConfig(**read(model_dir/'config.json')['audio_config'])
    config._attn_implementation='sdpa'
    with torch.device('meta'):
        hf=WhisperEncoder(config)
    prefix='model.whisper_encoder.'
    with safe_open(checkpoint,framework='pt',device='cpu') as weights:
        state={k[len(prefix):]:weights.get_tensor(k) for k in weights.keys() if k.startswith(prefix)}
    hf.load_state_dict(state,strict=True,assign=True)
    hf=hf.eval().to(device=device,dtype=torch.bfloat16)
    processor=AutoProcessor.from_pretrained(model_dir,trust_remote_code=True,local_files_only=True)
    clip=root/'data/moss-movies/validation/audio/val_000145.flac'
    verified=read(evidence/'moss-movies-serving-tokens-pilot.json')['rows'][clip.stem]
    assert sha(clip)==verified['source_sha256'] and verified['equal']
    prompt=read(base/'locks/moss-paper-prompts.json')['prompts']['movies']
    data=prepare_inputs(processor,build_transcription_messages(str(clip),prompt=prompt),device=torch.device('cpu'))
    assert digest(data['input_ids'])==verified['hf_ids_sha256']
    expected=next(r for r in read(evidence/'moss-movies-features-cpu.json')['rows'] if r['id']==clip.stem)
    assert digest(data['input_features'])==expected['serving_reference_sha256']
    features=data['input_features'].to(device,torch.bfloat16)
    valid=int(data['audio_feature_lengths'].sum())*processor.audio_merge_size
    packed_layers=[]
    reference=[]
    handles=[]
    for layer in hf.layers:
        att=layer.self_attn
        assert att.k_proj.bias is None
        qkv=SimpleNamespace(weight=torch.cat([p.weight for p in (att.q_proj,att.k_proj,att.v_proj)]),
                            bias=torch.cat([att.q_proj.bias,torch.zeros_like(att.q_proj.bias),att.v_proj.bias]))
        packed_attention=SimpleNamespace(qkv_proj=qkv,num_heads=att.num_heads,head_dim=att.head_dim,out_proj=att.out_proj)
        packed_layers.append(SimpleNamespace(self_attn=packed_attention,self_attn_layer_norm=layer.self_attn_layer_norm,
                             final_layer_norm=layer.final_layer_norm,activation_fn=layer.activation_fn,fc1=layer.fc1,fc2=layer.fc2))
        handles.append(layer.register_forward_pre_hook(lambda _,args: reference.append(args[0].detach())))
    ordinary=hf(features,return_dict=True).last_hidden_state
    for handle in handles:handle.remove()
    assert len(reference)==len(hf.layers)
    implementation,source_hash=packed_class()
    packed=implementation(SimpleNamespace(conv1=hf.conv1,conv2=hf.conv2,embed_positions=hf.embed_positions,
                                          layers=packed_layers,layer_norm=hf.layer_norm))
    forward=packed.layer_forward
    boundaries=[]
    def observed(layer,x):
        boundaries.append(comparison(reference[len(boundaries)],x))
        return forward(layer,x)
    packed.layer_forward=observed
    computed=packed(features,torch.arange(config.max_source_positions,device=device),None)
    raw=root/'outputs'/('moss-movies-packed-encoder-'+device)
    raw.mkdir(exist_ok=True)
    output=raw/'valid-embeddings.npz'
    np.savez_compressed(output,huggingface=ordinary[:,:valid].cpu().contiguous().view(torch.uint16).numpy(),
                        packed=computed[:,:valid].cpu().contiguous().view(torch.uint16).numpy())
    report=dict(clip=clip.stem,source_sha256=sha(clip),checkpoint_revision=package['revision'],
                checkpoint_sha256=package['files'][filename]['sha256'],packed_implementation_sha256=source_hash,
                device=device,torch=str(torch.__version__),dtype='bfloat16',prompt_ids_sha256=verified['hf_ids_sha256'],
                feature_sha256=digest(features),valid_steps=valid,pre_layer=boundaries,
                final=comparison(ordinary,computed),final_valid=comparison(ordinary[:,:valid],computed[:,:valid]),
                saved_valid_sha256=sha(output),scope='Same BF16 Whisper weights and CPU-derived log-mels. Component control, without the SGLang scheduler or language decoder.')
    (evidence/('moss-movies-packed-encoder-'+device+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print('first changed layer input',next((i for i,x in enumerate(boundaries) if x['changed']),None),report['final_valid'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device',choices=('cpu','cuda'))
    run(parser.parse_args().device)
