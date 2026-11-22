"""Original SAM-Audio-large, float32, with CPU-resident transformer weights.

Only placement/loading differs. The official one-candidate, no-predicted-span
text path does not call external rankers/span models; their official optional
configuration values are None. All main checkpoint tensors, including unused
vision weights, are loaded. This is a disclosed local SAM configuration: the
RAISE paper does not publish its variant or span/reranking settings.
"""
from collections import Counter
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluation.io import digest
from .backends import AudioClip


def load_original(path, device='cuda', verify_transformer=False):
    from accelerate import cpu_offload
    from huggingface_hub import hf_hub_download
    from sam_audio import SAMAudio, SAMAudioProcessor
    from sam_audio.model.config import SAMAudioConfig

    path = Path(path)
    original = json.loads((path/'config.json').read_text())
    config = {**original, 'visual_ranker': None, 'text_ranker': None, 'span_predictor': None}
    text_revision='a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1'
    text_assets={name:Path(hf_hub_download('t5-base',name,revision=text_revision,local_files_only=True))
        for name in ['config.json','model.safetensors','tokenizer.json','spiece.model']}
    if original['text_encoder']['name']!='t5-base':
        raise ValueError('Unexpected upstream text encoder; do not substitute the pinned model')
    config['text_encoder']={**original['text_encoder'],'name':str(text_assets['config.json'].parent)}
    model = SAMAudio(SAMAudioConfig(**config)).eval()
    state = torch.load(path/'checkpoint.pt', weights_only=True, map_location='cpu', mmap=True)
    expected = model.state_dict()
    unexpected = sorted(set(state)-set(expected))
    missing = sorted(set(expected)-set(state))
    # T5 is fetched by the original constructor, intentionally absent upstream.
    if unexpected or any(not key.startswith('text_encoder.') for key in missing):
        raise ValueError(f'Original checkpoint coverage mismatch: {unexpected=}, {missing=}')
    model.load_state_dict(state, strict=True)
    info = dict(checkpoint_tensors=len(state), checkpoint_elements=sum(t.numel() for t in state.values()),
        checkpoint_dtypes=dict(Counter(str(t.dtype) for t in state.values())),
        model_parameters=sum(p.numel() for p in model.parameters()),
        separately_pretrained_missing_keys=missing, checkpoint_sha256=digest(path/'checkpoint.pt'),
        config_sha256=digest(path/'config.json'), config_overrides={k:None for k in ('visual_ranker','text_ranker','span_predictor')},
        override_reason='Official text-only separate defaults: reranking_candidates=1, predict_spans=False; those external modules are never called.',
        dtype='float32; no quantization or autocast', placement='codec/T5/small conditioning modules on GPU; original DiT weights CPU-offloaded per original block',
        official_ode={'method':'midpoint','options':{'step_size':2/32}})
    info['text_encoder']=dict(repo='t5-base',revision=text_revision,
        assets={name:dict(path=str(p),sha256=digest(p)) for name,p in text_assets.items()},
        placement_only_path_override='Original t5-base resolved to pinned local snapshot; no encoder substitution')
    del state, expected
    gc.collect()
    parity = None
    if verify_transformer:
        generator = torch.Generator().manual_seed(2026)
        dim = original['transformer']['dim']
        inputs = dict(x=torch.randn(1,4,dim,generator=generator),time=torch.tensor([.4]),
            memory=torch.randn(1,3,dim,generator=generator),padding_mask=torch.ones(1,4,dtype=torch.bool),
            memory_padding_mask=torch.ones(1,3,dtype=torch.bool))
        with torch.inference_mode():
            expected_output = model.transformer(**inputs)
        parity = (inputs,expected_output)
    if device != 'cpu':
        # Keep the original codec together: its legacy weight-norm pre-hooks
        # read parameters before per-submodule Accelerate hooks would run.
        for name in ('audio_codec','text_encoder','proj','align_masked_video','embed_anchors','memory_proj','timestep_emb'):
            getattr(model,name).to(device)
        cpu_offload(model.transformer,execution_device=torch.device(device),offload_buffers=False,
                    preload_module_classes=['DiTBlock'])
    if parity is not None:
        inputs,expected_output = parity
        with torch.inference_mode():
            observed = model.transformer(**{k:v.to(device) for k,v in inputs.items()}).cpu()
        delta = float((expected_output-observed).abs().max())
        torch.testing.assert_close(observed,expected_output,rtol=5e-4,atol=5e-4)
        info['full_original_DiT_cpu_vs_offloaded_parity'] = dict(max_absolute_error=delta,
            rtol=5e-4,atol=5e-4,shape=list(observed.shape),scope='All original layers and weights; small software input, no quality claim')
    return model,SAMAudioProcessor.from_pretrained(str(path)),info


class OffloadedSAMExtractor:
    def __init__(self,path,device='cuda',verify_transformer=False):
        self.path,self.device,self.verify_transformer = path,device,verify_transformer
        self.last_evidence = None
        self.last_residual = None

    def __call__(self,audio,description):
        begin = time.perf_counter()
        model = None
        try:
            model,processor,info = load_original(self.path,self.device,self.verify_transformer)
            rate = processor.audio_sampling_rate
            waveform = torch.from_numpy(audio.mono(rate))[None]
            batch = processor(audios=[waveform],descriptions=[description]).to(self.device)
            with torch.inference_mode():
                result = model.separate(batch,predict_spans=False,reranking_candidates=1)
            if len(result.target)!=1 or len(result.residual)!=1:
                raise ValueError('Unexpected original SAM batch output')
            target = result.target[0].detach().cpu().numpy().reshape(-1)
            residual = result.residual[0].detach().cpu().numpy().reshape(-1)
            if not np.isfinite(target).all() or not np.isfinite(residual).all():
                raise ValueError('Non-finite original extraction')
            # The official codec returns hop-padded waveforms. Keep the complete
            # output, with measured input/output extent disclosed to the caller.
            info.update(input_samples=waveform.shape[-1],output_samples=len(target),sample_rate=rate,
                output_padding_samples=len(target)-waveform.shape[-1],runtime_seconds_including_model_load=time.perf_counter()-begin)
            if len(target)<waveform.shape[-1]:
                raise ValueError('Original extractor truncated input')
            self.last_evidence=info
            self.last_residual=AudioClip(residual,rate)
            return AudioClip(target,rate)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
