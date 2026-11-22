"""Real RAISE backends. Prompts are explicit reconstructions, not author prompts.

Lazy loading/releasing supports sequential execution on small GPUs without
quantizing or replacing the paper's models. Each stage includes its load cost.
"""
from dataclasses import dataclass
import gc
import json
import os
import re
import urllib.request
import numpy as np
import torch
from scipy.signal import resample_poly
from math import gcd


@dataclass
class AudioClip:
    samples: np.ndarray  # [sample, channel] or mono
    sample_rate: int

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.samples, dtype=dtype)

    def mono(self, rate):
        x=np.asarray(self.samples,dtype=np.float32)
        if x.ndim==2:x=x.mean(axis=1)
        if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
            raise ValueError('Invalid audio clip')
        if rate!=self.sample_rate:
            factor=gcd(rate,self.sample_rate);x=resample_poly(x,rate//factor,self.sample_rate//factor)
        return x


class SemanticRouter:
    """Text-only gpt-4o-mini, no heuristic/local-model fallback."""
    def __init__(self, prompt, model='gpt-4o-mini'):
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('OPENAI_API_KEY is required for the paper router')
        self.prompt,self.model=prompt,model;self.last_usage=None;self.returned_model=None

    def __call__(self, question, choices):
        payload=dict(model=self.model,temperature=0,messages=[dict(role='system',content=self.prompt),
            dict(role='user',content=json.dumps(dict(question=question,choices=choices)))],
            response_format=dict(type='json_schema',json_schema=dict(name='route',strict=True,schema={
                'type':'object','properties':{'route':{'type':'string','enum':['DIRECT','IMAGINE','EXTRACT']}},
                'required':['route'],'additionalProperties':False})))
        req=urllib.request.Request('https://api.openai.com/v1/chat/completions',data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer '+os.environ['OPENAI_API_KEY'],'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as response:result=json.load(response)
        self.last_usage=result.get('usage');self.returned_model=result['model']
        route=json.loads(result['choices'][0]['message']['content'])['route']
        if route not in ('DIRECT','IMAGINE','EXTRACT'):raise ValueError('Invalid route')
        return route


class QwenAudio:
    def __init__(self, model_path, prompts, *, keep_loaded=False, gpu_memory='13GiB', cpu_memory='36GiB'):
        self.path=str(model_path);self.prompts=prompts;self.keep_loaded=keep_loaded
        self.gpu_memory=gpu_memory;self.cpu_memory=cpu_memory;self.model=None;self.processor=None
        self.calls=[]

    def _load(self):
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        if self.model is None:
            self.processor=AutoProcessor.from_pretrained(self.path,local_files_only=True)
            self.model=Qwen2AudioForConditionalGeneration.from_pretrained(self.path,local_files_only=True,
                dtype='auto',device_map='auto',max_memory={0:self.gpu_memory,'cpu':self.cpu_memory},
                attn_implementation='sdpa').eval()

    def unload(self):
        self.model=None;self.processor=None;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()

    def _call(self,clips,text,max_new_tokens=128):
        try:
            self._load();rate=self.processor.feature_extractor.sampling_rate
            audios=[clip.mono(rate) for clip in clips]
            if any(len(x)>30*rate for x in audios):
                raise ValueError('Qwen2-Audio frontend supports <=30s/clip; no silent truncation')
            content=[]
            for i in range(len(clips)):
                content.extend([dict(type='text',text='Input audio:' if i==0 else f'Reference {chr(64+i)}:'),
                                dict(type='audio',audio_url=f'clip_{i}.wav')])
            content.append(dict(type='text',text=text))
            messages=[dict(role='system',content='You are a helpful assistant.'),dict(role='user',content=content)]
            rendered=self.processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
            batch=self.processor(text=rendered,audio=audios,sampling_rate=rate,return_tensors='pt',padding=True)
            # Accelerate dispatch hooks handle CPU-offloaded layers.
            batch=batch.to(self.model.device)
            with torch.inference_mode():
                generated=self.model.generate(**batch,max_new_tokens=max_new_tokens,do_sample=False)
            answer=self.processor.batch_decode(generated[:,batch.input_ids.shape[1]:],skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0].strip()
            self.calls.append(dict(prompt=text,audio_count=len(clips),audio_samples=[len(x) for x in audios],
                sample_rate=rate,response=answer,max_new_tokens=max_new_tokens,do_sample=False,
                dtype=str(self.model.dtype),device_map={k:str(v) for k,v in self.model.hf_device_map.items()}))
            return answer
        finally:
            if not self.keep_loaded:self.unload()

    @staticmethod
    def options(question,choices):
        return question+'\n'+'\n'.join(f'{chr(65+i)}. {choice}' for i,choice in enumerate(choices))

    def answer(self,evidence,question,choices):
        prompt=self.prompts['answer']+'\n'+self.options(question,choices)
        output=self._call(evidence,prompt,max_new_tokens=32)
        match=re.fullmatch(r'\s*([A-Z])[.)]?\s*',output)
        if not match or ord(match[1])-65>=len(choices):
            # Retain invalid output; never use the answer key to repair it.
            return dict(choice=None,text=None,raw=output,valid=False)
        i=ord(match[1])-65
        return dict(choice=i,text=choices[i],raw=output,valid=True)

    def validate_candidates(self,audio,question,choices):
        output=self._call([audio],self.prompts['validate']+'\n'+self.options(question,choices))
        result=json.loads(output)
        if not isinstance(result,list) or len(result)!=len(choices):raise ValueError('Invalid candidate validation JSON')
        if any(x is not None and not isinstance(x,str) for x in result):raise ValueError('Invalid generation prompts')
        return result

    def describe_target(self,audio,question,choices):
        return self._call([audio],self.prompts['describe']+'\n'+self.options(question,choices))


class SAMExtractor:
    def __init__(self, model_path, *, predict_spans, reranking_candidates, device='cuda'):
        self.path=str(model_path);self.predict_spans=predict_spans
        self.reranking_candidates=reranking_candidates;self.device=device

    def __call__(self,audio,description):
        from sam_audio import SAMAudio, SAMAudioProcessor
        model=SAMAudio.from_pretrained(self.path).eval().to(self.device)
        processor=SAMAudioProcessor.from_pretrained(self.path)
        rate=processor.audio_sampling_rate
        try:
            waveform=torch.from_numpy(audio.mono(rate))[None]
            batch=processor(audios=[waveform],descriptions=[description]).to(self.device)
            with torch.inference_mode():
                result=model.separate(batch,predict_spans=self.predict_spans,
                    reranking_candidates=self.reranking_candidates)
            return AudioClip(result.target.detach().cpu().numpy().reshape(-1),rate)
        finally:
            del model;gc.collect();torch.cuda.empty_cache()


class AuditoryImagination:
    def __init__(self, config_path, checkpoint_path, *, seed=2026, device='cuda'):
        self.config_path=config_path;self.checkpoint_path=checkpoint_path;self.seed=seed;self.device=device

    def __call__(self,prompt,steps=50,guidance=7.,duration=5.):
        from stable_audio_tools.models.factory import create_model_from_config
        from stable_audio_tools.models.utils import load_ckpt_state_dict
        from stable_audio_tools.inference.generation import generate_diffusion_cond
        from pathlib import Path
        cfg=json.loads(Path(self.config_path).read_text());model=create_model_from_config(cfg)
        model.load_state_dict(load_ckpt_state_dict(self.checkpoint_path),strict=True)
        model=model.to(self.device).eval();rate=cfg['sample_rate']
        try:
            # Explicit choice: official configured sample_size; seconds_total=5;
            # retain first 5 seconds, as in the model's documented API.
            with torch.inference_mode():
                output=generate_diffusion_cond(model,steps=steps,cfg_scale=guidance,
                    conditioning=[dict(prompt=prompt,seconds_start=0,seconds_total=duration)],
                    sample_size=cfg['sample_size'],seed=self.seed,device=self.device,
                    sampler_type='dpmpp-3m-sde',sigma_min=.3,sigma_max=500)
            return AudioClip(output[0,:,:round(duration*rate)].detach().cpu().numpy().T,rate)
        finally:
            del model;gc.collect();torch.cuda.empty_cache()


def rms_energy(clip):
    """Explicit RMS convention; the RAISE paper does not define 'energy'."""
    return float(np.sqrt(np.mean(np.asarray(clip,dtype=np.float64)**2)))
