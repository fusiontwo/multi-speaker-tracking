"""Run the publisher's greedy 0.9B transcription on an original audio recording."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from moss_transcribe_diarize.inference_utils import build_transcription_messages, generate_transcription, resolve_device
from moss_transcribe_diarize import parse_transcript

class ReleaseDecoder:
    def __init__(self, device='auto'):
        base=Path(__file__).resolve().parents[1]
        root=(base/'.artifacts').resolve()
        self.prompts=json.loads((base/'locks/moss-paper-prompts.json').read_text())['prompts']
        self.runtime=dict(python=sys.executable,checkpoint=json.loads((base/'locks/hub.json').read_text())['moss']['revision'],
                          transformers=importlib.metadata.version('transformers'),torch=torch.__version__)
        snapshot=str(root/'models/moss')
        self.device=resolve_device(device)
        if fraction := os.environ.get('MOSS_CUDA_MEMORY_FRACTION'):
            assert self.device.type == 'cuda' and 0 < float(fraction) <= 1
            torch.cuda.set_per_process_memory_fraction(float(fraction))
        self.dtype=torch.bfloat16 if self.device.type=='cuda' else torch.float32
        self.model=AutoModelForCausalLM.from_pretrained(snapshot,trust_remote_code=True,
            dtype='auto',attn_implementation='sdpa').to(dtype=self.dtype).to(self.device).eval()
        self.processor=AutoProcessor.from_pretrained(snapshot,trust_remote_code=True)

    def transcribe(self,wav,max_new_tokens,prompt_name='timestamps'):
        prompt=self.prompts[prompt_name]
        messages=build_transcription_messages(str(wav.resolve()),prompt=prompt)
        if self.device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        result=generate_transcription(self.model,self.processor,messages,max_new_tokens=max_new_tokens,
            do_sample=False,device=self.device,dtype=self.dtype)
        with wav.open('rb') as stream:audio_hash=hashlib.file_digest(stream,'sha256').hexdigest()
        runtime=dict(self.runtime,device=str(self.device),dtype=str(self.dtype))
        if self.device.type=='cuda':
            runtime['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated(self.device)
        return dict(raw_text=result['text'],runtime=runtime,input_sha256=audio_hash,
                    generation=dict(prompt=prompt_name,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                    do_sample=False,max_new_tokens=max_new_tokens,prompt_tokens=result['prompt_len'],
                                    generated_tokens=result['generated_tokens']),segments=[
            dict(start=s.start,end=s.end,speaker=s.speaker,text=s.text) for s in parse_transcript(result['text'])])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('wav',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--max-new-tokens',type=int,default=2048)
    args=parser.parse_args()
    out=ReleaseDecoder().transcribe(args.wav,args.max_new_tokens)
    with args.output.open('x') as f:
        json.dump(out,f,ensure_ascii=False,indent=2)
    args.output.with_suffix('.txt').write_text(out['raw_text'])
    print(out['raw_text'])
