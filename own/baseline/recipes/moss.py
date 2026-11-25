"""Run the publisher's greedy 0.9B transcription on an original audio recording."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from moss_transcribe_diarize.inference_utils import build_transcription_messages, generate_transcription, resolve_device
from moss_transcribe_diarize import parse_transcript

class ReleaseDecoder:
    def __init__(self, device='auto'):
        root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
        snapshot=str(root/'models/moss')
        self.device=resolve_device(device)
        self.dtype=torch.bfloat16 if self.device.type=='cuda' else torch.float32
        self.model=AutoModelForCausalLM.from_pretrained(snapshot,trust_remote_code=True,
            dtype='auto',attn_implementation='sdpa').to(dtype=self.dtype).to(self.device).eval()
        self.processor=AutoProcessor.from_pretrained(snapshot,trust_remote_code=True)

    def transcribe(self,wav,max_new_tokens):
        messages=build_transcription_messages(str(wav.resolve()))
        result=generate_transcription(self.model,self.processor,messages,max_new_tokens=max_new_tokens,
            do_sample=False,device=self.device,dtype=self.dtype)
        return dict(raw_text=result['text'],segments=[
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
