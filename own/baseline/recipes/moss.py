"""Run the publisher's greedy 0.9B transcription example on an audio recording."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from moss_transcribe_diarize.inference_utils import build_transcription_messages, generate_transcription, resolve_device
from moss_transcribe_diarize import parse_transcript

parser = argparse.ArgumentParser()
parser.add_argument('wav', type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--max-new-tokens', type=int, default=2048)
args = parser.parse_args()
root = (Path(__file__).resolve().parents[1] / '.artifacts').resolve()
snapshot = str(root/'models/moss')
device = resolve_device('auto')
dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
model = AutoModelForCausalLM.from_pretrained(snapshot, trust_remote_code=True,
    dtype='auto',attn_implementation='sdpa').to(dtype=dtype).to(device).eval()
processor = AutoProcessor.from_pretrained(snapshot,trust_remote_code=True)
messages = build_transcription_messages(str(args.wav.resolve()))
result = generate_transcription(model,processor,messages,max_new_tokens=args.max_new_tokens,do_sample=False,device=device,dtype=dtype)
args.output.with_suffix('.txt').write_text(result['text'])
out = {'raw_text':result['text'],'segments':[{'start':s.start,'end':s.end,'speaker':s.speaker,'text':s.text}
                                            for s in parse_transcript(result['text'])]}
with args.output.open('x') as f:
    json.dump(out,f,indent=2,ensure_ascii=False)
print(result['text'])
