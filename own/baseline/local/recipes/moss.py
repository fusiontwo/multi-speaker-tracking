"""Run the publisher's greedy 0.9B transcription on an original audio recording."""
import argparse
from collections import deque
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from moss_transcribe_diarize.inference_utils import build_transcription_messages, generate_transcription, resolve_device
from moss_transcribe_diarize import parse_transcript
from moss_transcribe_diarize import inference_utils

def observe_generation(inputs, output, model_config):
    """Read the actual prompt, stopping token and budget after the release decoder returns."""
    ids = inputs['input_ids'].detach().cpu()
    prompt_length = int(inputs['attention_mask'][0].sum())
    assert ids.shape == (1, prompt_length) and output.shape[0] == 1
    returned = output[0].detach().cpu()
    assert torch.equal(ids[0], returned[:prompt_length])
    generated = returned[prompt_length:]
    config = inputs['generation_config']
    eos = config.eos_token_id
    eos_ids = [eos] if isinstance(eos,int) else list(eos or ())
    lengths = inputs['audio_feature_lengths'].detach().cpu().tolist()
    def digest(tokens):
        return hashlib.sha256(tokens.numpy().astype('<i8',copy=False).tobytes()).hexdigest()
    return dict(prompt_tokens=prompt_length, generated_tokens=len(generated),
                prompt_ids_i64le_sha256=digest(ids[0]), generated_ids_i64le_sha256=digest(generated),
                last_token_id=int(generated[-1]) if len(generated) else None,
                final_token_ids=generated[-8:].tolist(), eos_token_ids=eos_ids,
                max_new_tokens=config.max_new_tokens, max_position_embeddings=model_config.text_config.max_position_embeddings,
                audio_placeholder_tokens=int((ids == model_config.audio_token_id).sum()), audio_feature_lengths=lengths)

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

    def transcribe(self,wav,max_new_tokens,prompt_name='timestamps',expected_waveform=None,*,trace_terminal_logits=False):
        prompt=self.prompts[prompt_name]
        messages=build_transcription_messages(str(wav.resolve()),prompt=prompt)
        if self.device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        observed = {}
        waveform = {}
        load_audio = inference_utils.load_audio_item
        def trace_audio(audio,sampling_rate):
            samples=load_audio(audio,sampling_rate)
            assert not waveform and Path(audio)==wav.resolve() and sampling_rate==16000 and samples.dtype.name=='float32'
            waveform.update(frames=len(samples),f32le_sha256=hashlib.sha256(samples.astype('<f4',copy=False)).hexdigest())
            assert samples.ndim==1 and waveform==expected_waveform
            return samples
        generate = self.model.generate
        def traced_generate(**inputs):
            tail = deque(maxlen=8)
            calls = 0
            def observe_forward(module, args, output):
                nonlocal calls
                logits = output.logits
                assert logits.ndim==3 and logits.shape[0]==1
                last = logits[0,-1].detach()
                if logits.shape[1]>1:
                    last = last.clone()  # Release storage for earlier prefill positions.
                tail.append(last)
                calls += 1
            hook = self.model.register_forward_hook(observe_forward) if trace_terminal_logits else nullcontext()
            with hook:
                tokens = generate(**inputs)
            observed.update(observe_generation(inputs,tokens,self.model.config))
            if trace_terminal_logits:
                assert tail and calls==observed['generated_tokens']
                last=tail[-1]
                scores=last.float().cpu()
                assert torch.isfinite(scores).all()
                winner=int(scores.argmax())
                emitted=observed['last_token_id']
                values,indices=scores.topk(5)
                observed['terminal_forward']=dict(
                    calls=calls, source_dtype=str(last.dtype), vocabulary_size=len(scores), argmax_id=winner,
                    emitted_token_id=emitted, emitted_rank=1+int((scores>scores[emitted]).sum()),
                    emitted_probability=float(scores.softmax(0)[emitted]),
                    top_ids=indices.tolist(),top_logits=values.tolist(),
                    logits_f32le_sha256=hashlib.sha256(scores.numpy().astype('<f4',copy=False).tobytes()).hexdigest())
                # The release strips and detokenizes the output. Re-encoding its text can lose original token boundaries.
                generated=tokens[0,observed['prompt_tokens']:].detach().cpu().tolist()
                observed['generated_ids']=generated
                tail_scores=torch.stack(list(tail)).detach().float().cpu()
                eos=observed['eos_token_ids']
                observed['tail_forward']=[
                    dict(step=calls-len(tail)+i+1, emitted_token_id=token,
                         emitted_logit=float(row[token]), model_argmax_id=int(row.argmax()),
                         eos_ids=eos, eos_logits=row[eos].tolist())
                    for i,(row,token) in enumerate(zip(tail_scores,generated[-len(tail):],strict=True))]
            return tokens
        reader=patch.object(inference_utils,'load_audio_item',trace_audio) if expected_waveform else nullcontext()
        with reader,patch.object(self.model,'generate',traced_generate):
            result=generate_transcription(self.model,self.processor,messages,max_new_tokens=max_new_tokens,
                do_sample=False,device=self.device,dtype=self.dtype)
        assert (observed['prompt_tokens'],observed['generated_tokens'],observed['max_new_tokens']) == (
            result['prompt_len'],result['generated_tokens'],max_new_tokens)
        with wav.open('rb') as stream:audio_hash=hashlib.file_digest(stream,'sha256').hexdigest()
        runtime=dict(self.runtime,device=str(self.device),dtype=str(self.dtype))
        if self.device.type=='cuda':
            runtime['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated(self.device)
        if expected_waveform:
            assert waveform==expected_waveform
        return dict(raw_text=result['text'],runtime=runtime,input_sha256=audio_hash,**({'observed_waveform':waveform} if waveform else {}),
                    generation=dict(prompt=prompt_name,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                    do_sample=False,max_new_tokens=max_new_tokens,prompt_tokens=result['prompt_len'],
                                    generated_tokens=result['generated_tokens'],observed=observed),segments=[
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
