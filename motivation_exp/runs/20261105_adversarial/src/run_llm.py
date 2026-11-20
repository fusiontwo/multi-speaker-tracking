"""Local context ranking only. Label file never read. Conditional YES/NO logits are not calibrated probabilities."""
import json,time,os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
R=Path(__file__).resolve().parents[1];P=Path(os.environ.get('RESEARCH_LLM_MODEL',str(R/'data/models/Qwen3-4B')));o=R/'results'/os.environ.get('RESEARCH_LLM_OUT','llm');o.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(20261105);rng=np.random.default_rng(20261105)
t=time.perf_counter();tok=AutoTokenizer.from_pretrained(P);model=AutoModelForCausalLM.from_pretrained(P,torch_dtype=torch.float16,device_map='cuda',attn_implementation='sdpa');load_time=time.perf_counter()-t
rows=json.loads((R/'data/candidate_inputs.json').read_text());yes=tok.encode('YES',add_special_tokens=False);no=tok.encode('NO',add_special_tokens=False);assert len(yes)==len(no)==1
for i,row in enumerate(rows):
 dest=o/f'{row["id"]}.json'
 if dest.exists():continue
 results={}
 for variant in ['context_only','acoustic_context','shuffled_context','wrong_context','hallucinated_context']:
  ctx=json.loads(json.dumps(row['context']))
  if variant=='shuffled_context':
   texts=[q['text'] for q in ctx];rng.shuffle(texts)
   for q,txt in zip(ctx,texts):q['text']=txt
  if variant=='wrong_context':
   alternatives=[q for q in rows if q['meeting']!=row['meeting']];ctx=alternatives[i%len(alternatives)]['context']
  if variant=='hallucinated_context':ctx.append(dict(start=row['start'],end=row['end'],speaker='unverified',text='Yes, that is right.'))
  payload=dict(target_window=[row['start'],row['end']],predicted_transcript=ctx)
  if variant!='context_only':payload['acoustic_summary']=dict(zip(['baseline_speech_fraction','channel_union_speech_fraction','unexplained_speech_fraction','channel_disagreement','log10_mean_power'],row['features']))
  prompt='Decide whether this time window deserves re-listening to recover speech omitted from the predicted transcript. Speech and speakers may overlap. A conversational gap alone is not proof of missing speech; silence is possible. Use only supplied evidence. Reply YES or NO.\n'+json.dumps(payload)
  text=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  t=time.perf_counter();encoded=tok(text,return_tensors='pt',truncation=True,max_length=1536).to('cuda')
  with torch.inference_mode():logits=model(**encoded).logits[0,-1,[yes[0],no[0]]].float();prob=torch.softmax(logits,dim=0)[0].item()
  torch.cuda.synchronize();elapsed=time.perf_counter()-t
  results[variant]=dict(score=prob,seconds=elapsed,input_tokens=int(encoded['input_ids'].shape[1]),output_tokens=0,scoring='conditional next-token YES/NO likelihood; no generated transcript',prompt=prompt)
 dest.write_text(json.dumps(dict(id=row['id'],results=results),indent=2))
 if i%20==0:print('LLM',i,len(rows),flush=True)
(o/'metadata.json').write_text(json.dumps(dict(model=str(P),load_seconds=load_time,thinking=False,peak_memory_bytes=torch.cuda.max_memory_allocated(),seed=20261105),indent=2))
