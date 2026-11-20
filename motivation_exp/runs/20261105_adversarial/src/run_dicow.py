"""Public DiCoW target ASR with frozen predicted DiariZen activity, channel 0."""
import json,time,sys,resource,types,importlib,inspect
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer,AutoFeatureExtractor,AutoModelForSpeechSeq2Seq
R=Path(__file__).resolve().parents[1];P=R/'data/models/DiCoW_v3_3_large';out=R/'results/dicow_v2';out.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(20261105)
tok=AutoTokenizer.from_pretrained(P);fe=AutoFeatureExtractor.from_pretrained(P)
tok.upper_cased_tokens={};vocab=tok.get_vocab()
for token,index in vocab.items():
 if not token:continue
 lower=token[0]+token[1].lower()+token[2:] if token[0]=='Ġ' and len(token)>1 else token[0].lower()+token[1:]
 if lower!=token and lower in vocab:tok.upper_cased_tokens[vocab[lower]]=index
package=types.ModuleType('dicow_checkpoint');package.__path__=[str(P)];sys.modules['dicow_checkpoint']=package
DiCoW=importlib.import_module('dicow_checkpoint.modeling_dicow').DiCoWForConditionalGeneration
t=time.perf_counter();model=DiCoW.from_pretrained(P,torch_dtype=torch.float16,attn_implementation='eager').to('cuda').eval();model.set_tokenizer(tok);loadsec=time.perf_counter()-t
# Official custom greedy loop does not forward the generation attention flag.
# Config flag enables the same attention outputs required for token alignment.
model.config.output_attentions=True
# Preserve native generation records for word scoring instead of the repository's
# display-only timestamp rewrite. Repair omitted slice metadata in fallback branch.
retrieve=model._retrieve_segment;retrieve_sig=inspect.signature(retrieve)
def aligned_retrieve(*args,**kwargs):
 bound=retrieve_sig.bind(*args,**kwargs).arguments;segments,offset=retrieve(*args,**kwargs)
 for seg in segments:
  if 'idxs' not in seg:
   a=bound['decoder_input_ids'].shape[-1];z=a+len(seg['tokens']);seg['idxs']=(a,z)
   if bound['return_token_timestamps']:seg['token_timestamps']=seg['result']['token_timestamps'][a:z]+bound['time_offset'][bound['prev_idx']]
 return segments,offset
model._retrieve_segment=aligned_retrieve
model._fix_timestamps_from_segmentation=lambda result:result
for s in json.loads((R/'data/scenes.json').read_text()):
 p=out/f'{s["id"]}.json'
 if p.exists():continue
 d=json.loads((R/f'results/diarizen/{s["id"]}.json').read_text());diar=d['diar'];speakers=sorted({q['speaker'] for q in diar});x,sr=sf.read(s['audio'],dtype='float32',always_2d=True)
 t=time.perf_counter();features=fe(x[:,0],sampling_rate=sr,return_tensors='pt',truncation=False,padding='longest',return_attention_mask=True)
 nf=features['input_features'].shape[-1]//2;activity=torch.zeros(len(speakers),nf)
 for q in diar:activity[speakers.index(q['speaker']),max(0,round(q['start']*50)):min(nf,round(q['end']*50))]=1
 featuresec=time.perf_counter()-t;outputs=[]
 for k,sp in enumerate(speakers):
  others=[j for j in range(len(speakers)) if j!=k];sil=(1-activity).prod(0);alone=(1-activity[others]).prod(0);target=activity[k]*alone;non=(1-activity[k])*(1-alone);overlap=activity[k]-target;mask=torch.stack([sil,target,non,overlap])[None].to('cuda',dtype=torch.float16)
  t=time.perf_counter()
  with torch.inference_mode():
   generated=model.generate(input_features=features['input_features'].to('cuda',dtype=torch.float16),attention_mask=features['attention_mask'].to('cuda'),stno_mask=mask,return_timestamps=True,return_token_timestamps=True,return_dict_in_generate=True,num_beams=1,language='en',task='transcribe',condition_on_prev_tokens=False)
  torch.cuda.synchronize();sec=time.perf_counter()-t
  seq=generated['sequences'].detach().cpu();text=tok.batch_decode(seq,decode_with_timestamps=True,skip_special_tokens=True)[0]
  words=[];segment_records=[]
  for seg in generated['segments'][0]:
   tokens=seg['tokens'].detach().cpu()[None];ts=seg['token_timestamps'].detach().cpu()[None];assert tokens.shape==ts.shape
   _,extra=tok._decode_asr([dict(tokens=tokens,token_timestamps=ts)],return_timestamps='word',return_language=False,time_precision=.02)
   segment_records.append(dict(start=float(seg['start']),end=float(seg['end']),tokens=tokens.tolist(),token_timestamps=ts.tolist(),text=tok.decode(tokens[0],skip_special_tokens=True)))
   for chunk in extra['chunks']:
    a,z=chunk['timestamp']
    if a is None or z is None:continue
    words.append(dict(start=float(a),end=float(z),word=chunk['text'].strip(),speaker=sp))
  outputs.append(dict(speaker=sp,text=text,words=words,seconds=sec,segment_records=segment_records));print('DICOW',s['id'],sp,sec,flush=True)
 p.write_text(json.dumps(dict(scene=s['id'],diar=diar,outputs=outputs,words=[w for q in outputs for w in q['words']],seconds=d['seconds']+featuresec+sum(q['seconds'] for q in outputs),feature_seconds=featuresec,model='BUT-FIT/DiCoW_v3_3_large',channel=0,asr_beam=1,oracle=False,peak_cuda_bytes=torch.cuda.max_memory_allocated(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
(out/'metadata.json').write_text(json.dumps(dict(model_load_seconds=loadsec,implementation='official custom model; eager attention for word timestamps; predicted DiariZen activity; greedy decoding',checkpoint=str(P)),indent=2))
