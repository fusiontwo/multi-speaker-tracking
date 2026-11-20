"""Official DiCoW generation with segment text; no attention-based word timing."""
import json,time,sys,types,importlib
from pathlib import Path
import torch
import soundfile as sf
from transformers import AutoTokenizer,AutoFeatureExtractor
R=Path(__file__).resolve().parents[1];P=R/'data/models/DiCoW_v3_3_large';out=R/'results/lexical_dicow';out.mkdir(exist_ok=True);torch.set_num_threads(4);torch.manual_seed(20261105)
pkg=types.ModuleType('dicow_checkpoint');pkg.__path__=[str(P)];sys.modules['dicow_checkpoint']=pkg
DiCoW=importlib.import_module('dicow_checkpoint.modeling_dicow').DiCoWForConditionalGeneration
tok=AutoTokenizer.from_pretrained(P);fe=AutoFeatureExtractor.from_pretrained(P);tok.upper_cased_tokens={};vocab=tok.get_vocab()
for token,index in vocab.items():
 if not token:continue
 lower=token[0]+token[1].lower()+token[2:] if token[0]=='Ġ' and len(token)>1 else token[0].lower()+token[1:]
 if lower!=token and lower in vocab:tok.upper_cased_tokens[vocab[lower]]=index
model=DiCoW.from_pretrained(P,torch_dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval();model.set_tokenizer(tok)
for s in json.loads((R/'data/lexical_scenes.json').read_text()):
 p=out/f'{s["id"]}.json'
 if p.exists():continue
 x,sr=sf.read(s['audio'],dtype='float32',always_2d=True);t=time.perf_counter();inputs=fe(x[:,0],sampling_rate=sr,return_tensors='pt',truncation=False,padding='longest',return_attention_mask=True)
 nf=inputs['input_features'].shape[-1]//2;diar=s['predicted_diar'];speakers=sorted({q['speaker'] for q in diar});act=torch.zeros(len(speakers),nf)
 for q in diar:act[speakers.index(q['speaker']),max(0,round(q['start']*50)):min(nf,round(q['end']*50))]=1
 streams={}
 for k,sp in enumerate(speakers):
  others=[j for j in range(len(speakers)) if j!=k];sil=(1-act).prod(0);alone=(1-act[others]).prod(0);target=act[k]*alone;non=(1-act[k])*(1-alone);overlap=act[k]-target;mask=torch.stack([sil,target,non,overlap])[None].to('cuda',dtype=torch.float16)
  with torch.inference_mode():tokens=model.generate(input_features=inputs['input_features'].to('cuda',dtype=torch.float16),attention_mask=inputs['attention_mask'].to('cuda'),stno_mask=mask,return_timestamps=True,num_beams=1,language='en',task='transcribe',condition_on_prev_tokens=False)
  text=tok.batch_decode(tokens,skip_special_tokens=True,decode_with_timestamps=False)[0];streams[sp]=[dict(start=0,text=text)]
 torch.cuda.synchronize();seconds=time.perf_counter()-t+s['predicted_diar_seconds'];p.write_text(json.dumps(dict(scene=s['id'],streams=streams,seconds=seconds,peak_cuda_bytes=torch.cuda.max_memory_allocated(),model='DiCoW_v3_3_large, channel0, greedy, native text generation, no custom alignment patch'),indent=2));print('LEXICAL DICOW',s['id'],seconds,flush=True)
