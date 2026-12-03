import json
import hashlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODALITY = "L"
INPUTS = {"text"}
EVAL_EXTRA = {"history"}

def parse(raw,profile):
    token=raw.strip()
    if token in profile: return token,"ok"
    return token, "invalid_id" if len(token)==1 and token.isalpha() else "invalid_format"

class Model:
    def __init__(self,cfg,base,data):
        torch.manual_seed(cfg["seed"])
        torch.set_num_threads(cfg["threads"])
        self.system=cfg["system"]
        self.tokenizer=AutoTokenizer.from_pretrained(base/"checkpoint",local_files_only=True)
        self.net=AutoModelForCausalLM.from_pretrained(base/"checkpoint",local_files_only=True,
                  torch_dtype=getattr(torch,cfg["dtype"]),attn_implementation="sdpa").eval().to(cfg["device"])
        if cfg["execution"]=="streamed_cuda":
            from streaming import StreamedBlock
            torch.cuda.manual_seed_all(cfg["seed"])
            torch.cuda.set_per_process_memory_fraction(cfg["cuda_memory_fraction"])
            for i,block in enumerate(self.net.model.layers):
                self.net.model.layers[i]=StreamedBlock(block,i,cfg["microbatch_tokens"])
        self.tokenizer.padding_side="left"
        self.gen=GenerationConfig(do_sample=cfg["do_sample"],temperature=cfg["temperature"],
            num_beams=cfg["num_beams"],max_new_tokens=cfg["max_new_tokens"],
            eos_token_id=self.net.generation_config.eos_token_id,pad_token_id=self.tokenizer.pad_token_id)

    def enroll(self,rows):
        profile={s:[r["text"] for r in rows if r["speaker"]==s] for s in sorted({r["speaker"] for r in rows})}
        return profile,profile

    def prompt(self,r,profile):
        payload=dict(enrollment=profile,previous_utterances=json.loads(r["history"]),current_utterance=r["text"])
        messages=[{"role":"system","content":self.system},{"role":"user","content":json.dumps(payload,ensure_ascii=False)}]
        return self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)

    @torch.inference_mode()
    def predict_batch(self,items):
        prompts=[self.prompt(r,profile) for r,profile in items]
        inputs=self.tokenizer(prompts,padding=True,add_special_tokens=False,return_tensors="pt")
        output=self.net.generate(**inputs,generation_config=self.gen,use_model_defaults=False)
        eos=self.gen.eos_token_id
        eos={eos} if isinstance(eos,int) else set(eos)
        results=[]
        for j,(_,profile) in enumerate(items):
            padded=output[j,inputs.input_ids.shape[1]:].tolist()
            end=next((i for i,t in enumerate(padded) if t in eos),len(padded))
            ids=padded[:end+1]
            raw=self.tokenizer.decode(padded[:end],skip_special_tokens=False)
            speaker,status=parse(raw,profile)
            results.append((speaker,status,{"response":raw,"generated_token_ids":ids,
                "prompt_sha256":hashlib.sha256(prompts[j].encode()).hexdigest()}))
        return results

    def predict(self,r,profile):
        return self.predict_batch([(r,profile)])[0]
