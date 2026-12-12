import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier
from audio import read

MODALITY = "V"
INPUTS = {"channel"}

class Model:
    def __init__(self,cfg,base,data):
        torch.manual_seed(cfg["seed"])
        torch.set_num_threads(cfg["threads"])
        self.model=EncoderClassifier.from_hparams(source=str(base/"checkpoint"),
            savedir=str(base/".venv"/"encoder"), overrides={"pretrained_path":str(base/"checkpoint")},
            run_opts={"device":cfg["device"]})
        self.data,self.fs=data,cfg["sample_rate"]

    @torch.inference_mode()
    def embedding(self,r):
        x=torch.from_numpy(read(self.data/r["channel"],r,self.fs)).unsqueeze(0)
        v=self.model.encode_batch(x,normalize=False).flatten()
        if not torch.isfinite(v).all() or v.norm()==0: raise ValueError("Invalid embedding")
        return v

    def enroll(self,rows):
        profile,details={},{}
        for s in sorted({r["speaker"] for r in rows}):
            items={r["utterance_id"]:self.embedding(r) for r in rows if r["speaker"]==s}
            center=F.normalize(torch.stack([F.normalize(v,dim=0) for v in items.values()]).mean(0),dim=0)
            profile[s]=center
            details[s]={"embedding_by_utterance":{k:v.tolist() for k,v in items.items()},"centroid":center.tolist()}
        return profile,details

    def predict(self,r,profile):
        v=self.embedding(r)
        scores={s:float(F.cosine_similarity(v,center,dim=0)) for s,center in profile.items()}
        return max(scores,key=scores.get),"ok",{"embedding":v.tolist(),"cosine_similarity":scores}
