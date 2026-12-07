"""Exchange the same speaker's two recorded microphones in the original native ASR batches."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

here=Path(__file__).resolve().parent
root=here.parents[1]
prior=here.parent/"completion-20261203/dixtral"
folder=Path(json.loads((prior/"result.json").read_bytes())["path"])
captured=json.loads((folder/"observed-inputs.json").read_bytes())
returned=[json.loads(s) for s in (folder/"generated.jsonl").read_text().splitlines()]
result=here/"dixtral-exchange.json"


def observe():
    import numpy as np
    import torch
    from models.dixtral.modeling_dixtral import DixtralForConditionalGeneration as Model
    original=Model.generate
    def exchange(model,*args,**kwargs):
        assert not args and not model.training and not model.generation_config.do_sample
        assert json.loads((folder/"runtime.json").read_bytes())["packages"]["torch"]==str(torch.__version__)
        panels={}
        for idx in (0,1):
            payload={}
            for name,spec in captured["calls"][idx].items():
                src=folder/spec["path"]
                with src.open("rb") as stream:
                    assert hashlib.file_digest(stream,"sha256").hexdigest()==spec["file_sha256"]
                array=np.load(src,allow_pickle=False)
                assert hashlib.sha256(array.tobytes()).hexdigest()==spec["bytes_sha256"]
                value=torch.from_numpy(array).view(getattr(torch,spec["dtype"].split(".")[1])).reshape(spec["shape"])
                payload[name]=value.to(kwargs[name].device)
                if idx==0:assert torch.equal(payload[name],kwargs[name])
            panels[idx]=payload
        sides=[(0,0),(1,1)]
        native_tokens=[x["continuation"] for x in returned if x["speaker"]=="Beth"]
        assert len(native_tokens)==2 and len(native_tokens[0])==422 and len(native_tokens[1])==4000
        differences={}
        for name in panels[0]:
            def row(batch,slot):
                v=panels[batch][name]
                return v.reshape(2,-1,*v.shape[1:])[slot]
            a,b=[row(*side) for side in sides]
            differences[name]=dict(elements=a.numel(),changed=int(torch.count_nonzero(a!=b)))
        assert all(differences[n]["changed"]==0 for n in ("input_ids","attention_mask","stno_mask"))
        # Each prompt has 12 chunks encoded in 4,500 audio positions; each row's native chunk order is preserved.
        assert (panels[0]["input_ids"]==model.config.audio_token_id).sum(1).tolist()==[4500,4500]
        controls={}
        for idx,slot in sides:
            other,target=sides[1-idx]
            for swapped in (False,True):
                inputs=dict(kwargs,**panels[idx])
                inputs["max_new_tokens"]=100
                if swapped:
                    values=inputs["input_features"].clone()
                    stride=values.shape[0]//2
                    assert stride==12
                    values[slot*stride:(slot+1)*stride]=panels[other]["input_features"][target*stride:(target+1)*stride]
                    inputs["input_features"]=values
                with torch.inference_mode():
                    answer=original(model,**inputs)
                gen=answer[slot,inputs["input_ids"].shape[1]:].tolist()
                assert len(gen)==100
                if not swapped:assert gen==native_tokens[idx][:100]
                other_row=1-slot
                unchanged=answer[other_row,inputs["input_ids"].shape[1]:].tolist()
                expected=returned[2*idx+other_row]["continuation"][:100]
                controls[f"{idx}_{'exchange' if swapped else 'native'}"]=dict(
                    matched_own_first100=gen==native_tokens[idx][:100],
                    matched_other_first100=gen==native_tokens[other][:100],
                    unchanged_row_equal=unchanged==expected,
                    matches_plaza_loop_47_to_99=gen[47:]==native_tokens[1][47:100],
                    sha256=hashlib.sha256(np.asarray(gen,dtype="<i8").tobytes()).hexdigest())
        data=dict(source_sha256=hashlib.sha256((folder/"observed-inputs.json").read_bytes()).hexdigest(),
            speakers=captured["native_batches"][:2],differences=differences,
            order="0 is Meetup/Beth row 0, 1 is Plaza/Beth row 1",controls=controls)
        result.write_text(json.dumps(data,indent=1)+"\n")
        raise SystemExit(0)
    with patch.object(Model,"generate",exchange):
        sys.argv=sys.argv[1:]
        runpy.run_path(sys.argv[0],run_name="__main__")


def launch():
    sys.path.insert(0,str(prior))
    import replay
    info=replay.prepare()
    assert info==replay.read(replay.target_file("preflight"))
    marker='"$base/recipes/dixtral_trace_asr_tokens.py"'
    recipe=replay.RECIPE.read_text()
    assert recipe.count(marker)==1
    recipe=recipe.replace(marker,'"$base/audit/resolution-20261207/dixtral_exchange.py"')
    env=dict(os.environ,DIXTRAL_PYTHON=info["runtime"]["python"],DIXTRAL_TRACE_ASR_TOKENS="1",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    with TemporaryDirectory(dir=replay.ART/"outputs",prefix="dixtral-exchange-") as tmp:
        # The same arguments and unchanged collator load the historical two-session cohort.
        subprocess.run(["bash","-c",recipe,str(replay.RECIPE),"--loaded-benchmark-script",str(replay.ORIG/"reference.jsonl.gz"),tmp,"asr"],
                       cwd=root,env=env,check=True)
    assert result.is_file()


if __name__=="__main__":
    if len(sys.argv)>1:observe()
    else:launch()
