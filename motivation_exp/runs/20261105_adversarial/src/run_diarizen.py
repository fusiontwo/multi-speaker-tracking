import sys,json,time,resource,os
from pathlib import Path
import diarizen_compat
import torch
from diarizen.pipelines.inference import DiariZenPipeline
R=Path(__file__).resolve().parents[1];o=R/'results'/os.environ.get('RESEARCH_DIAR_OUT','diarizen');o.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(20261105)
t0=time.perf_counter()
pipeline=DiariZenPipeline(R/'data/models/diarizen-wavlm-large-s80-md-v2',str(R/'data/models/speaker_embedding.bin'))
print('LOAD_SECONDS',time.perf_counter()-t0,flush=True)
# Reduce batch only for 16GB VRAM; no model or clustering hyperparameter tuning.
pipeline._segmentation.batch_size=4
pipeline.embedding_batch_size=4
for s in json.loads((R/'data'/os.environ.get('RESEARCH_SCENES','scenes.json')).read_text()):
 p=o/f'{s["id"]}.json'
 if p.exists():continue
 torch.cuda.reset_peak_memory_stats();t=time.perf_counter();annotation=pipeline(s['audio'],sess_name=s['id']);torch.cuda.synchronize()
 d=[dict(start=a.start,end=a.end,speaker=str(sp)) for a,_,sp in annotation.itertracks(yield_label=True)]
 result=dict(scene=s['id'],diar=d,seconds=time.perf_counter()-t,peak_cuda_allocated=torch.cuda.max_memory_allocated(),peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,model='BUT-FIT/diarizen-wavlm-large-s80-md-v2',input_channel=0,oracle=False)
 p.write_text(json.dumps(result,indent=2));print('DONE',s['id'],len(d),result['seconds'],flush=True)
