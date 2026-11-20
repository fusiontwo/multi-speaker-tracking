"""One global diarization invocation per continuous recording; no GT speaker count."""
import argparse,json,resource,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];OLD=R.parent/'20261105_adversarial'
sys.path.insert(0,str(OLD/'src'))
import diarizen_compat
import torch
from diarizen.pipelines.inference import DiariZenPipeline
p=argparse.ArgumentParser();p.add_argument('--scenes',default=str(R/'data/natural_scenes.json'));a=p.parse_args()
torch.set_num_threads(4);torch.manual_seed(2026110501)
out=R/'results/diarization';out.mkdir(exist_ok=True)
t=time.perf_counter();pipe=DiariZenPipeline(OLD/'data/models/diarizen-wavlm-large-s80-md-v2',str(OLD/'data/models/speaker_embedding.bin'))
load_s=time.perf_counter()-t;pipe._segmentation.batch_size=4;pipe.embedding_batch_size=4
scenes=json.loads(Path(a.scenes).read_text());scenes=scenes if isinstance(scenes,list) else [scenes]
for s in scenes:
    dest=out/f'{s["id"]}.json'
    if dest.exists():raise RuntimeError(f'Refusing overwrite: {dest}')
    t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    ann=pipe(s['audio'],sess_name=s['id']);torch.cuda.synchronize()
    diar=[dict(start=x.start,end=x.end,speaker=str(sp)) for x,_,sp in ann.itertracks(yield_label=True)]
    result=dict(scene=s['id'],diar=diar,seconds=time.perf_counter()-t,model_load_s=load_s,
        peak_vram_bytes=torch.cuda.max_memory_allocated(),peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        input_audio=s['audio'],input_channel=0,oracle=False,global_clustering=True,model='BUT-FIT/diarizen-wavlm-large-s80-md-v2',
        segmentation_batch_size=4,embedding_batch_size=4,seed=2026110501)
    dest.write_text(json.dumps(result,indent=2));print('COMPLETE',s['id'],len(diar),result['seconds'],flush=True)
