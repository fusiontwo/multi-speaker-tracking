"""Run the locally archived DiariZen v2 on ch0 with CPU-only low-batch inference."""
from pathlib import Path
import argparse,csv,hashlib,io,json,os,sys
from diarizen_cache import cached_batches
root=Path(__file__).resolve().parents[3];art=root.parent/'baseline/.artifacts';code=art/'src/diarizen'
sys.path[:0]=[str(code),str(code/'pyannote-audio')]
import soundfile as sf
import torch
from diarizen.pipelines.inference import DiariZenPipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications
torch.set_num_threads(2)
dst=Path(__file__).resolve().parents[1]/'results'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
folder=dst/'diarizen';folder.mkdir(exist_ok=True);native=dst/'diarizen_native';native.mkdir(exist_ok=True)
with torch.serialization.safe_globals([Problem,Resolution,Specifications,torch.torch_version.TorchVersion]):
    model=DiariZenPipeline(art/'models/diarizen-v2',str(art/'models/embedding/pytorch_model.bin'))
model._segmentation.batch_size=2;model._embedding_batch_size=2
cli=argparse.ArgumentParser();cli.add_argument('--limit',type=int);opt=cli.parse_args()
panel=json.loads((dst/'language_panel.json').read_text())['meetings'] if (dst/'language_panel.json').is_file() else []
remaining=sorted(json.loads((dst/'recordings.json').read_text()),
                 key=lambda r:(r['meeting_id'] not in panel,'eval_set' not in Path(r['channels'][0]).parts,r['meeting_id']))
rid=dst.name;cache=root/'runs'/rid/'checkpoints/diarizen_batches';cache.mkdir(exist_ok=True)
with (root/'runs'/rid/'environment/model_cache_sha256.csv').open() as f:
    weights=[(r['path'],r['sha256']) for r in csv.DictReader(f) if str(art/'models') in r['path']]
assert len(weights)>=3
sources=[code/'diarizen/pipelines/inference.py',code/'pyannote-audio/pyannote/audio/core/inference.py',code/'pyannote-audio/pyannote/audio/pipelines/speaker_diarization.py']
signature=json.dumps([weights,[hashlib.sha256(p.read_bytes()).hexdigest() for p in sources],str(torch.__version__),2,'CPU','PCM_16']).encode()
receipt=cache/'native_control.json'
control=next(r for r in remaining if r['meeting_id']=='MTG_30830')
verify=(native/(control['meeting_id']+'.json')).exists() and not receipt.exists()
processed=0
for r in ([control] if verify else [])+remaining:
    if opt.limit and processed>=opt.limit:break
    mid=r['meeting_id'];target=folder/(mid+'.json')
    check_native=verify and r is control and not receipt.exists()
    if target.exists() and not check_native:continue
    with sf.SoundFile(r['channels'][0]) as f:
        f.seek(round(r['start']*16000));x=f.read(dtype='float32')
    stream=io.BytesIO();sf.write(stream,x,16000,format='WAV',subtype='PCM_16');stream.seek(0)
    with cached_batches(model,cache/(mid+'.sqlite'),signature) as counts:
        annot=model(stream,sess_name=mid)
        if check_native:
            stream.seek(0)
            replay=model(stream,sess_name=mid)
            assert list(annot.itertracks(yield_label=True))==list(replay.itertracks(yield_label=True))
            assert counts['segmentation_hits'] and counts['embedding_hits']
    tracks=[{'a':max(r['start'],r['start']+seg.start),'b':min(r['end'],r['start']+seg.end),'speaker':str(l)} for seg,_,l in annot.itertracks(yield_label=True)]
    tracks=[q for q in tracks if q['b']>q['a']]
    if check_native:
        assert tracks==json.loads((native/(mid+'.json')).read_text())
        temp=receipt.with_suffix('.partial');temp.write_text(json.dumps(dict(meeting=mid,tracks=len(tracks),**counts))+'\n');temp.replace(receipt)
        continue
    meta=cache/(mid+'.receipt.json');temp=meta.with_suffix('.partial')
    temp.write_text(json.dumps(counts)+'\n');temp.replace(meta)
    native_dst=native/(mid+'.json');temp=native_dst.with_suffix('.partial')
    temp.write_text(json.dumps(tracks));temp.replace(native_dst)
    boundaries=sorted({t for q in tracks for t in (q['a'],q['b'])})
    segments=[dict(a=a,b=b,text='') for a,b in zip(boundaries,boundaries[1:]) if any(q['a']<b and q['b']>a for q in tracks)]
    stage=target.with_suffix('.partial');stage.write_text(json.dumps(segments));stage.replace(target);processed+=1;print(mid,len(segments),flush=True)
