"""Isolate cluster renumbering on the largest unexplained per-record error changes."""
from pathlib import Path
from contextlib import ExitStack
import json
import hashlib
import os
import sys
from unittest.mock import patch
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'completion-20261203/community'))
import august_full as old
from pyannote.audio.pipelines.clustering import VBxClustering
from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization

OUT=HERE/'community'
OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
assert not torch.cuda.is_available()
fields=['missed detection','false alarm','confusion']
def error(a):return sum(a[k] for k in fields)
def segments(h):
    return [(s.start,s.end,str(label)) for s,_,label in h.itertracks(yield_label=True)]
ranks=[]
for p in (old.BASE/'native-details').glob('*.json'):
    release=old.read(p)['components']
    august=old.read(old.OUT/p.name)['components']
    ranks.append((error(release)-error(august),p.stem))
with torch.serialization.safe_globals([old.Problem,old.Resolution,old.Specifications]):
    model=old.Pipeline.from_pretrained(old.ART/'models/community')
uem=old.load_uem(old.BASE/'protocol/test.uem')
metric=old.DiarizationErrorRate(collar=0,skip_overlap=False)
native=VBxClustering.__call__
previous=set(old.read(old.HERE/'assignment.json')['rows'])
cache=old.OUT.parent/'august-resume-batches'
oldstage=old.ART/'outputs/community-first-score-01226-cpu-history'
choices=sorted(ranks,reverse=True)[:8]
if '--remaining' in sys.argv:
    segment_diffs=old.read(HERE/'community-segment-changes.json')['recordings']
    choices=sorted(((delta,uid) for delta,uid in ranks if abs(delta)>1e-6 and uid not in previous
                    and not (OUT/(uid+'.json')).exists()),key=lambda pair:(
                        not (cache/pair[1]).is_dir(),
                        not segment_diffs.get(pair[1],{}).get('any_count_changed_s'),-abs(pair[0])))[:8]

if '--count-change-only' in sys.argv:
    choices=[r for r in ranks if r[1]=='02631']

partition_panel = '--changed-partitions' in sys.argv
if partition_panel:
    resolution = HERE.parent/'resolution-20261207'
    partitions = old.read(resolution/'community-partitions.json')['rows']
    panel = {uid for uid,row in partitions.items() if row['partition']=='changed'}
    existing = {path.stem:path for path in OUT.glob('*.json')
                if 'august_turns_equal_after_global_relabel' in old.read(path)
                and not (cache/path.stem).is_dir()}
    OUT = resolution/'community-cross'
    OUT.mkdir(exist_ok=True)
    choices = sorted([(delta,uid) for delta,uid in ranks if uid in panel and uid not in existing],
                     key=lambda pair:(not (cache/pair[1]).is_dir() and pair[1]!='01226',
                                      not partitions[pair[1]]['same_components'],pair[1]))

def tensor_identity(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return [list(array.shape), array.dtype.str, hashlib.sha256(memoryview(array).cast('B')).hexdigest()]


def reuse_layer(fn, stage, uid, counts):
    index = 0
    run = old.sha(old.OUT/'run.json')
    def replay(*args, **kwargs):
        nonlocal index
        path = cache/uid/f'{stage}-{index:06}.npy'
        index += 1
        inputs = dict(args=[tensor_identity(t) for t in args],
                      kwargs={k:tensor_identity(t) if t is not None else None for k,t in kwargs.items()},
                      run=run)
        receipt = path.with_suffix('.json')
        if receipt.is_file():
            meta = old.read(receipt)
            if meta['inputs'] == inputs:
                output = np.load(path,allow_pickle=False)
                assert hashlib.sha256(output.tobytes()).hexdigest() == meta['output']
                counts[stage]['verified'] += 1
                return output
        counts[stage]['computed'] += 1
        return fn(*args, **kwargs)
    return replay

for delta,uid in choices:
    dest=OUT/(uid+'.json')
    if dest.exists():continue
    tick=time.monotonic()
    actual={}
    def cluster(obj,*args,**kw):
        h,soft,cent=native(obj,*args,**kw)
        actual['before']=h.copy()
        return h,soft,cent
    reconstruct=model.reconstruct
    def capture(seg,hard,count):
        if 'crossed' not in actual:
            before=actual['before']
            renum=np.unique(before,return_inverse=True)[1].reshape(before.shape)
            inactive=seg.data.sum(axis=1)==0
            alt=np.where(inactive,-2,renum)
            actual['active_unassigned']=int(np.count_nonzero((before==-2)&~inactive))
            discrete=reconstruct(seg,alt,count)
            actual['crossed']=model.to_annotation(discrete,min_duration_on=0.,min_duration_off=model.segmentation.min_duration_off)
        return reconstruct(seg,hard,count)
    signal,rate=old.torchaudio.load(old.DATA/(uid+'.wav'))
    reused=False
    counts={key:dict(verified=0,computed=0) for key in ("segmentation","embedding")}
    with ExitStack() as stack,patch.object(VBxClustering,'__call__',cluster),patch.object(model,'reconstruct',capture):
        if (cache/uid).is_dir():
            # Replay the recorded native outputs in order on precisely the same
            # recording, with the original segmentation and embedding batch sizes.
            segment=reuse_layer(model._segmentation.infer,'segmentation',uid,counts)
            embedding=reuse_layer(model._embedding.__call__,'embedding',uid,counts)
            stack.enter_context(patch.object(model._segmentation,'infer',segment))
            stack.enter_context(patch.object(type(model._embedding),'__call__',lambda self,*args,**kwargs:embedding(*args,**kwargs)))
        elif uid=='01226':
            info=old.read(oldstage/'recordings.json')
            window=old.SlidingWindow(duration=model._segmentation.duration,step=model._segmentation.step)
            seg=old.SlidingWindowFeature(old.cached_stage(oldstage,info,'segmentation'),window)
            stack.enter_context(patch.object(model,'get_segmentations',return_value=seg))
            stack.enter_context(patch.object(model,'get_embeddings',return_value=old.cached_stage(oldstage,info,'embeddings')))
            reused=True
        h=model({'uri':uid,'waveform':signal,'sample_rate':rate}).speaker_diarization
    reused = reused or any(row["verified"] for row in counts.values())
    inference_seconds=time.monotonic()-tick
    ref=old.load_rttm(old.BASE/'protocol/truth'/(uid+'.rttm'))[uid]
    cmp=lambda hyp: metric.compute_components(ref,hyp,uem=uem[uid])
    rel=old.read(old.BASE/'native-details'/(uid+'.json'))['components']
    aug=old.read(old.OUT/(uid+'.json'))['components']
    baseline=cmp(h)
    crossed=cmp(actual['crossed'])
    def canonical(tracks):
        grouped={}
        for left,right,label in tracks:grouped.setdefault(label,[]).append((left,right))
        return sorted(tuple(sorted(v)) for v in grouped.values())
    original_turns=old.read(old.OUT/(uid+'.json'))['segments']
    archive_turns=[(s,e,str(speaker)) for s,e,_,speaker in original_turns]
    exact_hypothesis=canonical(segments(actual['crossed']))==canonical(archive_turns)
    old.store(dest,dict(uid=uid,august_turns_equal_after_global_relabel=exact_hypothesis,reused_stages=reused,batch_input_checks=counts,inference_seconds=inference_seconds,seconds=time.monotonic()-tick,release_gpu=rel,august_cpu=aug,
        release_cpu=baseline,release_cpu_plus_august_assignment=crossed,
        renumber_delta_seconds=error(baseline)-error(crossed),
        remaining_same_device_seconds=error(crossed)-error(aug),
        release_gpu_minus_cpu_seconds=error(rel)-error(baseline),active_unassigned=actual['active_unassigned']))

    if partition_panel and not (HERE.parent/'diarizen-v2-followup/full-meeting/complete.json').exists():
        # Return the shared CPU lease between recordings when freeing this process would
        # give the pending AISHELL worker its original 46 GiB admission opportunity.
        def kib(path, field):
            return int(next(line for line in Path(path).read_text().splitlines() if line.startswith(field+':')).split()[1])
        if kib('/proc/meminfo','MemAvailable') + kib('/proc/self/status','RssAnon') >= 46 * 1024**2:
            raise SystemExit(75)

if partition_panel:
    receipts = {uid:existing.get(uid,OUT/(uid+'.json')) for uid in sorted(panel)}
    results = {uid:old.read(path) for uid,path in receipts.items()}
    assert len(results)==259
    old.store(OUT/'complete.json',dict(
        changed_partitions=len(results),
        crossed_matches=sum(row['august_turns_equal_after_global_relabel'] for row in results.values()),
        equal_component_subset={uid:results[uid]['august_turns_equal_after_global_relabel']
                                for uid in results if partitions[uid]['same_components']},
        receipts={uid:dict(path=str(path.relative_to(resolution.parents[1])),sha256=old.sha(path))
                  for uid,path in receipts.items()}))
