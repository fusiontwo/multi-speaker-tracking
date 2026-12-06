"""Isolate the published VBx renumbering on the four newly cached full-length files."""
import importlib.util
import inspect
import os
from pathlib import Path
import textwrap
from unittest.mock import patch

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('retained_community',here/'community_resume.py')
cache=importlib.util.module_from_spec(spec);spec.loader.exec_module(cache)
august=cache.august
import numpy as np
import torch
from pyannote.audio.pipelines.clustering import VBxClustering

def run():
    assert os.environ['COMMUNITY_BATCH_READ_ONLY']=='1' and not torch.cuda.is_available()
    torch.set_num_threads(2)
    with torch.serialization.safe_globals([august.Problem,august.Resolution,august.Specifications]):
        model=august.Pipeline.from_pretrained(august.ART/'models/community')
    native=VBxClustering.__call__
    original=textwrap.dedent(inspect.getsource(native))
    line='_, hard_clusters = np.unique(hard_clusters, return_inverse=True)'
    assert original.count(line)==1
    observed={}
    def note(labels,segmentations):
        observed['active_unassigned']=int(((labels==-2)&(segmentations.data.sum(1)!=0)).sum())
    scope={**native.__globals__,'observe_assignment':note}
    exec(compile(original.replace(line,'observe_assignment(hard_clusters,segmentations)'),str(inspect.getfile(native)),'exec'),scope)
    dest=here/'community-new-assignment';dest.mkdir(exist_ok=True)
    uem=august.load_uem(august.BASE/'protocol/test.uem')
    metric=august.DiarizationErrorRate(collar=0,skip_overlap=False)
    def errors(d):
        return sum(d[k] for k in ('missed detection','false alarm','confusion'))
    full=august.read(august.HERE/'august-full.json');assert full['recordings']==490
    delta={}
    with patch.object(VBxClustering,'__call__',scope['__call__']),patch.object(cache.SpeakerDiarization,'apply',cache.apply):
        for uid in sorted(cache.unfinished):
            target=dest/(uid+'.json')
            if not target.exists():
                baseline=august.read(august.OUT/(uid+'.json'))
                signal,rate=august.torchaudio.load(august.DATA/(uid+'.wav'))
                observed.clear()
                hyp=model({'uri':uid,'waveform':signal,'sample_rate':rate})
                truth=august.BASE/'protocol/truth'/(uid+'.rttm')
                other=metric.compute_components(august.load_rttm(truth)[uid],hyp,uem=uem[uid])
                independent=august.file_components(august.read_rttm(truth,uid),[(k,s.start,s.end) for s,_,k in hyp.itertracks(yield_label=True)],[(s.start,s.end) for s in uem[uid]])
                assert all(abs(independent[a]-other[b])<1e-6 for a,b in august.KEYS.items())
                aug=baseline['components'];assert abs(aug['total']-other['total'])<1e-6
                published=august.read(august.BASE/'native-details'/(uid+'.json'))['components']
                august.store(target,dict(uri=uid,original_august=aug,only_renumbering_removed=other,release=published,
                    active_unassigned=observed.get('active_unassigned',0),delta_seconds=errors(other)-errors(aug),
                    residual_to_release_seconds=errors(published)-errors(other)))
            delta[uid]=august.read(target)['delta_seconds']
    previous=august.read(here/'community-gap.json')
    pp=100*sum(delta.values())/full['native']['total']
    august.store(dest/'result.json',dict(new_four=delta,new_four_pp=pp,
        controlled_eight_pp=previous['controlled_four_assignment_pp']+pp,
        remaining_unattributed_pp=previous['remaining_unattributed_pp']-pp,roster=490))
if __name__=='__main__':run()
