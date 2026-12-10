"""Follow the released EMMA input selection and compare direct and reference-mapped AMI masks."""
from collections import Counter
import json
import re
import subprocess
import sys

import numpy as np
from transformers import WhisperFeatureExtractor

from dicow_runs import aligned_path, base, conditions, cuts, predicted_path, root
from verify_dicow_sdm_conditioning import mask_trace, read, sha

src=root/'src/ts-asr'
sys.path.insert(0,str(src/'src'))
from data.local_datasets import LhotseLongFormDataset, load_cutsets


def main():
    source=read(base/'locks/sources.json')['ts-asr']['commit']
    files=['scripts/diarize.sh', 'scripts/create_emma_submission_dicow.sh',
           'utils/prepare_diar_cutset_from_rttm_dir.py', 'utils/align_and_compute_der_between_cutsets.py',
           'src/data/local_datasets.py']
    for name in files:
        assert (src/name).read_bytes()==subprocess.check_output(['git','-C',src,'show',source+':'+name])
    historical=read(base/'evidence/inputs/dicow-diar-scripts-at-submission.json')
    for name in files[:2]:
        revision=historical['files'][name]
        assert revision['date']<historical['paper_submission_utc'] and revision['sha256']==sha(src/name)
    exports=(src/files[1]).read_text().split('  eval_diar_cutsets:\n')[1].split('  enrollment_cutsets:')[0]
    stems=re.findall(r'MANIFEST_DIR_DIAR\}/([^\n]+)\.jsonl\.gz',exports)
    assert len(stems)==len(set(stems))==10 and set(stems)=={c[-1] for c in conditions}
    manifests=[aligned_path('ami-sdm'),predicted_path('ami-sdm'),predicted_path('ami-sdm',True)]
    rows=[cuts(p) for p in manifests]
    assert rows[1]==rows[2] and len(rows[1])==16
    data=[load_cutsets([str(p)],False)[0] for p in manifests[:2]]
    feat=WhisperFeatureExtractor.from_pretrained(root/'models/dicow',local_files_only=True)
    datasets=[LhotseLongFormDataset(c,feature_extractor=feat) for c in data]
    examples={}
    evidence={}
    for old,new in zip(rows[0],rows[1],strict=True):
        uid=old['id']
        assert uid==new['id'] and old['recording']==new['recording']
        uri=new['recording']['id'].removeprefix('sdm_')
        pairs=Counter()
        sentinel=[]
        for a,b in zip(old['supervisions'],new['supervisions'],strict=True):
            assert all(a[k]==b[k] for k in ('recording_id','start','duration','channel'))
            pairs[b['speaker'],a['speaker']]+=1
            if a['speaker']=='-1':
                sentinel.append((b['start'],b['speaker']))
        raw=root/'outputs/diarizen-gpu-batch4-sdm'/(uri+'.rttm')
        rttm=Counter((round(float(s[3]),3),round(float(s[4]),3),s[7]) for s in map(str.split,raw.read_text().splitlines()))
        direct=Counter((round(s['start'],3),round(s['duration'],3),s['speaker']) for s in new['supervisions'])
        assert direct==rttm
        maps={s:t for s,t in pairs}
        assert len(maps)==len(pairs)
        old_order=sorted(set(maps.values()))
        ordered=list(map(maps.get,sorted(maps)))
        evidence[uri]=dict(new_to_old=maps, ordered_physical_targets_equal=ordered==old_order,
                           unmapped_turns=len(sentinel), supervisions=sum(rttm.values()),
                           rttm_sha256=sha(raw))
        label='unmapped_target' if sentinel else 'mapped_control'
        if label in examples:
            continue
        start,speaker=sentinel[0] if sentinel else (new['supervisions'][0]['start'],new['supervisions'][0]['speaker'])
        offset=max(0.,min(start-2.,new['duration']-30.))
        masks=[mask_trace(ds,c[uid],offset,[s])[s] for ds,c,s in zip(datasets,data,[maps[speaker],speaker],strict=True)]
        active=[int(np.count_nonzero(m[:,1]+m[:,3])) for m in masks]
        equal=np.array_equal(*masks)
        if sentinel:
            assert active[0]==0 and active[1]>0
        else:
            assert equal and active[1]>0
        examples[label]=dict(uri=uri,offset=offset,speakers=[maps[speaker],speaker],active_frames=active,
                             different_mask_frames=int(np.any(masks[0]!=masks[1],axis=1).sum()))
    assert len(examples)==2
    # Check the release minibatch control using the original raw run records and logged configurations.
    batch_control={}
    for run,batch in [('diarizen-ami-sdm',32),('diarizen-gpu-batch4-sdm',4),('diarizen-independent-sdm-3',4)]:
        folder=root/'outputs'/run
        rec,=[v for v in read(folder/'recordings.json') if v['uri']=='EN2002b']
        assert sha(folder/'EN2002b.rttm')==rec['output_sha256']
        log=root/'logs'/(run+'.log')
        assert re.findall(r"'batch_size': (\d+)",log.read_text())==[str(batch)]
        batch_control[run]=dict(batch=batch,log_sha256=sha(log),**rec)
    for k in ('input_sha256','output_sha256'):
        assert len({r[k] for r in batch_control.values()})==1
    out=dict(source=source,source_files={s:sha(src/s) for s in files},decoder_inputs=stems,
             cutset_sha256=[sha(p) for p in manifests],records=evidence,minimum_cases=examples,
             meetings_with_unmapped_targets=sum(v['unmapped_turns']>0 for v in evidence.values()),
             reordered_or_merged_meetings=sum(not v['ordered_physical_targets_equal'] for v in evidence.values()),
             minibatch_raw_meeting_control=batch_control)
    target=base/'evidence/inputs/dicow-direct-predicted-ids.json'
    target.write_text(json.dumps(out,indent=2)+'\n')
    print(examples,out['meetings_with_unmapped_targets'],out['reordered_or_merged_meetings'])


if __name__=='__main__':
    main()
