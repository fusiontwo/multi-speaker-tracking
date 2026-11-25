"""Export full-precision results from the official scorer for completed raw runs."""
import argparse
import json
from pathlib import Path

from nemo.collections.asr.metrics.der import score_labels
from nemo.collections.asr.parts.utils.diarization_utils import get_num_of_spk_from_labels
from nemo.collections.asr.parts.utils.speaker_utils import get_uem_object, labels_to_supervisions, rttm_to_labels

parser=argparse.ArgumentParser()
parser.add_argument('runs',type=Path,nargs='+')
args=parser.parse_args()
for run in args.runs:
    rows=[json.loads(line) for line in (run/'audio.jsonl').read_text().splitlines()]
    refs,hyps,uems=[],[],[]
    mapping={}
    counts=[]
    reference_counts=[]
    for row in rows:
        uid=Path(row['audio_filepath']).stem
        mapping[uid]=row
        start=row['offset']
        end=start+row['duration']
        gold=rttm_to_labels(row['rttm_filepath'])
        predicted=rttm_to_labels(str(run/'rttm'/(uid+'.rttm')))
        ref=labels_to_supervisions(gold,uid)
        hyp=labels_to_supervisions(predicted,uid,audio_end=end)
        refs.append([uid,ref])
        hyps.append([uid,hyp])
        uems.append(get_uem_object([[start,end]],uid))
        n_gold=get_num_of_spk_from_labels(gold)
        counts.append(abs(n_gold-get_num_of_spk_from_labels(predicted)))
        reference_counts.append(n_gold)
    metric,_,(der,cer,fa,miss)=score_labels(mapping,refs,hyps,uems,collar=0.0,ignore_overlap=False)
    report=dict(recordings=len(rows),DER_percent=100*der,confusion_percent=100*cer,false_alarm_percent=100*fa,
                miss_percent=100*miss,SCA_percent=100*counts.count(0)/len(counts),speaker_count_MAE=sum(counts)/len(counts))
    if len(rows)==160 and 'nsf-' in run.name:
        assert all(3<=n<=7 for n in reference_counts),sorted(set(reference_counts))
        for low,high in [(3,4),(5,7)]:
            ids=[i for i,n in enumerate(reference_counts) if low<=n<=high]
            group={refs[i][0]:mapping[refs[i][0]] for i in ids}
            _,_,(group_der,*_)=score_labels(group,[refs[i] for i in ids],[hyps[i] for i in ids],
                                            [uems[i] for i in ids],collar=0.0,ignore_overlap=False)
            report[f'DER_{low}_{high}_spk_percent']=100*group_der
            report[f'recordings_{low}_{high}_spk']=len(ids)
    pending=run/'score.json.pending'
    pending.write_text(json.dumps(report,indent=2)+'\n')
    pending.replace(run/'score.json')
    print(run,report)
