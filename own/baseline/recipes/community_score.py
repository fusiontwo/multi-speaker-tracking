"""Apply the released pipeline's scorer, keeping rescored diagnostics separate from inference."""
import argparse
import json
from pathlib import Path
import soundfile as sf
from pyannote.core import Segment,Timeline
from pyannote.database.util import load_rttm,load_uem
from pyannote.metrics.diarization import DiarizationErrorRate, GreedyDiarizationErrorRate


def score_recordings(folder,mode,root,metric,filename='score.json'):
    assert type(metric) in (DiarizationErrorRate, GreedyDiarizationErrorRate) and metric.collar==0 and not metric.skip_overlap
    rows=json.loads((folder/'recordings.json').read_text())
    sizes={'sdm':16,'ihm':16,'aishell4':20,'alimeeting':20,'voxconverse':232,'nsf':160,'msdwild':490,'ramc':43,'ava':54}
    assert len(rows)==len({row['uri'] for row in rows})==sizes[mode]
    ali=root/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/rttm'
    collection=load_rttm(ali) if mode=='alimeeting' else {}
    if mode in ('ramc','nsf','msdwild','ava'):
        corpus=root/'data/ava-avd/fixed-window' if mode=='ava' else root/'data/diarization-benchmarks'/mode
        files={r['uid']:r for r in json.loads((corpus/'manifest.json').read_text())}
    for row in rows:
        uid=row['uri']
        if mode in ('sdm','ihm'):
            protocol=root/'src/pyami'
            reference=load_rttm(protocol/'only_words/rttms/test'/(uid+'.rttm'))[uid]
            uem=load_uem(protocol/'uems/test'/(uid+'.uem'))[uid]
        else:
            if mode=='alimeeting':
                reference=collection[uid]
                audio=root/'data/alimeeting/far'/(uid+'.flac')
            elif mode=='aishell4':
                reference=load_rttm(root/'data/aishell4/test/TextGrid'/(uid+'.rttm'))[uid]
                audio=root/'data/aishell4/test/wav'/(uid+'.flac')
            elif mode=='voxconverse':
                reference=load_rttm(root/'data/voxconverse/refs'/(uid+'.rttm'))[uid]
                audio=root/'data/voxconverse/audio'/(uid+'.flac')
            else:
                reference=load_rttm(files[uid]['ref'])[uid]
                audio=files[uid]['file']
            info=sf.info(audio)
            uem=Timeline([Segment(0,info.frames/info.samplerate)],uri=uid)
        hyp=load_rttm(folder/(uid+'.rttm')).get(uid)
        if hyp is None:
            from pyannote.core import Annotation
            hyp=Annotation(uri=uid)
        metric(reference,hyp,uem=uem)
    score=dict(DER_percent=100*float(abs(metric)),scorer=type(metric).__name__,
               components={k:float(v) for k,v in metric.accumulated_.items()})
    (folder/filename).write_text(json.dumps(score,indent=2)+'\n')
    print(score,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode')
    parser.add_argument('output',type=Path)
    parser.add_argument('--benchmark-rttm', action='store_true')
    args=parser.parse_args()
    root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
    if args.benchmark_rttm:
        score_recordings(args.output,args.mode,root,DiarizationErrorRate(collar=0,skip_overlap=False),'score-hungarian-rttm.json')
    else:
        score_recordings(args.output,args.mode,root,GreedyDiarizationErrorRate(collar=0,skip_overlap=False),'score-greedy.json')
