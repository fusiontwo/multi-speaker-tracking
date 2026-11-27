"""Execute the pyannote organization fork's MSDWild UEM recipe and compare with both evaluation sources."""
import argparse
from collections import defaultdict
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate, GreedyDiarizationErrorRate

from ramc_reference_components import base, inputs, read, sha
import json

ROOT = (base/'.artifacts').resolve()
REPO = ROOT/'src/pyannote-dataset-protocols'
REV = 'df76b39ea5e15ac60f781eafa9e66feb0a7061b8'


def main(full):
    assert subprocess.check_output(['git','-C',REPO,'rev-parse','HEAD'],text=True).strip()==REV
    files = ['msdwild/generate_uems.py','msdwild/setup.sh','msdwild/database.yml','scripts/audio.py','scripts/io.py','scripts/rttm.py','scripts/uem.py']
    for file in files:
        assert (REPO/file).read_bytes()==subprocess.check_output(['git','-C',REPO,'show',REV+':'+file])
    sys.path.insert(0,str(REPO))
    spec = importlib.util.spec_from_file_location('publisher_msd_uems',REPO/files[0])
    recipe=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    assert recipe.WAV_USE=='safeguard'
    run = ROOT/'outputs/community-benchmark-independent-msdwild'
    prot = run/'protocol'
    rows = {r['uri']:r for r in read(run/'recordings.json')}
    roster = sorted(rows)
    assert len(roster)==490
    if not full:
        roster=roster[:1]
    history=read(inputs/'community-msd-vox-protocol.json')['msdwild']
    historic_files = {key:ROOT/'docs'/('pyannote-v3-MSDWILD.'+key) for key in ('rttm','eval')}
    for k,p in historic_files.items():
        assert sha(p)==history['source_sha256'][k]
    prior_hyp=load_rttm(historic_files['rttm'])
    published={x[0]:list(map(float,x[1:])) for line in historic_files['eval'].read_text().splitlines() if (x:=line.split()) and x[0] in rows}
    full_uem=load_uem(prot/'test.uem')
    setups={k:cls() for k,cls in [('current_wave',DiarizationErrorRate),('current_fork',DiarizationErrorRate),
           ('previous_wave_greedy',GreedyDiarizationErrorRate),('previous_fork_greedy',GreedyDiarizationErrorRate),
           ('previous_wave_optimal',DiarizationErrorRate),('previous_fork_optimal',DiarizationErrorRate)]}
    records=[]
    with TemporaryDirectory() as temp:
        root=Path(temp)
        # Input filenames and raw WAVs are exactly those of this run's official original roster.
        recipe.generate_uems_for_uris(prot/'truth',root,roster,str(prot/'audio/{uri}.wav'),audio_use=recipe.WAV_USE)
        for uid in roster:
            item=rows[uid]
            wave=prot/'audio'/(uid+'.wav')
            ref=prot/'truth'/(uid+'.rttm')
            raw=run/'native-details'/(uid+'.json')
            assert sha(wave)==item['input_sha256'] and sha(ref)==item['reference_sha256'] and sha(raw)==item['unrounded_annotation_and_score_sha256']
            truth=load_rttm(ref)[uid]
            detail=read(raw)
            hypothesis=Annotation(uri=uid)
            for start,end,track,label in detail['segments']:
                hypothesis[Segment(start,end),track]=label
            fork_uem=load_uem(root/(uid+'.uem'))[uid]
            assert fork_uem.extent().start==full_uem[uid].extent().start==0
            measures={}
            for k,metric in setups.items():
                region=fork_uem if '_fork' in k else full_uem[uid]
                hyp=hypothesis if k.startswith('current') else prior_hyp.get(uid,Annotation(uri=uid))
                values=metric(truth,hyp,uem=region,detailed=True)
                if k=='current_wave':
                    assert values==detail['components']
                measures[k]=dict(values)
            records.append(dict(uid=uid,wave_sha256=sha(wave),reference_sha256=sha(ref),
                                wave_end=full_uem[uid].extent().end,fork_end=fork_uem.extent().end,
                                prior_published=published[uid],scores=measures))
    prior_check={}
    for k in setups:
        if k.startswith('previous'):
            distances=defaultdict(list)
            for r in records:
                vals=r['scores'][k]
                for col,metric in [(0,'diarization error rate'),(1,'total'),(2,'correct'),(4,'false alarm'),(6,'missed detection'),(8,'confusion')]:
                    measured=vals[metric]*(100 if col==0 else 1)
                    distances[metric].append(abs(measured-r['prior_published'][col]))
            prior_check[k]={name:dict(maximum=max(v),above_0_02=sum(x>0.02 for x in v)) for name,v in distances.items()}
    summary={k:100*abs(v) for k,v in setups.items()}
    result=dict(revision=REV,source_files={f:sha(REPO/f) for f in files},scores_percent=summary,
                prior_report_comparison=prior_check,shortened_recordings=sum(r['wave_end']>r['fork_end']+1e-8 for r in records),
                seconds_trimmed=sum(r['wave_end']-r['fork_end'] for r in records),records=records,
                scope='Official organization fork uses OriginalFew and clips UEM to final reference turn. Applicability to the separately named Community-1 evaluation is not established by authorship.')
    output=inputs/('community-msdwild-fork-uem-'+('full' if full else 'pilot')+'.json')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(len(records),result['shortened_recordings'],result['seconds_trimmed'],summary,prior_check,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    main(parser.parse_args().full)
