"""Run the powerset diarization author's published RAMC text converter on the source transcripts."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate
import yaml

from ramc_reference_components import base, inputs, read, sha

ROOT=(base/'.artifacts').resolve()
REVISION='5f1b1b33216d05afb121d629c58e418fc96e77bf'
FORK='df76b39ea5e15ac60f781eafa9e66feb0a7061b8'


def main(full):
    source=ROOT/'src/plaquet-datasets-pyannote'
    fork=ROOT/'src/pyannote-dataset-protocols'
    for directory,revision in ((source,REVISION),(fork,FORK)):
        assert subprocess.check_output(['git','-C',directory,'rev-parse','HEAD'],text=True).strip()==revision
    assert not subprocess.check_output(['git','-C',fork,'ls-tree',FORK,'--','ramc'])
    files=['ramc/prepare_uri_rttm.py','ramc/database.yml','ramc/download.sh','src/datasets_pyannote/io.py']
    for name in files:
        assert (source/name).read_bytes()==subprocess.check_output(['git','-C',source,'show',REVISION+':'+name])
    sys.path.insert(0,str(source/'src'))
    spec=importlib.util.spec_from_file_location('ramc_source_recipe',source/files[0])
    converter=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    test=yaml.safe_load((source/files[1]).read_bytes())['Protocols']['RAMC']['SpeakerDiarization']['Full']['test']
    assert test['annotation'].startswith('rttm/') and converter.RTTM_FOLDER==Path('rttm_new')
    corpus=ROOT/'data/diarization-benchmarks/ramc'
    community=ROOT/'outputs/community-benchmark-independent-ramc'
    roster={r['uid']:r for r in read(corpus/'manifest.json')}
    community_rows={r['uri']:r for r in read(community/'recordings.json')}
    uem=community/'protocol/test.uem'
    regions=load_uem(uem)
    systems={'community':community_rows}
    paths={}
    for model in ('diarizen','diarizen-v2'):
        paths[model]=ROOT/('outputs/'+model+'-independent-ramc')
        systems[model]={r['uri']:r for r in read(paths[model]/'recordings.json')}
    assert all(set(x)==set(roster) for x in systems.values()) and len(roster)==43
    metrics={model:{k:DiarizationErrorRate(collar=0,skip_overlap=False) for k in ('publisher','participants','converted')} for model in systems}
    rows=[]
    destination=ROOT/'outputs/ramc-plaquet-text-conversion'
    destination.mkdir(exist_ok=True)
    for uid in sorted(roster) if full else sorted(roster)[:1]:
        row=roster[uid]
        txt=ROOT/'data/ramc/transcripts'/(uid+'.txt')
        orig=corpus/(uid+'.rttm')
        assert sha(orig)==row['reference_sha256'] and sha(txt)==row['original_txt_sha256']
        truth=converter.annotationtxt_to_rttm(txt)
        tags=Counter()
        for start,end,speaker,gender,mark in converter.parse_annotationtxt(txt):
            if speaker=='G00000000':
                tags[mark]+=1
                if mark=='[+]':
                    assert set(truth.get_labels(Segment(start,end)))==set(truth.labels())
        assert len(truth.labels())==2 and 'G00000000' not in truth.labels()
        # Preserve reference bytes produced by the source converter including timestamp precision.
        output=destination/(uid+'.rttm')
        rendered=truth.to_rttm().encode()
        if output.exists():
            assert output.read_bytes()==rendered
        else:
            output.write_bytes(rendered)
        source_truth=load_rttm(orig)[uid]
        refs={'publisher':source_truth,'participants':source_truth.subset(truth.labels()),'converted':load_rttm(output)[uid]}
        info=community/'native-details'/(uid+'.json')
        assert sha(info)==community_rows[uid]['unrounded_annotation_and_score_sha256']
        raw=read(info)
        community_hyp=Annotation(uri=uid)
        for start,end,track,label in raw['segments']:
            community_hyp[Segment(start,end),track]=label
        scores={}
        for model in systems:
            if model=='community':
                hyp=community_hyp
            else:
                hyp_path=paths[model]/(uid+'.rttm')
                assert sha(hyp_path)==systems[model][uid]['output_sha256']
                hyp=load_rttm(hyp_path)[uid]
            assert row['sha256']==systems[model][uid]['input_sha256']
            scores[model]={name:metric(refs[name],hyp,uem=regions[uid],detailed=True) for name,metric in metrics[model].items()}
        assert scores['community']['publisher']==raw['components']
        rows.append(dict(uid=uid,txt_sha256=sha(txt),upstream_rttm_sha256=sha(output),publisher_rttm_sha256=sha(orig),
                         marker_counts=tags,scores=scores))
    scores={model:{k:100*abs(metric) for k,metric in item.items()} for model,item in metrics.items()}
    result=dict(upstream_revision=REVISION,pyannote_organization_fork_revision=FORK,source_sha256={n:sha(source/n) for n in files},
                configured_annotation_path=test['annotation'],converter_output_directory=str(converter.RTTM_FOLDER),
                common_scoring_uem_sha256=sha(uem),records=len(rows),
                overlap_markers=sum(r['marker_counts']['[+]'] for r in rows),scores_percent=scores,rows=rows,
                scope='Controlled re-scoring with the publicly released upstream converter and fixed common UEM. The protocol YAML reads a different directory. The organization fork lacks RAMC. Neither proves use in the Community-1 or DiariZen score table.')
    target=inputs/('ramc-plaquet-overlap-recipe-'+('full' if full else 'pilot')+'.json')
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(len(rows),result['overlap_markers'],scores,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    main(parser.parse_args().full)
