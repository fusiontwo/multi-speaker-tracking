"""Compare LOCATA Table 3 geometry with tracked coordinates, holding inputs and scoring fixed."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean
import subprocess

import numpy as np


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
inputs = base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def posteriors(folder,row):
    path = folder/row['output']
    assert sha(path)==row['sha256']
    with np.load(path,allow_pickle=False) as source:
        values=source['azimuth']
    assert values.shape==(row['frames'],38) and np.isfinite(values).all()
    return values


def moving():
    lock=read(base/'locks/locata-task3.json')
    dirs=[root/'outputs'/('phase-task3-tracked'+role) for role in ('','-independent')]
    previous=root/'outputs/phase-locata-moving'
    totals=[read(d/'all-frames-diagnostic.json') for d in dirs]
    assert totals[0]==totals[1] and totals[0]['pooled']['recordings']==8
    for folder,role in zip(dirs,('','-independent'),strict=True):
        cfg=read(folder/'configuration.json')
        assert cfg['tracked_microphones'] and cfg['python']==str(root/'env'/('phasecoder'+role)/'bin/python')
        assert cfg['geometry_source_sha256']==sha(base/'recipes/phasecoder_locata_geometry.py')
        assert read(folder/'layout.json')==read(previous/'layout.json')
    records=[]
    for row in totals[0]['per_recording']:
        split,_,uid,_,_=Path(row['source']).parts
        key=split+'-'+uid
        folders=[d/key for d in [previous,*dirs]]
        old,a,b=(read(f/'recordings.json')[0] for f in folders)
        assert a['previous_raw_run'] is None and b['previous_raw_run'] is None
        assert a['source']==b['source']==old['source']==row['source']
        sources={r['file']:r['sha256'] for r in lock[split]['files']}
        assert a['input_sha256']==b['input_sha256']==old['input_sha256']==sources[a['source']]
        for batch in (old,a,b):
            assert len(batch['assets'])==6 and all(sources[r['file']]==r['sha256'] for r in batch['assets'])
        assert a['tracked_geometry']==b['tracked_geometry']
        assert not (folders[1]/a['output']).samefile(folders[2]/b['output'])
        x,y,z=[posteriors(f,r) for f,r in zip(folders,(old,a,b),strict=True)]
        np.testing.assert_array_equal(y,z)
        scores=[read(f/'single-active-centroid-clock-diagnostic.json')['per_recording'][0] for f in folders]
        assert scores[1]==scores[2] and scores[0]['evaluated_centers']==scores[1]['evaluated_centers']
        records.append(dict(source=a['source'],input_sha256=a['input_sha256'],pose=a['tracked_geometry'],
                            posterior_sha256=[old['sha256'],a['sha256'],b['sha256']],valid_centers=scores[1]['evaluated_centers'],
                            frames=len(x),changed_direction=int((x[:,:37].argmax(1)!=y[:,:37].argmax(1)).sum()),
                            changed_class=int((x.argmax(1)!=y.argmax(1)).sum())))
    result=dict(scope='Eight original Task 3 recordings, unknown author speech mask and aggregation.',
                published_MAE_deg=9.85,table=read(inputs/'phase-task3-centroid.json')['after']['pooled'],
                runs=[dict(environment=read(d/'configuration.json')['python'],score_sha256=sha(d/'all-frames-diagnostic.json'),
                           pooled=r['pooled'],equal_split_mean=r['equal_split_average']) for d,r in zip(dirs,totals,strict=True)],
                recordings=records)
    (inputs/'phase-task3-tracked-geometry.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['runs'][0]['pooled'], sum(r['changed_direction'] for r in records))


def main():
    data = root/'data/locata'
    manifest = {r['file']:r['sha256'] for r in read(data/'manifest.json')}
    prior = root/'outputs/phase-locata-fractional'
    directories = [root/'outputs'/('phase-locata-tracked'+suffix) for suffix in ('','-independent')]
    layout = read(prior/'layout.json')
    score_file = 'single-active-centroid-clock-diagnostic.json'
    before = read(prior/score_file)
    after = [read(d/score_file) for d in directories]
    assert after[0]==after[1]
    runs = []
    for folder,suffix in zip(directories,('','-independent'),strict=True):
        command=read(folder/'command.json')
        assert command['python']==str(root/'env'/('phasecoder'+suffix)/'bin/python')
        assert command['tracked_microphones'] and command['fractional_pcm'] and not command['pilot']
        assert command['manifest_sha256']==sha(data/'manifest.json') and read(folder/'layout.json')==layout
        if suffix:
            assert command['reused_pilot'] is None
        runs.append(dict(name=folder.name, environment=command['python'], recordings_sha256=sha(folder/'recordings.json'),
                         command_sha256=sha(folder/'command.json'), score_sha256=sha(folder/score_file),
                         averages=after[0]['equal_split_average']))
    rosters = [read(d/'recordings.json') for d in [prior,*directories]]
    assert len(rosters[0])==len({r['source'] for r in rosters[0]})==31
    assert [row['source'] for row in rosters[0]]==sorted(k for k in manifest if k.endswith('/audio_array_benchmark2.wav'))
    proof=[]
    for old,first,second in zip(*rosters,strict=True):
        uid = old['source']
        for row in (old,first,second):
            assert row['source']==uid and row['fractional_pcm'] and row['channels']==list(range(8))
            assert row['input_sha256']==manifest[uid]
        assert sha(data/uid)==manifest[uid] and 'pilot_source' not in second
        assert not (directories[0]/first['output']).samefile(directories[1]/second['output'])
        geometry = first['tracked_geometry']
        pose = Path(uid).with_name('position_array_benchmark2.txt')
        assert geometry==second['tracked_geometry'] and geometry['pose_sha256']==manifest[str(pose)]==sha(data/pose)
        a,b,c = [posteriors(d,row) for d,row in zip([prior,*directories],(old,first,second),strict=True)]
        np.testing.assert_array_equal(b,c)
        proof.append(dict(source=uid, audio_sha256=manifest[uid], pose_sha256=geometry['pose_sha256'],
                          max_table_difference_m=geometry['max_table_difference_m'], embedding_sha256=geometry['embedding_sha256'],
                          frames=len(a), changed_entries=int((a!=b).sum()), max_abs_change=float(abs(a-b).max()),
                          changed_class=int((a.argmax(1)!=b.argmax(1)).sum()),
                          changed_direction=int((a[:,:37].argmax(1)!=b[:,:37].argmax(1)).sum()),
                          table_sha256=old['sha256'],tracked_sha256=[first['sha256'],second['sha256']]))
    for a,b in zip(before['per_recording'],after[0]['per_recording'],strict=True):
        assert a['source']==b['source'] and a['evaluated_centers']==b['evaluated_centers']
    # GI-DOAEnet equations 26 and 27 average over speech frames within each utterance.
    # PhaseCoder specifies an equal mean of dev and eval. Keep the same single-source mask.
    scored = after[0]['per_recording']
    assert len(scored)==31 and all(row['evaluated_centers']>0 for row in scored)
    split_means={}
    for split in ('dev','eval'):
        partition=[row for row in scored if row['source'].startswith(split+'/')]
        split_means[split]=dict(MAE_deg=fmean(row['external_vad_error_sum']/row['evaluated_centers'] for row in partition),
                                Acc10_percent=100*fmean(row['external_vad_correct']/row['evaluated_centers'] for row in partition))
    related=root/'src/gi-doaenet'
    def git(*args):
        return subprocess.check_output(['git','-C',related,*args],text=True).strip()
    assert git('rev-parse','--is-shallow-repository')=='false'
    history = git('rev-list','HEAD').splitlines()
    paths = sorted({path for commit in history for path in git('ls-tree','-r','--name-only',commit).splitlines()})
    aggregation = dict(reference='https://doi.org/10.1109/TASLPRO.2025.3577336', reference_pdf_sha256=sha(root/'docs/gi-doa.pdf'),
                       code_url='https://github.com/BaekMS/GI-DOAEnet',code_commits=history, historical_paths=paths,
                       per_split=split_means, equal_split_mean={k:fmean(s[k] for s in split_means.values()) for k in split_means['dev']},
                       scope='Per-recording weighting on single-active frames. Which aggregation and multi-source rules PhaseCoder used is unconfirmed.')
    result = dict(dataset='https://zenodo.org/records/3630471',
                  documentation='https://www.lms.tf.fau.de/locata-datasets/',
                  paper='https://proceedings.mlr.press/v306/dementyev26a.html',
                  scope='All 31 distributed static recordings. Author recording IDs and speech masks remain unverified.',
                  model=layout,recordings=len(proof),frames=sum(r['frames'] for r in proof),
                  evaluated_centers=sum(r['evaluated_centers'] for r in before['per_recording']),
                  table_score_sha256=sha(prior/score_file), table_averages=before['equal_split_average'],
                  runs=runs,per_recording=proof,utterance_weighting_control=aggregation)
    (inputs/'phase-static-tracked-geometry.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['frames'],sum(r['changed_entries'] for r in proof),
          sum(r['changed_class'] for r in proof),sum(r['changed_direction'] for r in proof),runs[0]['averages'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--moving', action='store_true')
    if parser.parse_args().moving:
        moving()
    else:
        main()
