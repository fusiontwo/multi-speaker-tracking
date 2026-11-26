"""Verify both original-audio Figure 4 traces and compare their coverage to the paper's markers."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
inputs=base/'evidence/inputs'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


marker_file=inputs/'phase-figure4-raster-markers.json'
gold={r['tick']:r['angle'] for r in read(marker_file)['points']}
folders=[root/'outputs'/('phase-figure4-markers-'+role) for role in ('primary','independent')]
traces=[read(f/'recordings.json') for f in folders]
cmds=[read(f/'command.json') for f in folders]
old=read(inputs/'phase-figure4-clock.json')
partials={}
for row in old['scores']['beginning']['paired_points']:
    partials[round(row['grid_time_s']/.16)]=row
assert len(partials)==51
posts=[]
for i,(d,r,c) in enumerate(zip(folders,traces,cmds,strict=True)):
    assert r['python']==c['python']==str(root/'env'/('phasecoder-independent' if i else 'phasecoder')/'bin/python')
    assert c['source_commit']==read(base/'locks/sources.json')['phasecoder']['commit']
    assert c['checkpoint_files']==cmds[0]['checkpoint_files'] and c['model_sha256']==old['model_source_sha256']
    assert c['checkpoint_files'] and all(sha(root/'src/phasecoder'/name)==v for name,v in c['checkpoint_files'].items())
    assert r['ticks']==list(range(154)) and set(r['plotted_ticks'])==gold.keys()
    assert r['source_sha256']==old['audio']['sha256'] and r['vad_sha256']==old['vad']['sha256']
    assert r['markers_sha256']==sha(marker_file)
    assert {k for k,s in zip(r['ticks'],r['sources'],strict=True) if s=='fresh'}==set(r['fresh_inference_ticks'])
    if i:assert r['fresh_inference_ticks']==r['ticks']
    else:
        assert {k for k,s in zip(r['ticks'],r['sources'],strict=True) if s=='phase-task3-clock'}==partials.keys()
    assert sha(d/'probabilities.npz')==r['probabilities_sha256']
    with np.load(d/'probabilities.npz',allow_pickle=False) as store:posts.append(store['azimuth'])
assert not (folders[0]/'probabilities.npz').samefile(folders[1]/'probabilities.npz')
assert posts[0].shape==posts[1].shape==(154,38)
assert np.array_equal(*posts) and traces[0]['masks']==traces[1]['masks']
rows=[]
for tick,angle in sorted(gold.items()):
    p=posts[0][tick]
    predicted=int(np.argmax(p[:37]))*10-180
    if tick in partials:
        assert predicted==partials[tick]['observed_deg'] and (p.argmax()==37)==partials[tick]['no_source']
    rows.append(dict(tick=tick,published_angle_deg=angle,predicted_angle_deg=predicted,
                     no_source=bool(p.argmax()==37),error_deg=abs((predicted-angle+180)%360-180)))
errors=np.array([r['error_deg'] for r in rows])
matched=int((errors==0).sum())
mean=float(errors.mean())
assert matched==traces[0]['plotted_exact_angles'] and mean==traces[0]['plotted_mean_absolute_difference_deg']
out=dict(recording=old['audio']['file'],source_sha256=old['audio']['sha256'],markers_sha256=sha(marker_file),
         raw_inference_receipts=[sha(d/'recordings.json') for d in folders],checkpoint_files=cmds[0]['checkpoint_files'],
         python=[c['python'] for c in cmds],ticks=154,paired_probabilities=posts[0].size,
         differing_probabilities=int(np.count_nonzero(posts[0]!=posts[1])),plotted=len(rows),matching_directions=matched,
         within_ten_degrees=int((errors<=10).sum()),mean_difference_from_plotted_model_deg=mean,
         masks=traces[0]['masks'],points=rows)
dest=inputs/'phase-figure4-raster-paired.json'
dest.write_text(json.dumps(out,indent=2)+'\n')
print(out['ticks'],out['paired_probabilities'],matched,mean)

control=root/'outputs/phase-figure4-order-control'
if (control/'layout.json').is_file():
    candidate=read(control/'recordings.json')
    assert candidate['ticks']==traces[0]['ticks'] and candidate['plotted_ticks']==traces[0]['plotted_ticks']
    for key in ('source_sha256','vad_sha256','markers_sha256','python','time_reference','frames_per_window_16k','hop_at_16k'):
        assert candidate[key]==traces[0][key]
    for k in ('source_commit','packages','checkpoint_files','python'):
        assert read(control/'command.json')[k]==cmds[0][k]
    repo=root/'src/phasecoder'
    file='phasecoder_jax/phasecoder_model.py'
    upstream=subprocess.check_output(['git','-C',repo,'show',cmds[0]['source_commit']+':'+file],text=True)
    modified=(repo/file).read_text()
    a=upstream.index('    mic_positional_embedding = jnp.repeat(')
    b=upstream.index('\n\n',a)
    i=modified.index('    # Patches flatten (frame, microphone)')
    j=modified.index('\n\n',i)
    before=modified[:i]+upstream[a:b]+modified[j:]
    assert hashlib.sha256(before.encode()).hexdigest()==traces[0]['model_sha256']
    assert hashlib.sha256(modified.encode()).hexdigest()==candidate['model_sha256']
    assert sha(control/'probabilities.npz')==candidate['probabilities_sha256']
    with np.load(control/'probabilities.npz',allow_pickle=False) as stored:
        alt=stored['azimuth']
    assert alt.shape==posts[0].shape and np.isfinite(alt).all()
    report=dict(source_sha256=candidate['source_sha256'],primary_receipt_sha256=sha(dest),
                paper_order_receipt_sha256=sha(control/'recordings.json'),checkpoint_files=cmds[0]['checkpoint_files'],
                release_code_fragment=upstream[a:b],paper_layout_code_fragment=modified[i:j],frames=33,microphones=8,
                positions=264,changed_microphone_identity=int(np.count_nonzero(np.repeat(np.arange(8),33)!=np.tile(np.arange(8),33))),
                probability_values=alt.size,changed_values=int(np.count_nonzero(alt!=posts[0])),
                posterior_max_abs=float(abs(alt-posts[0]).max()),
                published_directions=out['plotted'],results={name:{key:r[key] for key in ('plotted_exact_angles','plotted_within_10_deg',
                                            'plotted_mean_absolute_difference_deg','masks')} for name,r in [('release',traces[0]),('paper_patch_order',candidate)]})
    path=inputs/'phase-figure4-microphone-order.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(report['changed_microphone_identity'],report['changed_values'],candidate['plotted_exact_angles'],
          candidate['plotted_mean_absolute_difference_deg'])

tracked=root/'outputs/phase-figure4-tracked-control'
if (tracked/'recordings.json').is_file():
    candidate=read(tracked/'recordings.json')
    for k in ('model_sha256','source_sha256','vad_sha256','ticks','plotted_ticks','time_reference','markers_sha256','python'):
        assert candidate[k]==traces[0][k]
    assert read(tracked/'command.json')==dict(cmds[0],tracked_microphones=True)
    assert sha(tracked/'probabilities.npz')==candidate['probabilities_sha256']
    with np.load(tracked/'probabilities.npz',allow_pickle=False) as saved:
        actual=saved['azimuth']
    assert actual.shape==posts[0].shape and np.isfinite(actual).all()
    plotted=candidate['plotted_ticks']
    before,after=(10*p[:,:37].argmax(axis=1)-180 for p in (posts[0],actual))
    errors=np.asarray([abs((after[t]-gold[t]+180)%360-180) for t in plotted])
    assert np.count_nonzero(errors==0)==candidate['plotted_exact_angles'] and len(errors)==67
    summary=dict(
        source_audio_sha256=candidate['source_sha256'],source_vad_sha256=candidate['vad_sha256'],
        tracked_coordinates=candidate['tracked_geometry'],original_sha256=sha(folders[0]/'recordings.json'),
        tracked_sha256=sha(tracked/'recordings.json'),ticks=len(actual),plotted=len(plotted),
        changed_probabilities=int(np.count_nonzero(actual!=posts[0])),
        changed_plotted_directions=int(np.count_nonzero(after[plotted]!=before[plotted])),
        compared={name:{key:r[key] for key in ('plotted_exact_angles','plotted_within_10_deg',
                    'plotted_mean_absolute_difference_deg','masks')}
                  for name,r in [('nominal',traces[0]),('measured',candidate)]})
    (inputs/'phase-figure4-tracked-coordinates.json').write_text(json.dumps(summary,indent=2)+'\n')
