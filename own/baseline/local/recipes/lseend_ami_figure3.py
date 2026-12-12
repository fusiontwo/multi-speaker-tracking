"""Compare AMI development prefixes with the published, smoothed duration curve."""
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from pyannote.core import Segment
from lseend_ami import ROOT, SOURCE, gen_ref, DiarizationErrorRate

base=Path(__file__).resolve().parents[1]
inputs=base/'evidence/inputs'
run=ROOT/'outputs/lseend-native-dev'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def percent(components):
    return float(100*sum(components[k] for k in ('confusion','missed detection','false alarm'))/components['total'])


def main():
    curve=read(inputs/'lseend-ami-figure3-curve.json')
    source=read(inputs/'lseend-ami-source-to-score.json')
    dev={r['recording']:r for r in source['records'] if r['split']=='dev'}
    raw={r['uid']:r for r in read(run/'recordings.json')}
    assert dev.keys()==raw.keys() and len(raw)==18
    for name,r in raw.items():
        assert sha(run/(name+'.h5'))==r['h5_sha256']==dev[name]['posterior_files_sha256'][0]
    # The oracle run preserved a seekable Kaldi command for each verified original WAV.
    # Its reference files are the same, while hypotheses here come from the regular native run.
    references=ROOT/'outputs/lseend-native-dev-oracle-sad'
    cfg=yaml.safe_load((run/'evaluation.yaml').read_bytes())
    cfg['data']['val_data_dir']=str(references)
    for filename in ('segments','utt2spk','reco2dur'):
        assert sha(references/filename)==sha(run/filename)
    times=[100,200,600,1000,1400,1800,2200,2400]
    metrics={t:DiarizationErrorRate(collar=0,skip_overlap=False) for t in times}
    complete=DiarizationErrorRate(collar=0,skip_overlap=False)
    def measure(ref,hyp,detailed):
        for t,metric in metrics.items():
            # The released scorer represents time in 10 ms reference frames.
            cutoff=Segment(0,t*100)
            metric(ref.crop(cutoff),hyp.crop(cutoff))
        return complete(ref,hyp,detailed=detailed)
    gen_ref(cfg,str(run),measure,threshold=.5,median=1)
    assert complete.accumulated_==read(run/'score.json')['components']
    vertices=curve['vertices']
    pub=np.interp(times,[p['seconds'] for p in vertices],[p['smoothed_DER'] for p in vertices])
    durations={line.split()[0]:float(line.split()[1]) for line in (run/'reco2dur').read_text().splitlines()}
    rows=[]
    for t,p in zip(times,pub):
        c={k:float(v) for k,v in metrics[t].accumulated_.items()}
        rows.append(dict(seconds=t,recordings=len(raw),recordings_at_least_this_long=sum(d>=t for d in durations.values()),
                         full_inference_prefix_DER=percent(c),components=c,smoothed_plot_DER=p,
                         unsmoothed_minus_plot_pp=percent(c)-p))
    merged={}
    folders=[]
    combined={}
    for role in ('pilot','remaining'):
        folder=ROOT/'outputs'/('lseend-native-figure3-100s-'+role)
        score=read(folder/'score.json')
        assert score['prefix_seconds']==100
        config=read(folder/'configuration.json')
        assert config['checkpoint_sha256']==read(run/'configuration.json')['checkpoint_sha256']
        for r in read(folder/'recordings.json'):
            uid=r['uid']
            assert uid not in merged and sha(folder/r['native_npy'])==r['native_npy_sha256']
            assert r['raw_sha256']==dev[uid]['edinburgh_wav_sha256'] and r['full_resampled_sha256']==dev[uid]['wave_8k_sha256']
            assert r['native_shape']==[1000,4]
            merged[uid]=r
        for k,v in score['components'].items():
            combined[k]=combined.get(k,0)+v
        folders.append(dict(output=folder.name,native_score_sha256=sha(folder/'score.json'),recordings_sha256=sha(folder/'recordings.json')))
    assert merged.keys()==raw.keys()
    info=dict(seconds=100,recordings=18,speaker_decisions=18*4000,changed_decisions=sum(r['changed_decisions'] for r in merged.values()),
              changed_frames={k:v['changed_decision_frames'] for k,v in sorted(merged.items()) if v['changed_decision_frames']},
              DER=percent(combined),components=combined,unsmoothed_minus_plot_pp=percent(combined)-pub[0],runs=folders)
    result=dict(figure_sha256=curve['figure_sha256'],scorer_sha256=sha(SOURCE/'metrics.py'),native_full_sha256=sha(run/'score.json'),
                full_recordings_DER=percent(complete.accumulated_),native_prefix=info,prefixes=rows,
                scope='Each meeting contributes until its end. Published per-cutoff aggregation, unsmoothed values and smoothing parameters are unavailable.')
    target=inputs/'lseend-ami-figure3-prefix-scores.json'
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print([(r['seconds'],round(r['full_inference_prefix_DER'],5),round(r['smoothed_plot_DER'],2)) for r in rows],info['DER'],info['changed_decisions'])


if __name__=='__main__':
    main()
