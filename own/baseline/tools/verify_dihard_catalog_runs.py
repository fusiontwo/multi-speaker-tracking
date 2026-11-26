"""Verify fresh one-recording DIHARD runs, including native scoring, input identity and LS-EEND repeat logits."""
import hashlib
import json
from math import isclose
from pathlib import Path
import re

import h5py
import numpy as np
from pyannote.core import Segment, Timeline
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import GreedyDiarizationErrorRate


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
output = root/'outputs'
evidence = base/'evidence/inputs'
catalog = read(evidence/'dihard-public-recording.json')
uid = catalog['recording']
corpus = root/'data/dihard-catalog'
sample = corpus/'desc/addenda/LDC2022S14.rttm'
assert sha(sample)==catalog['catalog_rttm_sha256']
reference = load_rttm(sample)[uid]
uem = Timeline([Segment(0,catalog['seconds'])],uri=uid)
previous = 'DIHARD.SpeakerDiarization.Benchmark.test'
old_hyp = load_rttm(corpus/(previous+'.rttm'))
assert set(old_hyp)==set(catalog['published_eval_roster'])
historical = GreedyDiarizationErrorRate(collar=0,skip_overlap=False)
historical(reference, old_hyp[uid], uem=uem)
old_scores, = [line.split()[1:] for line in (corpus/(previous+'.eval')).read_text().splitlines()
               if line.split()[:1]==[uid]]
offsets = {'total':1,'correct':2,'false alarm':4,'missed detection':6,'confusion':8}
components = {k:float(historical[k]) for k in offsets}
assert abs(100*float(abs(historical))-float(old_scores[0])) <= .005
assert all(abs(v-float(old_scores[offsets[k]])) <= .005000001 for k,v in components.items())
report = dict(recording=uid,available_recordings=1,test_roster=259,
              local_evaluation_region_seconds=[0,catalog['seconds']],original_uem_available=False,
              reference_seconds=catalog['speaker_seconds'],audio_sha256=catalog['catalog_audio_sha256'],
              previous_release_control=dict(published_DER_percent=float(old_scores[0]),
                  recomputed_DER_percent=100*float(abs(historical)),component_seconds=components,
                  minus_printed_component_seconds={k:v-float(old_scores[offsets[k]]) for k,v in components.items()}),
              measurements={})
measures = report['measurements']
p = output/'community-benchmark-dihard3-sample'
record, = read(p/'recordings.json')
details = p/'native-details'/(uid+'.json')
assert record['input_sha256']==report['audio_sha256'] and record['reference_sha256']==sha(sample)
assert sha(details)==record['unrounded_annotation_and_score_sha256'] and sha(p/record['observation_file'])==record['output_sha256']
score = read(p/'score.json')
assert score['in_memory'] and isclose(score['DER_percent'],100*read(details)['components']['diarization error rate'])
measures['community']=dict(DER_percent=score['DER_percent'],native_score_sha256=sha(details),rttm_sha256=record['output_sha256'])
for name in ['diarizen','diarizen-v2']:
    p = output/(name+'-dihard3-sample')
    record, = read(p/'recordings.json')
    assert record['uri']==uid and record['input_sha256']==report['audio_sha256']
    assert sha(p/(uid+'.rttm'))==record['output_sha256']
    score = p/'dscore.txt'
    overall, = re.findall(r'^\*+ OVERALL \*+\s+([\d.]+)',score.read_text(),re.M)
    per_file, = re.findall(r'^'+uid+r'\s+([\d.]+)',score.read_text(),re.M)
    assert isclose(float(per_file),float(overall),abs_tol=1e-10)
    measures[name]=dict(DER_percent=float(overall),dscore_sha256=sha(score),rttm_sha256=record['output_sha256'])

ls_runs = []
for environment, tag in [('lseend',''),('lseend-independent','independent-')]:
    p = output/('lseend-native-'+tag+'dihard3-sample')
    config = read(p/'configuration.json')
    assert config['python']==str(root/'env'/environment/'bin/python')
    assert config['checkpoint_sha256']==read(base/'locks/direct.json')['lseend/dih3.ckpt']['sha256']
    record, = read(p/'recordings.json')
    assert record['raw_sha256']==report['audio_sha256'] and record['uid']==uid
    logits = p/record['native_npy']
    assert sha(logits)==record['native_npy_sha256'] and list(np.load(logits).shape)==record['native_shape']
    post = p/(uid+'.h5')
    assert sha(post)==record['h5_sha256']
    oracle = p.with_name(p.name+'-oracle-sad')
    extra = read(oracle/'score.json')
    item, = extra['inputs']
    assert item['raw_sha256']==report['audio_sha256'] and item['posterior_sha256']==sha(post)
    assert extra['python']==config['python'] and item['output_sha256']==sha(oracle/post.name)
    with h5py.File(post) as raw, h5py.File(oracle/post.name) as processed:
        assert raw['T_hat'].shape==processed['T_hat'].shape==tuple(record['native_shape'])
    ls_runs.append(dict(environment=environment,native_logits_sha256=sha(logits),shape=record['native_shape'],
                        pcm_8k_sha256=record['pcm_8k_wav_sha256'],DER_percent=read(p/'score.json')['DER_percent'],
                        oracle_SAD_DER_percent=extra['DER_percent'],oracle_output_sha256=item['output_sha256']))
assert all(ls_runs[0][key]==ls_runs[1][key] for key in ('native_logits_sha256','shape','pcm_8k_sha256','DER_percent','oracle_SAD_DER_percent'))
measures['lseend']=ls_runs
for latency in ['30.4','1.04','0.64','0.32']:
    p = output/('nemo-dihard3-sample-'+latency)
    row, = map(json.loads,(p/'audio.jsonl').read_text().splitlines())
    assert sha(Path(row['audio_filepath']))==report['audio_sha256'] and sha(Path(row['rttm_filepath']))==sha(sample)
    log = root/'logs'/(p.name+'.log')
    check = read(p/'canonical-score.json')
    assert check['raw_inference_log_sha256']==sha(log) and check['predictions_sha256']==sha(p/'predictions.pt')
    assert 'GPU available: False, used: False' in log.read_text() and 'Disabling autocast' in log.read_text()
    measures['nemotron-'+latency]=dict(DER_percent=check['native']['DER_percent'],native=check['native'],
            native_score_sha256=sha(p/'canonical-score.json'),predictions_sha256=check['predictions_sha256'],
            device='CPU; release evaluator disabled autocast',speaker_count_MAE=read(p/'score.json')['speaker_count_MAE'])
(evidence/'dihard-catalog-run-scores.json').write_text(json.dumps(report,indent=2)+'\n')
print({k: v['DER_percent'] if isinstance(v,dict) else v[0]['DER_percent'] for k,v in measures.items()})
