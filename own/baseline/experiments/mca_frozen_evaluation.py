"""Freeze the local MC system and evaluate one disjoint NOTSOFAR meeting selected without outcomes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from evaluation.io import digest,read_jsonl
from scripts.serial_experiments import save

Q=Path('results/metrics/baseline_qualification')
MODEL=Q/'mca_spatial_repair'
OUT=Q/'mca_final'
LOCK=OUT/'frozen.json'
ACCEPT=Q/'mca_acceptance/identity_stitched/transfer/summary.json'
REG=Path('results/manifests/sessions.jsonl')
SEED='NOTSOFAR six-baseline final disjoint recording v1'
FOLDERS=('notsofar_challenge_sc_nsd','notsofar_device_adaptation','notsofar_joint_checkpoint','notsofar_adapted_separation',
         'notsofar_challenge_nsd_spatial','notsofar_challenge_devices')
FILES=[MODEL/'selected.pt',MODEL/'protocol.json',ACCEPT,REG,Path('configs/mca_separation_acceptance.json'),
       *[Path(p) for p in ['baselines/mca_dcf_ds/infer_four_stream.py','baselines/mca_dcf_ds/continuous_mc.py',
         'baselines/mca_dcf_ds/author_mvdr.py','baselines/mca_dcf_ds/repair_spatial_transfer.py',
         'baselines/mca_dcf_ds/segment_exports.py','baselines/mca_dcf_ds/initial_clustering.py','baselines/mca_dcf_ds/kaldi_features.py',
         'experiments/notsofar_adapted_separation.py','experiments/notsofar_precursor.py','experiments/mca_rttm_words.py',
         'experiments/mca_rttm_error_audit.py','vendor/notsofar_challenge/configs/inference/inference_v1.yaml',
         'vendor/notsofar_challenge/asr/asr.py','vendor/notsofar_challenge/utils/scoring.py',
         'vendor/dcf_ds/local_gb/decode_dcfds_taslp_os.py','vendor/dcf_ds/local_gb/css_conformer/utils/audio_utils.py']]]


def read(p):return json.loads(Path(p).read_text())


def freeze():
    if LOCK.is_file():return
    excluded={'MTG_32000','MTG_30932'}
    for folder in FOLDERS:
        excluded.update(p.name for p in (Path('results/metrics')/folder).glob('**/MTG_*') if p.is_dir() and len(p.name)==9)
    eligible={}
    for s in read_jsonl(REG):
        if s['dataset']!='notsofar' or s['split']!='test' or s['session'] in excluded:continue
        devices=sorted(r['recording'] for r in s['recordings'] if r['channels']==7 and r['sample_rate']==16000)
        if devices:eligible[s['session']]='mc_plaza_0' if 'mc_plaza_0' in devices else devices[0]
    if not eligible:raise ValueError('No unused test meeting')
    sid=min(eligible,key=lambda id_:sha256((SEED+'|'+id_).encode()).hexdigest())
    if (MODEL/sid).exists():raise ValueError('Selected meeting already has a repair run')
    plan=dict(seed=SEED,selection='Minimum SHA256 of seed, vertical bar and session ID across unused seven-channel release-test meetings. Prefer plaza or first lexical available physical array. Eligibility uses only input format and archived session identities.',
        excluded=sorted(excluded),eligible=eligible,eligible_count=len(eligible),selected=sid,device=eligible[sid],
        roles={'MTG_32000':'Previously inspected release-test meeting used for diagnosis and development; exploratory.', 'MTG_30932':'Independent of training scenes, release-dev replication; not the final test.'},
        scope='This session is held out from the current MCA weight, threshold, decoder and RTTM-ASR decisions and the listed prior MCA pipelines. Other past methods may have processed its audio. A single held-out meeting cannot estimate corpus-wide performance.',
        local_checkpoint=str(MODEL/'selected.pt'),source_snapshot=read('results/logs/own_source_snapshot.json')['commit'],
        file_sha256={str(f):digest(f) for f in FILES},whisper_expected_sha256=__import__('scripts.notsofar_whisper_asset',fromlist=['HASH']).HASH,
        thresholds=dict(nsd_activity=.5,minimum_clip_seconds=.2,scoring_collar_seconds=5),
        commands=['.venv/bin/python -m experiments.mca_frozen_evaluation freeze',
            '.venv-gpu/bin/python -c \'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("experiments.mca_frozen_evaluation",run_name="__main__")\' evaluate'])
    OUT.mkdir(parents=True,exist_ok=True);save(LOCK,plan)


def evaluate():
    from baselines.mca_dcf_ds import infer_four_stream
    from experiments.mca_rttm_words import main as score
    from experiments.mca_rttm_error_audit import main as analyze
    lock=read(LOCK)
    for p,sha in lock['file_sha256'].items():
        if digest(p)!=sha:raise ValueError(f'Frozen source or weights changed: {p}')
    sid=lock['selected'];root=MODEL/sid
    if not (root/'complete.json').exists():
        infer_four_stream.main(['--model-dir',str(MODEL),'--session',sid,'--recording',lock['device'],
                                '--output',str(root),'--acceptance',str(ACCEPT)])
    score(root);analyze(root)
    s=root/'rttm_asr/summary.json';a=root/'rttm_asr/error_audit.json'
    save(OUT/'independent.json',dict(session=sid,device=lock['device'],split='test',selection=digest(LOCK),
        inference=digest(root/'complete.json'),scores=str(s),score_sha256=digest(s),error_audit=str(a),audit_sha256=digest(a),
        **{k:read(s)[k] for k in ('raw','separated')},scope=lock['scope']))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','evaluate'])
    if parser.parse_args().stage=='freeze':freeze()
    else:evaluate()
