"""Check the six active model receipts, archived failure and independent first-epoch stop."""
import hashlib
import json
from pathlib import Path
from shutil import disk_usage

from evaluation.io import digest
from scripts.serial_experiments import save

Q=Path('results/metrics/baseline_qualification')
SP=Path('results/metrics/spatialnet_full_source_recovery')
LOG=Path('results/logs')
OBS=Path('results/observations')


def read(path):return Path(path).read_text()


def record(path):return json.loads(read(path))


def verify(path,expected):
    result=digest(path)
    if result!=expected:raise ValueError(f'Changed protected artifact: {path}')
    return result


def verify_weights():
    weights={}
    def file(path,receipt,key='checkpoint_sha256'):
        weights[str(path)]=verify(path,record(receipt)[key])
    file('checkpoints/beyond_der_local_baseline/averaged.pt',Q/'beyond_der/summary.json','weight_sha256')
    file(Q/'mca_four/selected.pt',Q/'mca_four/summary.json')
    file(Q/'mca_spatial_repair/selected.pt',Q/'mca_spatial_repair/summary.json')
    file(Q/'patse/room_71.pt',Q/'patse/export.json')
    file(SP/'milestone_2100.pt','results/metrics/spatialnet_intermediate_dev/2100/protocol.json','weights_sha256')
    file('checkpoints/arraydps/model_ckpt.pt','results/metrics/arraydps_libricss_pilot/run.json')
    phase=Path('vendor/phasecoder/checkpoints/v1');h=hashlib.sha256()
    for f in sorted(phase.rglob('*')):
        if f.is_file():
            h.update(str(f.relative_to(phase)).encode())
            with f.open('rb') as stream:
                while data:=stream.read(1024*1024):h.update(data)
    if h.hexdigest()!=record(LOG/'phasecoder_smoke.json')['checkpoint_tree_sha256']:
        raise ValueError('Original official PhaseCoder tree changed')
    weights[str(phase)]=h.hexdigest()
    return weights


def main():
    weights=verify_weights()
    ledger=record(OBS/'active_baseline_evidence.json')
    for entries in [ledger['artifacts'],*ledger['models'].values()]:
        for path,signature in entries.items():verify(path,signature)
    verify('configs/active_baselines_before_final_audit.json',ledger['registry'])
    finish=record(SP/'stop_epoch_001.json')
    if finish['updates']!=10000 or record(SP/'status.json')['status']!='stopped_after_validated_epoch':
        raise ValueError('Missing authorized first-epoch stop')
    weights[str(SP/'epoch_001.pt')]=verify(SP/'epoch_001.pt',finish['checkpoint_sha256'])
    verify(SP/'latest.pt',finish['resume_checkpoint_sha256'])
    for target,key in [('validation_001.json','validation_sha256'),('epoch_001.json','epoch_record_sha256')]:
        verify(SP/target,finish[key])
    acceptance=Q/'mca_acceptance/identity_stitched/transfer/summary.json'
    current=Q/'mca_spatial_repair/MTG_32000';archived=Q/'mca_four/MTG_32000'
    if not record(acceptance)['passed'] or record(current/'word_scores.json')['acceptance']!=digest(acceptance):
        raise ValueError('Wrong ASR acceptance')
    for r in record(current/'complete.json')['streams']:verify(r['file'],r['sha256'])
    failed=record(archived/'classification.json')
    verify(archived/'word_scores.json',failed['word_score'])
    if failed['benchmark_eligible']:raise ValueError('Failed run wrongly labelled')
    final=record(Q/'mca_final/independent.json')
    frozen=record(Q/'mca_final/frozen.json')
    verify(Q/'mca_final/frozen.json',final['selection'])
    if final['session']!=frozen['selected'] or final['session'] in frozen['excluded']:
        raise ValueError('Final evaluation is not disjoint')
    for filename,sha in frozen['file_sha256'].items():verify(filename,sha)
    verify(final['scores'],final['score_sha256']);verify(final['error_audit'],final['audit_sha256'])
    disk=disk_usage('.')
    save(LOG/'active_qualification_delivery.json',dict(active_models=len(ledger['models']),weights=weights,
        first_epoch=finish,actual_dev_word_comparison=digest(Q/'spatialnet/first_epoch/summary.json'),
        mca_independent=digest(Q/'mca_final/independent.json'),mca_dev_replication=digest(Q/'mca_acceptance/dev_replication.json'),
        accepted_separation=digest(acceptance),mca_paired_word_audit=digest(current/'paired_words.json'),
        observation_lineage=digest(Q/'mca_lineage/observations.json'),reports=digest(OBS/'active_baseline_evidence.json'),
        disk_free_bytes=disk.free,source_commit=record(LOG/'own_source_snapshot.json')['commit'],
        scope='Local models, specified inference branches and finite cohorts. Archived observations, checkpoints and original corpora preserved.'))


if __name__=='__main__':main()
