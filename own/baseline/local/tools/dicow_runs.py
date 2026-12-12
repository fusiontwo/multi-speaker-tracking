"""Validate a complete paper-decoder run from its reference cuts, hypotheses, runtime and error counts."""
from collections import Counter
import csv
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

import yaml
from native_speaker_batches import speaker_pairs

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
conditions = [
    ('AMI SDM','ami-sdm',16,14.5,18.6,'ami/ami-sdm_cutset_test'),
    ('AMI IHM-mix','ami-ihm',16,11.0,15.2,'ami/ami-ihm-mix_cutset_test'),
    ('NOTSOFAR-1 Small-SDM','nsf',160,16.0,26.6,'notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset'),
    ('LibriSpeechMix 1 speaker','lsmix-1',2620,1.7,1.8,'librispeechmix/librispeechmix_cutset_test-clean-1mix'),
    ('LibriSpeechMix 2 speakers','lsmix-2',2620,2.1,3.1,'librispeechmix/librispeechmix_cutset_test-clean-2mix'),
    ('LibriSpeechMix 3 speakers','lsmix-3',2620,3.3,21.7,'librispeechmix/librispeechmix_cutset_test-clean-3mix'),
    ('Libri2Mix both','libri2-both',3000,9.7,9.7,'librimix/librimix_cutset_libri2mix_test-clean_noisy'),
    ('Libri2Mix clean','libri2-clean',3000,3.8,3.5,'librimix/librimix_cutset_libri2mix_test-clean'),
    ('Libri3Mix both','libri3-both',3000,27.7,38.6,'librimix/librimix_cutset_libri3mix_test-clean_noisy'),
    ('Libri3Mix clean','libri3-clean',3000,16.0,31.6,'librimix/librimix_cutset_libri3mix_test-clean'),
]

def reference_path(stem):
    return root/'data/manifests'/(stem+'.jsonl.gz')

def aligned_path(suffix,independent=False):
    directory=root/'data/manifests-diar'
    if independent:
        return directory/f'independent-{suffix}.jsonl.gz'
    if suffix=='ami-sdm':
        return directory/'ami/ami-sdm_cutset_test.jsonl.gz'
    name='dicow-'+suffix if suffix in ('ami-ihm','nsf') else suffix
    return directory/(name+'.jsonl.gz')

def predicted_path(suffix,independent=False):
    prefix='independent-' if independent else ''
    return root/'data/manifests-diar/predicted'/(prefix+suffix+'.jsonl.gz')

def direct_run(suffix,independent=False):
    name=f'dicow-independent-{suffix}-diar-direct' if independent else f'dicow-{suffix}-diar-direct-ctc'
    return native_path(root/'outputs'/name)

def primary_path(suffix,mask):
    name='dicow-'+suffix+'-'+('diar' if mask else 'oracle')
    primary=root/'outputs'/(name+'-ctc')
    native=native_path(primary)
    if (native/'score.json').is_file():
        return native
    old=root/'outputs'/name
    return old if not (primary/'score.json').is_file() and (old/'score.json').is_file() else primary

def native_path(path):
    return path.with_name(path.name+'-native')

def cuda_ctc_build():
    proof=json.loads((base/'evidence/inputs/dicow-cuda-ctc-raw-pilots.json').read_bytes())['runs']
    assert [r['corpus'] for r in proof]==['ami','lsmix']
    source=root/'src/ts-asr-cuda-ctc'
    files={'cuda_recurrence_sha256':base/'recipes/dicow_ctc_recurrence.py',
           'ctc_implementation_sha256':source/'src/models/dicow/decoding.py',
           'generation_implementation_sha256':source/'src/models/dicow/generation.py'}
    identity={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files.items()}
    for pilot in proof:
        assert len(pilot['real_ctc_states']['checks'])==5 and pilot['real_ctc_states']['calls']>=5
        assert all(pilot['optimized_runtime'][k]==digest for k,digest in identity.items())
        assert Path(pilot['optimized_runtime']['source'])==source
    return identity


def group_cuda_ctc(group):
    # Only new groups switch implementation. An interrupted group keeps the original
    # runtime identity, including when its completed token batches are reused.
    assert group.name.startswith('group-') and group.parent.parent==root/'outputs'
    history=group/'speaker-batches/identity.json'
    if history.exists():
        source=Path(json.loads(history.read_bytes())['runtime']['source'])
        if source in (root/'src/ts-asr',root/'src/ts-asr-compact-ctc'):
            return False
        assert source==root/'src/ts-asr-cuda-ctc'
    elif not (root/'src/ts-asr-cuda-ctc/src/models/dicow/decoding.py').is_file():
        return False
    cuda_ctc_build()
    return True

def audit_native_ami(suffix,mask,repeat=False,direct=False):
    if suffix not in ('ami-sdm','ami-ihm'):
        return
    channel=suffix.removeprefix('ami-')
    mode='diar-direct' if direct else ('diar' if mask else 'oracle')
    assert not direct or mask
    if repeat:
        audit_native_ami(suffix,mask,direct=direct)
    name=f'dicow-independent-{suffix}-{mode}-native' if repeat else f'dicow-{suffix}-{mode}-ctc-native'
    scorer=root/'env'/('dicow-paper' if repeat else 'dicow-independent')/'bin/python'
    folder=root/'outputs'/name
    with (folder/'.audit.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        for script,tag in [('verify_dicow_ami_scores.py','word-errors'),('verify_dicow_emma_score.py','emma-score')]:
            evidence=base/'evidence/inputs'/f'{name}-all-{tag}.json'
            if evidence.exists():
                saved=json.loads(evidence.read_bytes())
                assert saved['run']==name and saved['recordings']==16
                continue
            subprocess.run([scorer,base/'tools'/script,channel,mode,'--native',*(['--repeat'] if repeat else [])],check=True)
        if direct and suffix=='ami-sdm':
            comparison=base/'evidence/inputs'/('dicow-direct-sdm-'+('independent' if repeat else 'primary')+'-full.json')
            if not comparison.is_file():
                subprocess.run([scorer,base/'tools/compare_dicow_direct_sdm.py',*(['--independent'] if repeat else [])],check=True)
        if repeat:
            paired=base/'evidence/inputs'/f'dicow-{suffix}-{mode}-native-paired.json'
            if paired.is_file():
                saved=json.loads(paired.read_bytes())
                assert saved['runs']==[f'dicow-{suffix}-{mode}-ctc-native',name] and len(saved['rows'])==16
            else:
                subprocess.run([scorer,base/'tools/compare_dicow_ami_runs.py',channel,mode,'--native'],check=True)

def cuts(path):
    with gzip.open(path,'rt') as stream:return [json.loads(line) for line in stream]

def batch_layout(folder, inputs, mask=False):
    full = speaker_pairs(cuts(inputs))
    receipts = sorted(folder.glob('group-*/attempt-*/completed.json'))
    name = 'diarization.jsonl.gz' if mask else 'reference.jsonl.gz'
    parts = [r.parent/name for r in receipts]
    if not parts:
        parts = sorted(folder.glob('*/'+('diarization.jsonl.gz' if mask else 'meeting.jsonl.gz')))
    actual = [pair for p in parts for pair in speaker_pairs(cuts(p))]
    missing = Counter(full)-Counter(actual)
    added = Counter(actual)-Counter(full)
    return dict(expected_batches=len(full),observed_batches=len(actual),matching_batches=len(full)-sum(missing.values()),
                missing_batches=sum(missing.values()),unexpected_batches=sum(added.values()),
                order_matches=(full==actual),first_missing=next(iter(missing),None),first_unexpected=next(iter(added),None))

def scored_recordings(folder):
    for receipt in sorted(folder.glob('group-*/attempt-*/completed.json')):
        meta=json.loads(receipt.read_bytes())
        report=receipt.parent/meta['report']
        assert hashlib.sha256(report.read_bytes()).hexdigest()==meta['sha256']
        subset=cuts(receipt.parent/'reference.jsonl.gz')
        with report.open() as stream:
            rows=list(csv.DictReader(stream))
        by_id={row['session_id']:row for row in rows}
        assert len(rows)==len(by_id)==len(subset)
        for cut in subset:
            uid=cut['id'] if cut['type']=='MixedCut' else cut['recording']['id']
            yield receipt.parent,report,cut,by_id.pop(uid)
        assert not by_id

def restore_noise_inputs(suffix, reference, python):
    if suffix not in ('libri2-both', 'libri3-both'):
        return
    with gzip.open(reference, 'rt') as stream:
        for line in stream:
            noise = json.loads(line)['tracks'][-1]['cut']
            assert noise['id'] == 'noise'
            if not Path(noise['recording']['sources'][0]['source']).is_file():
                speakers = '2' if suffix == 'libri2-both' else '3'
                subprocess.run([python, base/'tools/restore_dicow_librimix_noise.py', speakers, '--restore-only'], check=True)
                return

def verify_decoder_inputs(part,reference,subset,aligned):
    if (part/'decode/batch-origins.jsonl').is_file():
        from verify_dicow_batch_checkpoints import check_trace
        batch_inputs=cuts(part/'diarization.jsonl.gz') if aligned else subset
        check_trace(part/'decode',part.parent/'speaker-batches',len(speaker_pairs(batch_inputs)),part.parent)
    config_file,=(part/'decode').rglob('.hydra/config.yaml')
    config=yaml.safe_load(config_file.read_bytes())
    training=config['training']
    assert training['decode_only'] and not training['do_train']
    assert training['generation_num_beams']==5 and training['per_device_eval_batch_size']==2
    assert config['decoding']['decoding_ctc_weight']==0.2
    assert Path(config['model']['whisper_model']).samefile(root/'models/dicow')
    path,=config['data']['eval_cutsets']
    assert Path(path).samefile(reference)
    mask_paths=config['data'].get('eval_diar_cutsets')
    if aligned is None:
        assert not mask_paths
        return
    path,=mask_paths
    mask=part/'diarization.jsonl.gz'
    assert Path(path).samefile(mask)
    assert cuts(mask)==[aligned[row['id']] for row in subset]

def verify_run(folder,reference,count,environment,mask,aligned_manifest=None):
    score=folder/'score.json'
    if not score.is_file():return None
    reference_cuts=cuts(reference)
    roster={r['id']:r for r in reference_cuts}
    assert len(reference_cuts)==len(roster)==count
    aligned=None
    if mask:
        if aligned_manifest is None:
            suffix,=(c[1] for c in conditions if reference.resolve()==reference_path(c[-1]).resolve())
            manifest_path=predicted_path if '-diar-direct-' in folder.name else aligned_path
            aligned_manifest=manifest_path(suffix,environment=='dicow-independent')
        if '-diar-direct-' in folder.name:
            provenance=json.loads(aligned_manifest.with_name(aligned_manifest.name+'.receipt.json').read_bytes())
            assert provenance['speaker_ids']=='predicted RTTM'
            assert provenance['output_sha256']==hashlib.sha256(aligned_manifest.read_bytes()).hexdigest()
        rows=cuts(aligned_manifest)
        aligned={row['id']:row for row in rows}
        assert len(rows)==len(aligned)==count and aligned.keys()==roster.keys()
    cutsets=folder/'cutsets.json'
    if cutsets.is_file():
        manifest=json.loads(cutsets.read_bytes())
        assert manifest['ref']==hashlib.sha256(reference.read_bytes()).hexdigest()
        assert manifest['diar']==(hashlib.sha256(aligned_manifest.read_bytes()).hexdigest() if mask else None)
    expected={r['id'] if r['type']=='MixedCut' else r['recording']['id'] for r in reference_cuts}
    assert len(expected)==count
    weights=json.loads((base/'locks/hub.json').read_text())['dicow']['revision']
    git=json.loads((base/'locks/sources.json').read_text())['ts-asr']['commit']
    receipts=list(folder.glob('group-*/attempt-*/completed.json'))
    if receipts:
        parts=[(p.parent,p.parent/'reference.jsonl.gz') for p in receipts]
        for receipt in receipts:
            meta=json.loads(receipt.read_text())
            assert hashlib.sha256((receipt.parent/meta['report']).read_bytes()).hexdigest()==meta['sha256']
    else:
        parts=[(p.parent,p) for p in folder.glob('*/meeting.jsonl.gz')]
    observed=[]
    scores={}
    for part,ref in parts:
        runtime=json.loads((part/'decode/runtime.json').read_text())
        assert runtime['python']==str(root/'env'/environment/'bin/python')
        assert runtime['weights']==weights and runtime['git']==git
        if 'source' in runtime:
            source=Path(runtime['source'])
            assert source in (root/'src/ts-asr',root/'src/ts-asr-compact-ctc',root/'src/ts-asr-cuda-ctc')
            if source==root/'src/ts-asr-cuda-ctc':
                assert all(runtime[k]==digest for k,digest in cuda_ctc_build().items())
                trace=part/'decode/ctc-recurrence.json'
                if trace.is_file():
                    assert json.loads(trace.read_bytes())['calls']>0
                else:
                    recovered=[json.loads(line) for line in (part/'decode/batch-origins.jsonl').read_text().splitlines()]
                    assert recovered and all(r['mode']=='same-environment recovery' for r in recovered)
            assert runtime['ctc_implementation_sha256']==hashlib.sha256((source/'src/models/dicow/decoding.py').read_bytes()).hexdigest()
            if 'generation_implementation_sha256' in runtime:
                assert runtime['generation_implementation_sha256']==hashlib.sha256((source/'src/models/dicow/generation.py').read_bytes()).hexdigest()
        subset=cuts(ref)
        assert all(r==roster[r['id']] for r in subset)
        observed.extend(r['id'] for r in subset)
        verify_decoder_inputs(part,ref,subset,aligned)
        logs=list((part/'decode').rglob('all_session_wer.csv'))
        assert len(logs)==1
        with logs[0].open() as stream:
            for row in csv.DictReader(stream):
                uid=row['session_id']
                assert uid not in scores
                for name in ('ref.json','tcp_wer_hyp.json'):
                    assert (logs[0].parent/'wer'/uid/name).is_file()
                scores[uid]=(int(row['tcp_errors']),int(row['tcp_length']))
    assert len(observed)==len(set(observed))==count and set(observed)==set(roster)
    assert set(scores)==expected
    with (folder/'all_session_wer.csv').open() as stream:
        combined=list(csv.DictReader(stream))
    assert len(combined)==count and scores=={r['session_id']:(int(r['tcp_errors']),int(r['tcp_length'])) for r in combined}
    actual=100*sum(v[0] for v in scores.values())/sum(v[1] for v in scores.values())
    summary=json.loads(score.read_text())
    assert summary['recordings']==count and math.isclose(actual,summary['tcpWER_percent'],abs_tol=1e-9)
    if (folder/'cutsets.json').exists() and 'batch_order' in json.loads((folder/'cutsets.json').read_text()):
        assert batch_layout(folder,aligned_manifest if mask else reference,mask)['order_matches']
    return actual


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--select-cuda-ctc',type=Path,required=True)
    print(int(group_cuda_ctc(parser.parse_args().select_cuda_ctc.resolve())))
