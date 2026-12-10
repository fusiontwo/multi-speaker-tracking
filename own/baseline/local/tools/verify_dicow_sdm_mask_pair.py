"""Compare both raw DiariZen front ends and their true decoder conditioning on the full AMI SDM roster."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from transformers import WhisperFeatureExtractor

from dicow_runs import aligned_path, base, root
from native_speaker_batches import speaker_pairs

src=root/'src/ts-asr'
sys.path[:0]=[str(src/'src'),str(src)]
from data.local_datasets import LhotseLongFormDataset, load_cutsets


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    inputs=base/'evidence/inputs'
    outputs=root/'outputs'
    sources=read(base/'locks/sources.json')
    path='src/data/local_datasets.py'
    assert (src/path).read_bytes()==subprocess.check_output(['git','-C',src,'show',sources['ts-asr']['commit']+':'+path])
    roles=('diarizen-gpu-batch4-sdm','diarizen-independent-sdm-3')
    folders=[outputs/name for name in roles]
    records=[{r['uri']:r for r in read(f/'recordings.json')} for f in folders]
    manifests=[aligned_path('ami-sdm',rep) for rep in (False,True)]
    assert not manifests[0].samefile(manifests[1])
    contents=[gzip.decompress(p.read_bytes()) for p in manifests]
    frontend=read(inputs/'dicow-diarization-intermediates.json')
    control,=[r for r in frontend if r['dataset']=='ami-sdm']
    b_source=read(outputs/'dicow-independent-ami-sdm-diar-native/mask-origin.json')
    assert sha(manifests[0])==control['cutset_sha256'] and sha(manifests[1])==b_source['manifest_sha256']
    assert sha(folders[1]/'command.json')==b_source['source_command_sha256']
    cuts=[[json.loads(line) for line in blob.splitlines()] for blob in contents]
    assert contents[0]==contents[1] and len(cuts[0])==len(records[0])==len(records[1])==16
    counts={}
    for cut in cuts[0]:
        uid=cut['recording']['id'].removeprefix('sdm_')
        hashes=[r[uid]['input_sha256'] for r in records]
        observed=[sha(f/(uid+'.rttm')) for f in folders]
        assert all(observed[i]==records[i][uid]['output_sha256'] for i in range(2))
        assert hashes[0]==hashes[1]==sha(Path(cut['recording']['sources'][0]['source']))
        counts[uid]=dict(supervisions=len(cut['supervisions']),speakers=len({s['speaker'] for s in cut['supervisions']}),
                         wave_sha256=hashes[0],rttm_sha256=observed)
    pairs=[speaker_pairs(rows) for rows in cuts]
    assert pairs[0]==pairs[1]
    feature=WhisperFeatureExtractor.from_pretrained(str(root/'models/dicow'),local_files_only=True)
    mask_outputs=[]
    for path in manifests:
        cutset,=load_cutsets([str(path)],False)
        example=next(iter(cutset)).truncate(duration=30.0,preserve_id=True)
        dataset=LhotseLongFormDataset(cutset)
        dataset.feature_extractor=feature
        speakers=sorted({s.speaker for s in example.supervisions})
        mask_outputs.append({sid:np.ascontiguousarray(dataset.get_stno_mask(example,sid)) for sid in speakers})
    left,right=mask_outputs
    assert left.keys()==right.keys() and all(np.array_equal(left[sid],right[sid]) for sid in left)
    profile={sid:dict(shape=arr.shape,hash=hashlib.sha256(arr.tobytes()).hexdigest(),max_sum_error=float(np.abs(arr.sum(axis=-1)-1).max()))
             for sid,arr in left.items()}
    assert all(v['max_sum_error']<1e-5 for v in profile.values())
    score=read(inputs/'dicow-ami-sdm-diar-ctc-native-all-emma-score.json')
    counts_score=read(inputs/'dicow-ami-sdm-diar-ctc-native-all-word-errors.json')
    assert score['native_tcpwer_percent']==score['emma_tcpwer_percent']==counts_score['totals']['tcp']['wer_percent']
    result=dict(roles=roles,source_revision=sources['ts-asr']['commit'],source_file_sha256=sha(src/'src/data/local_datasets.py'),
                raw_rttm_roster_sha256=[sha(p/'recordings.json') for p in folders],compressed_sha256=[sha(p) for p in manifests],
                plain_cutset_sha256=hashlib.sha256(contents[0]).hexdigest(),full_alignment_bytes=len(contents[0]),
                recordings=counts,total_supervisions=sum(r['supervisions'] for r in counts.values()),first_native_masks=profile,
                pilot_uid=example.id,pilot_seconds=30,feature_config_sha256=sha(root/'models/dicow/preprocessor_config.json'),
                public_frontend_control=control,primary_tcpwer_percent=score['native_tcpwer_percent'],
                primary_errors=counts_score['totals']['tcp'],independent_scores_pending_at_check=True,
                scope='Original front-end inputs, independent RTTMs, exact full cutsets and ordered targets checked. Native four-channel masks checked on the first 30 s. Paper per-meeting mask and ASR output hashes are unavailable.')
    output=inputs/'dicow-ami-sdm-diar-native-mask-pair.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(len(counts),result['total_supervisions'],list(profile),score['native_tcpwer_percent'],flush=True)


if __name__=='__main__':
    main()
