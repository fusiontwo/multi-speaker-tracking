"""Compare released meeting GT and the original NOTSOFAR Challenge normalizer to the scored references."""
import ast
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import runpy
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHARED = runpy.run_path(str(HERE/'cross_reference.py'))
sha = SHARED['sha']
read_verified = SHARED['read_verified']
REV = '38a418ea0e3ff3e87ef79de367a0485eb4cf49e5'
RAW = 'https://raw.githubusercontent.com/microsoft/NOTSOFAR1-Challenge/' + REV + '/'


def fetch(url):
    with urlopen(url, timeout=8) as response:
        b = response.read(2_000_001)
    assert 0 < len(b) <= 2_000_000
    return b


def main():
    a = json.loads((HERE/'recovery/verified/nsf-oracle-a.json').read_bytes())
    cross = json.loads((HERE/'cross-reference.json').read_bytes())
    assert sha((HERE/'cross-reference-registration.md').read_bytes()) == cross['registration_sha256']
    source = Path(a['identity']['tree'])
    norm, _ = SHARED['normalizer']('dicow_gt_owner',source,ROOT/'.artifacts/src/ts-asr',a['identity']['commit'])
    tree = json.loads(fetch('https://api.github.com/repos/microsoft/NOTSOFAR1-Challenge/git/trees/'+REV+'?recursive=1'))
    blob_ids = {obj['path']:obj['sha'] for obj in tree['tree'] if obj['type'] == 'blob'}
    assert not tree['truncated']
    hashes = {}
    def verified(path):
        b = fetch(RAW+path)
        blob = hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        assert blob_ids[path] == blob
        hashes[path] = dict(sha256=sha(b), git_blob=blob)
        return b
    normdir='utils/text_norm_whisper_like/'
    for filename in ('english.py','basic.py','pre_english.json','english.json'):
        b = verified(normdir+filename)
        local=(source/'src/txt_norm'/filename).read_bytes()
        if filename.endswith('.py'):
            assert ast.dump(ast.parse(b))==ast.dump(ast.parse(local))
        else:
            assert b==local
    selector = verified(normdir+'__init__.py')
    assert b'elif txt_norm == "chime8":' in selector and b'return EnglishTextNormalizer()' in selector
    scoring=verified('utils/scoring.py')
    assert all(x in scoring for x in [b"tn: str | Callable = 'chime8'",b'words=row.text',
               b"pd.merge(sess2meet_id, gt_utt_df, on='meeting_id', how='left')",b'ref_seglst.map(partial(normalize_segment, tn=tn))'])
    loader=verified('inference_pipeline/load_meeting_data.py')
    assert b"transcription_file = meeting_subdir / 'gt_transcription.json'" in loader and b'gt_utt_df = pd.read_json(transcription_file)' in loader
    assert b"gt_utt_dfs.append(gt_utt_df)" in loader and b"if return_close_talk:" in loader
    release = ROOT/'.artifacts/data/nsf-audio/benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG'
    folder,=(Path(a['receipt']).parent/'exp').glob('*/test*/0/wer')
    meeting_hashes={}
    records={}
    counts=Counter()
    flagged=[]
    max_drift=0
    manifest=Path(a['identity']['inputs']['manifest'])
    read_verified(manifest,a['identity']['inputs']['manifest_sha256'])
    with gzip.open(manifest,'rt') as stream:
        for line in stream:
            cut=json.loads(line)
            uid=cut['recording']['id']
            meeting='_'.join(uid.split('_')[1:3])
            raw=(release/meeting/'gt_transcription.json').read_bytes()
            meeting_hashes[meeting]=sha(raw)
            ref=read_verified(folder/uid/'ref.json',a['per_session'][uid]['ref_sha256'])
            words=0
            for j,(gt,sup,refrow) in enumerate(zip(json.loads(raw),cut['supervisions'],json.loads(ref),strict=True)):
                assert (gt['speaker_id'],gt['text'])==(sup['speaker'],sup['text'])
                assert (refrow['session_id'],refrow['speaker'])==(uid,gt['speaker_id'])
                drift=max(abs(gt[k]-refrow[k]) for k in ('start_time','end_time'))
                max_drift=max(max_drift,drift)
                assert drift<1e-8
                normalized=norm(gt['text'])
                assert normalized==refrow['words']
                words+=len(normalized.split())
                if gt['text'].startswith('#ignore'):
                    flagged.append(dict(recording=uid,meeting=meeting,meeting_row=j,source_id=sup['id'],
                                        raw=gt['text'],normalized=normalized,timed_words=gt['word_timing']))
            assert words==a['per_session'][uid]['length'] and uid not in records
            records[uid]=dict(meeting=meeting,rows=j+1,words=words,scored_ref_sha256=sha(ref))
            counts.update(rows=j+1,words=words)
    assert {r['source_id'] for r in flagged}=={r['source_id'] for r in cross['changed_rows']}
    assert (len(records),len(meeting_hashes),counts['rows'],counts['words'])==(160,80,38662,235740)
    result=dict(**counts,recordings=len(records),meetings=len(meeting_hashes),flagged=len(flagged),
                flagged_distinct_meeting_rows=len({(r['meeting'],r['meeting_row']) for r in flagged}),max_timestamp_drift_seconds=max_drift)
    report=dict(result=result,challenge_commit=REV,source_url=RAW,pinned_files=hashes,gt_root=str(release),gt_files=meeting_hashes,
          registration_sha256=sha((HERE/'challenge-reference-registration.md').read_bytes()),verifier_sha256=sha(Path(__file__).read_bytes()),
          native_manifest_sha256=a['identity']['inputs']['manifest_sha256'],records=records, flagged=flagged)
    p=HERE/'challenge-reference.json'
    tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(report,indent=1)+'\n')
    tmp.replace(p)
    print(result)


if __name__=='__main__':
    main()
