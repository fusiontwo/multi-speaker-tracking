"""Compare the release's normalized raw reference with the paper-era CHiME-8 normalizer."""
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ART = (HERE.parents[2]/'.artifacts').resolve()
CHIME = '1f937d5dae6c6ae7987aaa47b21c295ea746a141'
BUT = 'e869be0e7b70d1600d777041bd95d99ad54bc1ed'
ENGLISH = ('basic.py','english.py','english.json','pre_english.json')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def get(url):
    with urlopen(url, timeout=10) as response:
        data=response.read(1_000_001)
    assert 0<len(data)<=1_000_000
    return data


def bind(name, folder, url):
    hashes={}
    for filename in ENGLISH:
        data=(folder/filename).read_bytes()
        assert data==get(url+'/'+filename), (url,filename)
        hashes[filename]=sha(data)
    pkg=types.ModuleType(name)
    pkg.__path__=[str(folder)]
    sys.modules[name]=pkg
    return importlib.import_module(name+'.english').EnglishTextNormalizer(),hashes


def main():
    run=json.loads((HERE/'recovery/verified/nsf-oracle-a.json').read_bytes())
    assert sha(Path(run['receipt']).read_bytes())==run['receipt_sha256']
    native_root=Path(run['identity']['tree'])/'src/txt_norm'
    challenge_root=ART/'src/chime-utils/chime_utils/text_norm/whisper_like'
    raw='https://raw.githubusercontent.com'
    native_url=f'{raw}/BUTSpeechFIT/TS-ASR-Whisper/{BUT}/src/txt_norm'
    challenge_url=f'{raw}/chimechallenge/chime-utils/{CHIME}/chime_utils/text_norm/whisper_like'
    native,native_files=bind('but_paper_normalization',native_root,native_url)
    challenge,challenge_files=bind('chime_paper_normalization',challenge_root,challenge_url)
    challenge_selector=get(challenge_url.rsplit('/',1)[0]+'/__init__.py')
    native_selector=get(native_url+'/__init__.py')
    assert native_selector==(native_root/'__init__.py').read_bytes()
    assert b"t_norm == 'whisper_nsf'" in native_selector and b'return EnglishTextNormalizerNSF()' in native_selector
    assert b'elif txt_norm == "chime8":' in challenge_selector and b'return EnglishTextNormalizer()' in challenge_selector
    modes=['a little later','I’m ready','42$','twenty <ST/>']
    controls={s:[native(s),challenge(s)] for s in modes}
    assert controls[modes[0]]==['a little later']*2 and controls[modes[3]]==['twenty']*2
    assert all(controls[s][0]!=controls[s][1] for s in modes[1:3])
    manifest=Path(run['identity']['inputs']['manifest'])
    assert sha(manifest.read_bytes())==run['identity']['inputs']['manifest_sha256']
    folder,=(Path(run['receipt']).parent/'exp').glob('*/test*/0/wer')
    cfg,=Path(run['receipt']).parent.glob('outputs/*/*/.hydra/config.yaml')
    assert '  eval_text_norm: whisper_nsf' in cfg.read_text().splitlines()
    rows={}
    with gzip.open(manifest,'rt') as stream:
        for line in stream:
            cut=json.loads(line)
            uid=cut['recording']['id']
            assert uid not in rows and cut['start']==0
            session=run['per_session'][uid]
            ref=(folder/uid/'ref.json').read_bytes()
            assert sha(ref)==session['ref_sha256']
            word_counts=[0,0]
            differing=[]
            for sup,item in zip(cut['supervisions'],json.loads(ref),strict=True):
                s=sup['text']
                a,b=native(s),challenge(s)
                assert (item['session_id'],item['speaker'],item['words'])==(uid,sup['speaker'],a)
                word_counts[0]+=len(a.split())
                word_counts[1]+=len(b.split())
                if a!=b:
                    differing.append(dict(source_id=sup['id'],source_sha256=sha(s.encode()),
                                          native_sha256=sha(a.encode()),challenge_sha256=sha(b.encode())))
            assert word_counts[0]==session['length']
            rows[uid]=dict(ref_sha256=session['ref_sha256'],rows=len(cut['supervisions']),
                           differing=differing,native_words=word_counts[0],challenge_words=word_counts[1])
    assert len(rows)==len(run['per_session'])==160
    counts={key:sum(r[key] for r in rows.values()) for key in ('rows','native_words','challenge_words')}
    counts['changed_rows']=sum(len(r['differing']) for r in rows.values())
    counts['changed_recordings']=sum(bool(r['differing']) for r in rows.values())
    counts['distinct_changed_texts']=len({v['source_sha256'] for r in rows.values() for v in r['differing']})
    assert counts['native_words']==235740
    out=dict(registration_sha256=sha((HERE/'normalization-registration.md').read_bytes()),native_url=native_url,challenge_url=challenge_url,actual_decode_commit=run['identity']['commit'],
             native_files=native_files,challenge_files=challenge_files,manifest_sha256=sha(manifest.read_bytes()),
             config_sha256=sha(cfg.read_bytes()),archive_sha256=run['receipt_sha256'],controls=controls,
             result=counts,recordings=rows)
    bucket='BUT-FIT/EMMA_leaderboard-storage'
    listing_url='https://huggingface.co/api/buckets/'+bucket+'/tree'
    result_name='single_channel_gt_diar_results.json'
    result_url='https://huggingface.co/buckets/'+bucket+'/resolve/'+result_name
    listing=get(listing_url)
    objects=json.loads(listing)
    table=get(result_url)
    item,=[v for v in objects if v['path']==result_name]
    assert item['size']==len(table)
    submissions=json.loads(table)
    external=submissions['AlexP_SE-DiCoW']['results']['notsofar1-small-sdm']
    assert external['tcp_errors']==sum(external[key] for key in ('tcp_insertions','tcp_deletions','tcp_substitutions'))
    assert external['tcp_errors']/external['tcp_length']==external['tcp_wer']
    out['public_benchmark_counts']=dict(listing_url=listing_url,result_url=result_url,listing_sha256=sha(listing),
        result_sha256=sha(table),objects=objects,models=sorted(submissions),source_model='SE-DiCoW',
        separate_submission=True,condition='single_channel_gt_diar / notsofar1-small-sdm',metrics=external,
        reference_word_count_matches=external['tcp_length']==counts['native_words'],
        average_scored_speaker_count_matches=external['tcp_mean_scored_speaker']==run['identity']['inputs']['oracle_speaker_items']/160)
    dest=HERE/'reference-normalization.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(out,indent=1,ensure_ascii=False)+'\n')
    tmp.replace(dest)
    print(json.dumps(counts))


if __name__=='__main__':
    main()
