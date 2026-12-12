"""Measure reference-order differences with the corpus authors' TextGrid readers."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from verify_moss_ali_chain import base, inputs, read, root, sha

source_commit = '692a034fd510f1720f547c2c91e0fbadc9c24bf2'
base_url = 'https://raw.githubusercontent.com/yufan-aslp/AliMeeting/' + source_commit + '/asr/local/'
source_hashes = {'alimeeting_process_textgrid.py':'81c19659a15264295577c416373d691bde8eb1be',
                 'aishell4_process_textgrid.py':'1851b5fc222c7a007088ff0146b3e66e3c9ef216',
                 'alimeeting_data_prep_test.sh':'632c34a51f0434bb58d668cedd71d909a2509e3f'}
source = root/'docs/m2met-ali-sot/asr/local'
pattern = re.compile(r'\[([\d.]+)\]\[(S\d+)\](.*?)\[([\d.]+)\](?=\s*(?:\[[\d.]+\]\[S\d+\]|$))',re.S)
scorer = root/'src/sglang-eval'
sys.path[:0] = [str(scorer), str(base/'recipes')]
from benchmarks.metrics.transcribe_diarize_metrics import clean_no_speaker, _char_stats, cp_cer_stats
from moss_text_scoring import appendix_text


def digest(items):
    return hashlib.sha256(json.dumps(items,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def sources():
    source.mkdir(parents=True,exist_ok=True)
    for name, expected in source_hashes.items():
        path = source/name
        if not path.is_file():
            with urlopen(base_url+name,timeout=25) as response:
                raw=response.read()
        else:
            raw=path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==expected
        if not path.exists():
            path.write_bytes(raw)
    assert b'python local/alimeeting_process_textgrid.py --path $mars_dir --no-overlap $no_overlap --mars True' in (source/'alimeeting_data_prep_test.sh').read_bytes()


def read_turns(corpus, name, path, mapping, workspace):
    uid = Path(name).stem if corpus=='AliMeeting' else path.stem
    (workspace/'wav.scp').write_text(uid+'\n')
    (workspace/'textgrid.flist').write_text(str(path)+'\n')
    script = source/('alimeeting_process_textgrid.py' if corpus=='AliMeeting' else 'aishell4_process_textgrid.py')
    extra = ['--mars','True'] if corpus=='AliMeeting' else []
    subprocess.run([root/'env/m2met-textgrid/bin/python',script,'--path',workspace,'--no-overlap','False',*extra],check=True)
    rows = [(workspace/n).read_text().splitlines() for n in ('segments_all','utt2spk_all','text_all')]
    turns = []
    for seg,spk,text in zip(*rows,strict=True):
        key,session,start,end=seg.split()
        sid,owner=spk.split(maxsplit=1)
        tid,_,words=text.partition(' ')
        assert key==sid==tid and session==uid and owner.startswith(uid+'-')
        if words.strip():
            turns.append((mapping[owner[len(uid)+1:]], words.strip(), start, end))
    return turns


def measure(label, pred):
    ref,hyp=map(appendix_text,(label,pred))
    a=_char_stats(clean_no_speaker(ref),clean_no_speaker(hyp))
    b=cp_cer_stats(ref,hyp)
    assert b.valid
    return dict(cer_errors=a.errors,cer_chars=a.ref_chars,cp_errors=b.errors,cp_chars=b.ref_chars)


def compare(corpus,pilot):
    is_ali=corpus=='AliMeeting'
    data=root/'data'
    metadata=data/('alimeeting/moss-far-mean.jsonl' if is_ali else 'moss-aishell/validation/metadata.jsonl')
    proof=inputs/('moss-alimeeting-first-17-pair.json' if is_ali else 'moss-aishell-original-first-17-pair.json')
    pair=read(proof)
    assert sha(metadata)==pair['metadata_sha256']
    names=list(map(json.loads,metadata.read_text().splitlines()))
    assert len(names)==20
    labels=read(inputs/'moss-aishell-reference.json')
    ais={r['published']:r for r in labels['items']}
    scores={}
    folders=['moss-ali-mean','moss-alimeeting-independent'] if is_ali else ['moss-aishell-original','moss-aishell-original-independent']
    for folder in folders:
        path=root/'outputs'/folder/'score-first-17.json'
        assert sha(path) in [(v['score_sha256']) for v in (pair['ordered_prefix']['scores'] if is_ali else pair['runs']).values()]
        scores[folder]={r['sample']:r for r in read(path)['appendix']['samples']}
    results={}
    for item in names[:1] if pilot else names:
        name=item['file_name']
        if is_ali:
            src=pair['recordings'][name]
            tg=data/'alimeeting/TextGrid/far'/Path(src['released_textgrid']).name
            original_sha=src['textgrid_sha256']
            mapping={k:f'S{v:02d}' for k,v in item['speakers'].items()}
        else:
            src=ais[Path(name).name]
            tg=data/'aishell4/test/TextGrid'/(src['uid']+'.TextGrid')
            original_sha=src['TextGrid_sha256']
            mapping={k:v[0] for k,v in src['exact_speaker_mapping'].items()}
        assert sha(tg)==original_sha
        with TemporaryDirectory() as wd:
            author=read_turns(corpus,name,tg,mapping,Path(wd))
        existing=item['transcription']
        assert not pattern.sub('',existing).strip()
        stored=[(sp,txt.strip(),start,end) for start,sp,txt,end in pattern.findall(existing)]
        assert Counter(r[:2] for r in author)==Counter(r[:2] for r in stored)
        # Count content positions, independently of rounding or formatting at segment endpoints.
        changed=[i for i,(a,b) in enumerate(zip(stored,author,strict=True)) if a[:2]!=b[:2]]
        revised=''.join(f'[{start}][{sp}]{words}[{end}]' for sp,words,start,end in author)
        streams=lambda turns: {k:[v[1] for v in turns if v[0]==k] for k in mapping.values()}
        speaker_order_equal=streams(stored)==streams(author)
        row=dict(textgrid_sha256=original_sha, segments=len(stored),changed_content_positions=len(changed),
                 first_changed_position=(changed[0] if changed else None),
                 same_per_speaker_order=speaker_order_equal,
                 stored_content_sha256=digest([r[:2] for r in stored]),challenge_content_sha256=digest([r[:2] for r in author]),
                 stored_label_sha256=hashlib.sha256(existing.encode()).hexdigest(),
                 challenge_label_sha256=hashlib.sha256(revised.encode()).hexdigest(),
                 rounded_start_ties=sum(n-1 for n in Counter(Decimal(r[2]) for r in author).values()))
        if name in scores[folders[0]]:
            paths=[root/'outputs'/f/(Path(name).stem+'.json') for f in folders]
            expected=[pair['recordings'][name][k]['prediction_sha256'] for k in ('first','independent')] if is_ali else [pair['paired'][Path(name).name][k] for k in ('first','independent')]
            assert [sha(p) for p in paths]==expected
            left,right=[read(p) for p in paths]
            assert left['raw_text']==right['raw_text']
            a,b=[measure(ref,left['raw_text']) for ref in (existing,revised)]
            assert all(all(scores[f][name][k]==v for k,v in a.items()) for f in folders)
            if speaker_order_equal:
                assert a['cp_errors']==b['cp_errors'] and a['cp_chars']==b['cp_chars']
            row.update(predictions_sha256=expected,stored=a,challenge=b)
        results[name]=row
    totals={}
    for label in ('stored','challenge'):
        combined=Counter()
        for row in results.values():
            if label in row:
                combined.update(row[label])
        totals[label]=dict(combined,cer_percent=100*combined['cer_errors']/combined['cer_chars'],
                           cp_percent=100*combined['cp_errors']/combined['cp_chars'])
    return dict(metadata_sha256=sha(metadata),pair_sha256=sha(proof),recordings=results,totals=totals,
                scored=sum('stored' in r for r in results.values()),rows_with_order_differences=sum(
                    r['changed_content_positions']>0 for r in results.values()))


def main(pilot):
    sources()
    lock=read(base/'locks/moss-scorer.json')
    assert all(sha(scorer/n)==v for n,v in lock['files'].items() if n.startswith('benchmarks/metrics/'))
    dest=inputs/('moss-meeting-challenge-turn-order-'+('pilot' if pilot else 'full')+'.json')
    runs={c:compare(c,pilot) for c in ('AliMeeting','AISHELL-4')}
    if not pilot:
        sample=read(inputs/'moss-meeting-challenge-turn-order-pilot.json')
        for corpus,detail in sample['corpora'].items():
            for n,r in detail['recordings'].items():
                assert runs[corpus]['recordings'][n]==r
    result=dict(challenge_commit=source_commit,source_files={base_url+n:dict(blob=s,sha256=sha(source/n)) for n,s in source_hashes.items()},
                scorer_revision=lock['revision'],corpora=runs,scope='TextGrid ordering control from M2MeT with overlap retained. Predictions fixed. Only 17 previously paired meetings per corpus are scored in the full reference audit. This does not establish the private MOSS evaluation implementation.')
    if dest.exists():
        assert result==read(dest)
    else:
        dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for c,r in runs.items():
        print(c,r['rows_with_order_differences'],r['totals'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args().pilot)
