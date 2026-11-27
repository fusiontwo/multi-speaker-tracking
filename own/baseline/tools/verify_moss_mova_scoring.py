"""Compare OpenMOSS's MOVA and the SGLang collaborator's scorers on the same two Movies decodes."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch
from urllib.request import urlopen

from verify_moss_corpus_reducer import appendix_text, clean_no_speaker, cp_cer_stats, _char_stats, base, root, inputs, sha
from benchmarks.metrics.transcribe_diarize_metrics import split_clean_by_speaker


def source():
    lock=json.loads((base/'locks/moss-mova-eval.json').read_bytes())
    folder=root/'src'/('mova-eval-'+lock['commit'][:12])
    for name, entry in lock['files'].items():
        path=folder/name
        if not path.is_file():
            with urlopen(entry['url'],timeout=45) as response:
                data=response.read()
            assert hashlib.sha256(data).hexdigest()==entry['sha256']
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        assert sha(path)==entry['sha256']
    sys.path.insert(0,str(folder/'evaluation/metrics/cpcer'))
    import speaker_metrics
    return speaker_metrics


def mova_errors(score,predictions,references):
    result=score(predictions,references,return_detailed=True)
    counts=[(r['error_chars'],r['ref_chars']) for r in result['sample_details']]
    assert len(counts)==result['num_samples']==len(predictions)
    assert tuple(map(sum,zip(*counts,strict=True)))==(result['total_errors'],result['total_chars'])
    return counts


def compare(metrics,references,predictions):
    mova_cer=mova_errors(metrics.cer_without_speaker,predictions,references)
    mova_cp=mova_errors(metrics.cp_cer,predictions,references)
    with patch.object(metrics,'remove_punct',clean_no_speaker):
        mova_clean=mova_errors(metrics.cp_cer,predictions,references)
    result=[]
    for i,(ref,hyp) in enumerate(zip(references,predictions,strict=True)):
        cer=_char_stats(clean_no_speaker(ref),clean_no_speaker(hyp))
        cp=cp_cer_stats(ref,hyp)
        ref_speakers=split_clean_by_speaker(ref,implicit_single_speaker=False)
        hyp_speakers=split_clean_by_speaker(hyp,implicit_single_speaker=True)
        if cp.valid:
            _,edits,_=metrics._minimum_permutation_assignment(ref_speakers,hyp_speakers)
            assert (edits,sum(map(len,ref_speakers.values())))==(cp.errors,cp.ref_chars)
        result.append(dict(mova_cer=mova_cer[i],mova_cp=mova_cp[i],mova_with_collaborator_clean=mova_clean[i],
                           mova_also_matching_eligibility=mova_clean[i] if cp.valid else (0,0),
                           collaborator_cer=(cer.errors,cer.ref_chars),collaborator_cp=(cp.errors,cp.ref_chars),
                           collaborator_cp_eligible=cp.valid))
    return result


def main(full):
    metrics=source()
    # The last two cases distinguish an untagged hypothesis from an empty reference.
    examples=[('[S01]你，好[S2]a','[S9]你好[S1]a',(0,3),(0,3)),
              ('[S1]A/B','[S1]AB',(1,3),(0,2)),('[S1]甲','甲',(1,1),(0,1)),
              ('','[S1]甲',(1,0),(0,0))]
    checks=compare(metrics,[r for r,_,_,_ in examples],[h for _,h,_,_ in examples])
    for row,(_,_,mova,sgl) in zip(checks,examples,strict=True):
        assert row['mova_cp']==mova and row['collaborator_cp']==sgl
    corpus=root/'data/moss-movies/validation'
    metadata=corpus/'metadata.jsonl'
    refs={r['file_name']:r['transcription'] for line in metadata.read_bytes().splitlines() if (r:=json.loads(line))}
    pair=json.loads((inputs/'moss-movies-paired-800.json').read_bytes())
    assert len(refs)==len(pair['items'])==800 and sha(metadata)==pair['metadata_sha256']
    # Two consecutive nonempty real recordings plus all preceding examples.
    items=pair['items'] if full else pair['items'][:3]
    sources={}
    hypotheses=[]
    for item in items:
        uid=item['sample']
        audio=corpus/uid
        assert sha(audio)==item['audio_sha256']
        outputs=[root/'outputs'/name/(audio.stem+'.json') for name in ('moss-movies-paper','moss-movies-independent')]
        assert not outputs[0].samefile(outputs[1]) and list(map(sha,outputs))==item['prediction_sha256']
        a,b=(json.loads(p.read_bytes())['raw_text'] for p in outputs)
        assert a==b and hashlib.sha256(a.encode()).hexdigest()==item['raw_text_sha256'][0]==item['raw_text_sha256'][1]
        sources[uid]=dict(audio=sha(audio),predictions=list(map(sha,outputs)))
        hypotheses.append(appendix_text(a))
    counts=compare(metrics,[appendix_text(refs[u]) for u in sources],hypotheses)
    rows={uid:dict(sources=sources[uid],**r) for uid,r in zip(sources,counts,strict=True)}
    totals={}
    for key in checks[0]:
        if key=='collaborator_cp_eligible':
            continue
        errors,chars=map(sum,zip(*(r[key] for r in counts),strict=True))
        totals[key]=dict(errors=errors,reference_characters=chars,percent=100*errors/chars)
    changes={}
    chain=['mova_cp','mova_with_collaborator_clean','mova_also_matching_eligibility','collaborator_cp']
    for before,after in zip(chain,chain[1:]):
        changed=[u for u,row in rows.items() if row[before]!=row[after]]
        changes[before+' to '+after]=dict(affected=len(changed),first=changed[:3])
    versions={pkg:importlib.metadata.version(pkg) for pkg in ('jiwer','rapidfuzz','scipy','pyannote.metrics','pyannote.core')}
    result=dict(scorer_lock_sha256=sha(base/'locks/moss-mova-eval.json'),collaborator_scorer_sha256=sha(base/'locks/moss-scorer.json'),
                package_versions=versions,paired_inputs_sha256=sha(inputs/'moss-movies-paired-800.json'),
                metadata_sha256=sha(metadata),samples=len(rows),eligible=sum(r['collaborator_cp_eligible'] for r in counts),
                controls=checks,totals=totals,stage_changes=changes,rows=rows,
                scope='Both decodes have identical texts. Both scorers receive the same Appendix A.2 strings. MOVA is published by the same organization for its video-generation benchmark. Its use for the transcription paper has not been established. Diagnostic scoring only.')
    path=inputs/f'moss-mova-scorer-{len(rows)}.json'
    data=json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    if path.is_file():
        assert path.read_text()==data
    else:
        path.write_text(data)
    if full:
        # Change only the printed ID. Keeping the original turn order matters
        # when differently spelled labels for the same speaker are interleaved.
        affected={}
        canonical=lambda text: re.sub(r'\[S(\d+)\]',lambda m:f'[S{int(m[1])}]',text)
        for uid,hyp in zip(sources,hypotheses,strict=True):
            row=rows[uid]
            if not row['collaborator_cp_eligible']:
                continue
            ref=appendix_text(refs[uid])
            with patch.object(metrics,'remove_punct',clean_no_speaker):
                repaired,=mova_errors(metrics.cp_cer,[canonical(hyp)],[canonical(ref)])
            assert repaired==row['collaborator_cp']
            if repaired!=row['mova_with_collaborator_clean']:
                affected[uid]=dict(before=row['mova_with_collaborator_clean'],after=repaired,
                    hypothesis_labels=sorted(metrics.split_by_speaker(hyp)),
                    canonical_labels=sorted(metrics.split_by_speaker(canonical(hyp))))
        alias=dict(input_comparison_sha256=sha(path),eligible=result['eligible'],affected=affected,
                   verified_equal=all(r['collaborator_cp_eligible'] or r['collaborator_cp']==(0,0) for r in counts))
        alias_path=inputs/'moss-mova-speaker-ids.json'
        encoded=json.dumps(alias,indent=2)+'\n'
        if alias_path.is_file():
            assert alias_path.read_text()==encoded
        else:
            alias_path.write_text(encoded)
    print(totals,changes,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    main(parser.parse_args().full)
