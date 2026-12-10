"""Bound the Podcast edit errors from output lengths and locate omissions at unique terminal words."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

from verify_moss_label_revisions import appendix_text, clean_no_speaker, errors, inputs, read, root, sha, split_clean_by_speaker


def lengths(reference, transcript):
    ref, hyp = map(appendix_text,(reference,transcript))
    ref_total,hyp_total=map(len,map(clean_no_speaker,(ref,hyp)))
    rr=[len(s) for s in split_clean_by_speaker(ref,implicit_single_speaker=False).values()]
    hh=[len(s) for s in split_clean_by_speaker(hyp,implicit_single_speaker=True).values()]
    assert sum(rr)==ref_total and sum(hh)==hyp_total
    n=max(len(rr),len(hh))
    # Sorted matching minimizes the sum of absolute length differences on a line.
    pair=zip(sorted(rr+[0]*(n-len(rr))),sorted(hh+[0]*(n-len(hh))),strict=True)
    return dict(ref_chars=ref_total,predicted_chars=hyp_total,lexical_lower_bound=abs(ref_total-hyp_total),
                speaker_lower_bound=sum(abs(r-h) for r,h in pair),ref_lengths=rr,hyp_lengths=hh)


def controls():
    cases=[('[S1]AB[S2]C','[S9]C[S5]AB',0,0),
           ('[S1]AA[S2]BB','[S1]AABB',0,4),
           ('[S1]AAA[S2]B','[S1]B',3,3)]
    for r,h,lexical,speaker in cases:
        obs=lengths(r,h)
        score=errors(r,h)
        assert (obs['lexical_lower_bound'],obs['speaker_lower_bound'])==(lexical,speaker)
        assert lexical<=score['cer_errors'] and speaker<=score['cp_errors']


def main(pilot):
    controls()
    base=inputs.parents[1]
    corpus=root/'data/moss-google/validation'
    meta=corpus/'metadata.jsonl'
    primary=root/'outputs/moss-google'
    score=read(primary/'score.json')
    assert sha(meta)==score['metadata_sha256']
    known=read(inputs/'moss-evaluation-label-history.json')['corpora']['google']
    assert sha(primary/'score.json')==known['run_score_sha256']['moss-google']
    anchors=read(inputs/'moss-podcast-stop-control.json')['terminal_matches']
    refs={r['file_name']:r['transcription'] for x in meta.read_bytes().splitlines() if (r:=json.loads(x))}
    assert set(refs)==set(known['recordings'])==set(anchors) and len(refs)==25
    released=read(base/'locks/moss-google.json')
    hashes={r['rfilename']:r['lfs']['sha256'] for r in released['files'] if r.get('lfs')}
    records={}
    totals=Counter()
    for name in sorted(refs)[:2] if pilot else sorted(refs):
        file=Path(name).with_suffix('.json').name
        previous=known['recordings'][name]
        assert sha(primary/file)==previous['receipt_sha256']['moss-google']==anchors[name]['prediction_sha256']
        raw=read(primary/file)
        assert sha(corpus/name)==raw['input_sha256']==previous['audio_sha256']==hashes['validation/'+name]
        text=raw['raw_text']
        reference=refs[name]
        assert hashlib.sha256(reference.encode()).hexdigest()==previous['current_reference_sha256']
        row=lengths(reference,text)
        full=previous['after']
        assert full['cp_valid'] and row['ref_chars']==full['cer_chars']==full['cp_chars']
        assert row['lexical_lower_bound']<=full['cer_errors'] and row['speaker_lower_bound']<=full['cp_errors']
        anchor=anchors[name]['terminal_3']
        early=anchor['matches']==1 and anchors[name]['last_reference_s']-anchor['unique_reference_end']>60
        common=dict(reference_sha256=previous['current_reference_sha256'],audio_sha256=raw['input_sha256'],
                    primary_sha256=sha(primary/file),cer_errors=full['cer_errors'],cp_errors=full['cp_errors'],**row)
        for key in ('ref_chars','predicted_chars','lexical_lower_bound','speaker_lower_bound','cer_errors','cp_errors'):
            totals[key]+=common[key]
        b=root/'outputs/moss-google-independent'/file
        if b.is_file():
            decoded=read(b)
            assert decoded['input_sha256']==raw['input_sha256'] and decoded['file_name']==raw['file_name']
            observed=decoded['generation']['observed']
            common['independent']=dict(prediction_sha256=sha(b),same_transcript=decoded['raw_text']==text,
                generated_tokens=observed['generated_tokens'],ended_with_eos=observed['last_token_id'] in observed['eos_token_ids'])
        if anchor['matches']==1:
            timestamps=list(re.finditer(r'\[([\d.]+)\]',reference))
            assert len(timestamps)%2==0
            turn,=anchor['reference_turns']
            mark=timestamps[2*turn+1]
            assert float(mark[1])==anchor['unique_reference_end']
            # Keep the original hypothesis and its text. This intervention changes the reference only.
            prefix=reference[:mark.end()]
            trimmed=errors(prefix,text)
            common['terminal_reference_control']=dict(turn=turn,anchor_words=anchor['words'],reference_end_s=float(mark[1]),
                omitted_reference_seconds=anchors[name]['last_reference_s']-float(mark[1]),prefix_errors=trimmed,
                suffix_characters=full['cer_chars']-trimmed['cer_chars'])
            if early:
                totals['early_unique_anchors']+=1
                totals['early_anchored_suffix_chars']+=common['terminal_reference_control']['suffix_characters']
                totals['early_anchored_cer_error_change']+=full['cer_errors']-trimmed['cer_errors']
                totals['early_anchored_cp_error_change']+=full['cp_errors']-trimmed['cp_errors']
        records[name]=common
    n=totals['ref_chars']
    # The published scores and prospective tolerances are kept in the audited evaluation ledger.
    with (base/'master_evaluation.csv').open() as f:
        cells={r['metric']:r for r in csv.DictReader(f) if r['model']=='moss' and r['dataset']=='Podcast'}
    assert set(cells)=={'CER_percent','cpCER_percent','delta_cp_pp'}
    metrics={}
    for key,bound,num in [('CER_percent','lexical_lower_bound','cer_errors'),('cpCER_percent','speaker_lower_bound','cp_errors')]:
        cell=cells[key]
        metrics[key]=dict(published=float(cell['published_score']),tolerance=float(cell['allowed_tolerance']),
                          observed=100*totals[num]/n,lower_bound_given_lengths=100*totals[bound]/n)
        if not pilot:
            assert abs(metrics[key]['observed']-float(cell['environment_a_score']))<1e-9
    result=dict(scope='Length-only lower bounds on the fixed complete transcripts. Reference-prefix comparisons on unique three-word endings are diagnostic only.',
                dataset_revision=released['sha'],checkpoint_revision=raw['runtime']['checkpoint'],
                raw_score_sha256=sha(primary/'score.json'),metadata_sha256=sha(meta),counts=dict(totals),metrics=metrics,
                recordings=records)
    tag='pilot' if pilot else 'full'
    (inputs/f'moss-podcast-error-bounds-{tag}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(len(records),dict(totals),metrics)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
