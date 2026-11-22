"""Run the actual author token scorer and expose reference-selection bugs."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import subprocess

from evaluation.io import digest, read_jsonl


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args()
    root=Path(a.root);out=root/'scorer_parity';out.mkdir(exist_ok=False)
    summary=json.loads((root/'summary.json').read_text())
    if (root/'scores.jsonl').exists():
        scores=read_jsonl(root/'scores.jsonl')
        selected=summary['corrected_dev_min']
        row=next(r for r in scores if all(r[k]==selected[k] for k in ['lmwt','word_insertion_penalty']))
        predictions=row['utterances']
    else:
        predictions=read_jsonl(root/'predictions.jsonl')
    references=out/'references.txt';hypotheses=out/'hypotheses.txt'
    references.write_text(''.join(r['utterance_id']+' '+' '.join(r['reference'])+'\n' for r in predictions))
    hypotheses.write_text(''.join(r['utterance_id']+' '+' '.join(r['hypothesis'])+'\n' for r in predictions))
    script='vendor/pykaldi2_libricss/example/OpenCSS/local/utt_wer.py'
    command=['.venv/bin/python',script,str(hypotheses),str(references)]
    result=subprocess.run(command,capture_output=True,text=True)
    (out/'author_scorer.log').write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError('Original scorer failed; see retained log')
    pattern=re.compile(r'^(\S+) err: (\d+) ref_len: (\d+)$')
    actual={m[1]:(int(m[2]),int(m[3])) for line in result.stdout.splitlines() if (m:=pattern.match(line))}
    assert len(actual)==len(predictions)
    for row in predictions:
        assert actual[row['utterance_id']]==(row['word_errors'],row['reference_words'])
    # Test raw prefix lookup in the actual author reporting function, using
    # actual acoustic decoder order. Never use this bug to change predictions.
    author_path=Path('vendor/libricss_official/asr/python/get_wer.py')
    spec=importlib.util.spec_from_file_location('libricss_author_wer',author_path)
    author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
    by_id={r['utterance_id']:r for r in predictions}
    all_path=root/'all_decoder_outputs.jsonl' if (root/'all_decoder_outputs.jsonl').exists() else root/'asr/hypotheses.jsonl'
    frozen=summary.get('corrected_dev_min') or json.loads((root/'protocol.json').read_text())['selection']
    decoded=next(r for r in read_jsonl(all_path) if all(r[k]==frozen[k] for k in ['lmwt','word_insertion_penalty']))
    order=list(decoded['hypotheses'])
    lines=[f'{key} err: {by_id[key]["word_errors"]} ref_len: {by_id[key]["reference_words"]}' for key in order]
    collisions=[]
    for row in predictions:
        target=row['utterance_id'];matched=next(line for line in lines if line[:len(target)]==target)
        observed=author.find_line(lines,target)
        if matched.split()[0]!=target:
            collisions.append(dict(requested=target,matched=matched.split()[0],
                expected=[row['word_errors'],row['reference_words']],author=list(observed)))
    audit=dict(status='actual_author_edit_distance_parity_passed',utterances=len(predictions),
        word_errors=sum(v[0] for v in actual.values()),reference_words=sum(v[1] for v in actual.values()),
        author_scorer_sha256=digest(script),author_reporter_sha256=digest(author_path),
        command=command,returncode=result.returncode,raw_prefix_collisions=len(collisions),collisions=collisions,
        reporting_corrections=['Use exact utterance keys; raw prefix lookup can match utterance_1 to utterance_10.',
            'Reset totals for each decoder setting; author pick_setup accumulates E/R across settings.',
            'The stored ordered-grid cumulative score isolates the accumulation issue using exact IDs; it is not full bug-for-bug reporter output.'],
        original_predictions_unchanged=True)
    (out/'summary.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:audit[k] for k in ['status','utterances','raw_prefix_collisions']}),flush=True)


if __name__=='__main__':main()
