"""Re-score fixed RSL QA outputs using the recorded prompts from RSR2015 Appendix A.

Preserve the archived DiCoW phrase assignment, question, source, and model output.
This is a separate local text-reference comparison.
"""
import argparse
from collections import Counter
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C
import pllm_gemma_run as runner
import pllm_score_independent as scorer_b

PAPER_URL = 'https://hal.science/hal-01926338/document'
PAPER_DOI = 'https://doi.org/10.1016/j.specom.2014.03.001'
TABLE_DIGEST = 'b45c69081ba300319933bbaaa4692d3f7f7403f5bff26c1fe4dd5070b12dc358'
OUTPUT = C.ART/'outputs/rsl-published-transcripts-20261209'


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def paper_prompts(pdf):
    page = subprocess.check_output(['pdftotext','-layout',str(pdf),'-'],text=True)
    table = page.split('Table A.13: List of the prompts recorded by all speakers',1)[1]
    body = table.split('Part III',1)[1].split('Speech material for Part I and II',1)[0]
    items = [re.split(r'\s{2,}',line.strip())[0] for line in body.splitlines() if line.strip()]
    fingerprint = hashlib.sha256(('\n'.join(items)+'\n').encode()).hexdigest()
    if len(items)!=30 or fingerprint!=TABLE_DIGEST:
        raise ValueError('The supplied manuscript differs from the verified 30-row Part I table')
    return {n:t for n,t in enumerate(items,1)}


def rebuild_answers(scene):
    audible = [s for s in scene['sources'] if not s['dropped']]
    for q in scene['qa']:
        if q['task']=='T3':
            q['answer'] = C.answer_t3(audible)
        elif q['task']=='T4':
            target = q['target_source']
            q['answer'] = C.answer_t4(None if target is None else scene['sources'][target])


def prepare(data, pdf, out, evidence=None, original_binding=None):
    paper = paper_prompts(pdf)
    manifest = data/'specs-rsl.jsonl'
    medoid_file = data/'rsl-transcripts.json'
    asr_file = data/'rsl-asr-dicow.json'
    asr = json.loads(asr_file.read_bytes())['transcripts']
    medoids = {int(k):v for k,v in json.loads(medoid_file.read_bytes())['consensus'].items()}
    corrections = {}
    if evidence is not None:
        checked = json.loads(evidence.read_bytes())
        assert runner.sha(original_binding)==checked['binding_sha256']
        initial = json.loads(original_binding.read_bytes())
        assert initial['archived_manifest_sha256']==runner.sha(manifest) and initial['table_sha256']==TABLE_DIGEST
        assert (out/'references.json').resolve()!=original_binding.resolve()
        corrections = checked['corrections']
        for member, altered in corrections.items():
            original = initial['recordings'][member]
            assert original['filename_id']==altered and original['archived_id']!=altered
            assert original['published_lexicon_asr_id'] in (None,altered)
            comparisons = list(checked['waveform_checks'][member].values())
            assert len(comparisons)>=3 and all(c['envelope_winner']==altered and
                                                c['filename']>c['archived'] for c in comparisons)
    lexicons = [{C.norm_text(words):p for p,words in source.items()} for source in (medoids,paper)]
    assert all(len(lexicon)==30 for lexicon in lexicons) and set(medoids)==set(paper)
    assignments = {}
    for member, transcription in sorted(asr.items()):
        ids = []
        for lexicon in lexicons:
            hit = difflib.get_close_matches(C.norm_text(transcription), lexicon, n=1, cutoff=0.6)
            ids.append(lexicon[hit[0]] if hit else None)
        raw_id = int(Path(member).stem.rsplit('_',1)[1])
        assignments[member] = dict(filename_id=raw_id, archived_id=ids[0], published_lexicon_asr_id=ids[1])
    scenes = lines(manifest)
    counts, changed_questions, used = Counter(), Counter(), set()
    for scene in scenes:
        original = [q['answer'] for q in scene['qa']]
        rebuild_answers(scene)
        assert original == [q['answer'] for q in scene['qa']]
        for source in scene['sources']:
            key = source['member']
            use = assignments[key]
            assert source['phrase']==use['filename_id'] and source['text']==medoids[use['archived_id']]
            source['text'] = paper[corrections.get(key,use['archived_id'])]
            used.add(key)
        rebuild_answers(scene)
        for before,q in zip(original,scene['qa'],strict=True):
            counts[q['task']]+=1
            changed_questions[q['task']]+=C.norm_text(before)!=C.norm_text(q['answer'])
    assert len(scenes)==1024 and set(counts.values())=={512} and len(counts)==4
    dest = out/'specs-rsl-published.jsonl'
    runner.install(dest, b''.join((json.dumps(s,ensure_ascii=False)+'\n').encode() for s in scenes))
    errors = sum(scorer_b.edit_distance(scorer_b.normalise(paper[i]),scorer_b.normalise(medoids[i]))
                 for i in paper)
    words = sum(len(scorer_b.normalise(t)) for t in paper.values())
    result = dict(source=PAPER_URL, doi=PAPER_DOI, part='Appendix A Table A.13, Part I',
                  paper_sha256=runner.sha(pdf), table_sha256=TABLE_DIGEST, archived_manifest_sha256=runner.sha(manifest),
                  published_text_manifest_sha256=runner.sha(dest), asr_sha256=runner.sha(asr_file), medoids_sha256=runner.sha(medoid_file),
                  scenes=len(scenes), complete_task_counts=counts, assigned_recordings=len(used),
                  changed_questions=changed_questions, phrase_ids_changed=len(corrections),
                  phrases_with_different_words=sum(C.norm_text(medoids[i])!=C.norm_text(paper[i]) for i in paper),
                  medoid_word_errors=errors, published_words=words,
                  filename_disagreements=sum(assignments[k]['filename_id']!=assignments[k]['archived_id'] for k in used),
                  independent_asr_exact_phrase_agreements=sum(assignments[k]['published_lexicon_asr_id']==assignments[k]['archived_id'] for k in used),
                  independent_asr_unmatched=sum(assignments[k]['published_lexicon_asr_id'] is None for k in used),
                  recordings={k:assignments[k] for k in sorted(used)})
    if evidence is not None:
        assert set(corrections)<=used
        result.update(corrections=corrections,identity_evidence_sha256=runner.sha(evidence),
                      lexical_only_sha256=runner.sha(original_binding))
    runner.install(out/'references.json',(json.dumps(result,indent=1)+'\n').encode())
    return result


def score(data, out, stage):
    receipt = json.loads((out/'references.json').read_bytes())
    base_path, new_path = data/'specs-rsl.jsonl',out/'specs-rsl-published.jsonl'
    assert runner.sha(base_path)==receipt['archived_manifest_sha256']
    assert runner.sha(new_path)==receipt['published_text_manifest_sha256']
    run = json.loads((stage/'run.json').read_bytes())
    assert run['assets']['data/specs-rsl.jsonl']==runner.sha(base_path)
    pub = stage/'results/publication.json'
    binding = json.loads(pub.read_bytes())['files']
    pred_name = 'sft/eval/sft-rsl.jsonl'
    pred_path = stage/'results'/pred_name
    assert runner.sha(pred_path)==binding[pred_name]
    rows = lines(pred_path)
    old, new = [{s['id']:s for s in lines(p)} for p in (base_path,new_path)]
    assert len(set((r['id'],r['qa']) for r in rows))==len(rows)==sum(len(s['qa']) for s in old.values())
    updated = []
    for r in rows:
        sid, idx = r['id'],r['qa']
        q, corrected = old[sid]['qa'][idx],new[sid]['qa'][idx]
        assert r['reference']==q['answer'] and r['user']==q['user']==corrected['user']
        assert r['audio_id']==r['spatial_id']==sid and r['condition']=='sft'
        updated.append(dict(r,reference=corrected['answer']))
    folder = out/'scored'
    for part in ('data','eval'):
        (folder/part).mkdir(parents=True,exist_ok=True)
    runner.install(folder/'data/specs-rsl.jsonl',new_path.read_bytes())
    input_file = folder/'eval/sft-rsl.jsonl'
    runner.install(input_file,b''.join(runner.encoded(row) for row in updated))
    # This is the same entry point used for the original publication. A uses the
    # speech environment and B independently parses the files in system Python.
    runner.score_pair(folder,'rsl','sft')
    cross = folder/'eval/score-AB-rsl.json'
    companion = json.loads(cross.read_bytes())['sft']
    assert companion['compared']>0 and not companion['over_1e9']
    # Python releases differ in the rounding of built-in sum(). Re-run both
    # original interpreters and compare their published files byte for byte.
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        raw = Path(scratch)
        runner.install(raw/'data/specs-rsl.jsonl',base_path.read_bytes())
        runner.install(raw/'eval/sft-rsl.jsonl',pred_path.read_bytes())
        runner.score_pair(raw,'rsl','sft')
        for label in ('A','B','AB'):
            key = f'sft/eval/score-{label}-rsl.json'
            assert runner.sha(raw/f'eval/score-{label}-rsl.json')==binding[key]==runner.sha(stage/'results'/key)
    results = {}
    for label in ('A','B'):
        path = stage/f'results/sft/eval/score-{label}-rsl.json'
        original = json.loads(path.read_bytes())['sft']
        revised = json.loads((folder/f'eval/score-{label}-rsl.json').read_bytes())['sft']
        for task in ('T1','T2'):
            assert original[task]==revised[task]
        assert original['T3']['primary']==revised['T3']['primary']
        results[label] = {k:{'T3':v['T3']['wer'],'T4':v['T4']['wer'],'T4_accuracy':v['T4']['accuracy_pct']}
                          for k,v in [('archived',original),('published_text',revised)]}
    for key in ('archived','published_text'):
        a,b = results['A'][key],results['B'][key]
        for task in ('T3','T4'):
            for metric in ('n','filtered_over_3','wer_mean_pct','wer_median_pct'):
                assert abs(a[task][metric]-b[task][metric])<1e-9
        assert abs(a['T4_accuracy']-b['T4_accuracy'])<1e-9
    compare = dict(checkpoint=run['checkpoint'],original_publication_sha256=runner.sha(pub),
                   unchanged_predictions_sha256=runner.sha(pred_path),reference_receipt_sha256=runner.sha(out/'references.json'),
                   questions=len(rows),published_truth_rows_sha256=runner.sha(input_file),
                   scorer_comparison_sha256=runner.sha(cross),independent_shared_values=companion['compared'],
                   scorers=results,official_cells=0)
    runner.install(out/'scores.json',(json.dumps(compare,indent=2)+'\n').encode())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','score'))
    parser.add_argument('--data',type=Path,default=C.OUT/'data')
    parser.add_argument('--out',type=Path,default=OUTPUT)
    parser.add_argument('--pdf',type=Path,default=OUTPUT/'rsr2015-author.pdf')
    parser.add_argument('--stage',type=Path,default=C.OUT/'gemma-runs/t1-first-11000-local-eval')
    parser.add_argument('--identity-evidence',type=Path,help='Apply source IDs independently verified from the replay waveforms')
    parser.add_argument('--lexical-receipt',type=Path,default=OUTPUT/'references.json')
    args = parser.parse_args()
    with runner.exclusive(args.out):
        if args.action=='prepare':
            stats = prepare(args.data,args.pdf,args.out,args.identity_evidence,args.lexical_receipt)
            print(json.dumps({k:v for k,v in stats.items() if k!='recordings'},indent=2))
        else:
            score(args.data,args.out,args.stage)
