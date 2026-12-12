"""NSF-QA roster reconciliation and evaluation-only interventions on saved answers."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re
import hashlib
from importlib.metadata import version
from itertools import groupby
from statistics import fmean
import subprocess
import sys

import numpy as np
from rouge_score.rouge_scorer import RougeScorer
from scipy.optimize import linear_sum_assignment

from common import ART, BASE, EVIDENCE, HERE, OUT, QA_CUTS, SOURCE, jsonl, read, rel, sha, write

sys.path.insert(0, str(BASE/'tools'))
from dixtral_rouge import f1

PLAIN = RougeScorer(['rougeL'], use_stemmer=False)
STEM = RougeScorer(['rougeL'], use_stemmer=True)
ANN = ART/'data/nsf-qa/qa_annotations'
RUNS = {'native-A': ('dixtral-native-qa', 3668),
        'native-B': ('dixtral-native-qa-independent', 3876),
        'pinned-A': ('dixtral-native-qa-torch210', 1428),
        'pinned-B': ('dixtral-native-qa-torch210-independent', 1428)}


def group_of(q):
    return 'content' if q['qa_category']=='content' else q['qa_type']


@lru_cache(maxsize=8192)
def five(text, refs):
    return tuple(PLAIN.score(r, text)['rougeL'].fmeasure for r in refs)


def pct(values):
    return 100 * fmean(values)


def read_roster():
    roster = read(EVIDENCE/'dixtral-eval-roster.json')
    assert sha(QA_CUTS) == roster['cutset_sha256']
    for item in read(BASE/'locks/nsf-qa.json')['files']:
        raw = (ANN.parent/item['rfilename']).read_bytes()
        blob = b'blob '+str(len(raw)).encode()+b'\0'+raw
        assert len(raw)==item['size'] and hashlib.sha1(blob).hexdigest()==item['blobId']
    flat = read(ANN/'eval_qa_flat.json')
    questions = defaultdict(Counter)
    for q in flat:
        questions[q['session_id']][q['speaker'],q['category'],q['type'],q['question'],q['answer']] += 1
    sequence, meta, refs = [], {}, {}
    for cut in jsonl(QA_CUTS):
        cid = cut['id']
        audio = Path(cut['recording']['sources'][0]['source'])
        meeting, mic = audio.parent.parent.name, audio.parent.name
        device = roster['meetings'][meeting][mic]
        assert device['cut']==cid
        meta[cid] = (meeting,mic,device['audio_file_sha256'])
        summary = read(ANN/'summaries/eval'/f'{meeting}_summaries.json')['speaker_summaries']
        seen = Counter()
        for s,qs in cut['custom']['speakers'].items():
            ref = tuple(q['gt_answer'] for q in qs if q['qa_type']=='summary')
            assert ref == tuple(summary[s]) and len(ref)==5
            refs[cid,s] = ref
            for q in qs:
                assert q['speaker']==s
                sequence.append((cid,s,q))
                if q['qa_type']!='summary':
                    seen[s,q['qa_category'],q['qa_type'],q['prompt'],q['gt_answer']]+=1
        assert seen == questions[meeting]
    return sequence, meta, refs, Counter(q['type'] for q in flat)


def read_predictions(seq, meta):
    answers, files = {}, {}
    for tag, (name, last) in RUNS.items():
        result = {}
        for receipt_path in sorted((OUT/name).glob('group-*/completed.json')):
            if int(receipt_path.parent.name.split('-')[1]) > last:
                continue
            receipt = read(receipt_path)
            path = receipt_path.parent/'decode/test/qa_results.json'
            subset_path = receipt_path.parent/'subset.json'
            subset = read(subset_path)
            assert sha(subset_path) == receipt['raw_input_manifest_sha256']
            assert subset['full_cutset_sha256'] == sha(QA_CUTS)
            assert sha(path) == receipt['predictions_sha256']
            files[rel(path)] = receipt['predictions_sha256']
            starts = receipt['batch_starts']
            assert starts == subset.get('batch_starts',list(range(subset['start'],subset['end'],4)))
            indices = [n+j for n in starts for j in range(4)]
            for i,r in zip(indices,read(path),strict=True):
                cid,_,q = seq[i]
                assert i not in result and meta[cid][2] == subset['raw_recordings'][cid]['sha256']
                assert q['prompt'].strip() in r['prompt'] and q['gt_answer'].strip()==r['gt_answer'].strip()
                result[i] = r['answer']
        answers[tag] = result
    # The single-question predictor ran the first instance of each category first.
    valid = [i for i,(_,_,q) in enumerate(seq) if group_of(q) in ('content','gender','emotion')]
    first = {}
    for i in valid:
        first.setdefault(group_of(seq[i][2]), i)
    leading = set(first.values())
    order = sorted(leading) + [i for i in valid if i not in leading]
    path = OUT/'dixtral-table4-qa/predictions.jsonl'
    raw = jsonl(path)[:131]  # frozen observed prefix
    assert len(raw)==131
    for i,r in zip(order[:len(raw)],raw,strict=True):
        c,s,q = seq[i]
        assert (c,s,q['prompt'],[q['gt_answer']],q['qa_type'],meta[c][2]) == (
            r['cut'],r['speaker'],r['prompt'],r['refs'],r['qa_type'],r['input_audio_sha256'])
        answers.setdefault('single',{})[i] = r['generated']
    files[rel(path)+' [first 131 lines]'] = hashlib.sha256(b''.join(path.read_bytes().splitlines(keepends=True)[:131])).hexdigest()
    return answers, files


def lexical(text):
    return ' '.join(re.findall('[a-z0-9]+',text.lower()))


def label(text, typ):
    if typ == 'gender':
        labels = set(re.findall(r'\b(male|female)\b',text.lower()))
        return labels.pop() if len(labels)==1 else None
    if typ == 'yes_no':
        m = re.match(r'^\s*(yes|no)\b',text,re.I)
        return m[1].lower() if m else None


def qa_diagnostics(seq, answers, meta):
    records, totals, by_cut = [], {}, defaultdict(lambda:defaultdict(Counter))
    for tag,preds in answers.items():
        counts = defaultdict(Counter)
        for i,text in sorted(preds.items()):
            c,s,q = seq[i]
            group = group_of(q)
            by_cut[c][tag][group]+=1
            if group=='summary':
                continue
            gold = q['gt_answer']
            exact = lexical(text)==lexical(gold)
            a,b = label(text,q['qa_type']),label(gold,q['qa_type'])
            stats = counts[group]
            stats.update(rows=1, normalized_exact=int(exact))
            if a is not None and b is not None:
                stats.update(parseable=1, label_agreement=int(a==b))
            records.append(dict(meeting=meta[c][0],cut=c,speaker=s,index=i,run=tag,type=q['qa_type'],
                                prompt=q['prompt'], answer=text, reference=gold, normalized_exact=exact,
                                parsed_answer=a, parsed_ref=b))
        totals[tag] = counts
    write('qa-answers.jsonl',records)
    return totals,by_cut


def run():
    seq, meta, refs, public = read_roster()
    answers, files = read_predictions(seq,meta)
    totals, by_cut = qa_diagnostics(seq,answers,meta)
    folder = OUT/'dixtral-summary-complete'
    path = folder/'predictions.jsonl'
    files[rel(path)] = sha(path)
    original = jsonl(path)
    published_local = read(folder/'rouge.json')['items']
    summary, by_meeting = {},defaultdict(list)
    for r,scored in zip(original,published_local,strict=True):
        c,s = key = r['cut'],r['speaker']
        gold = refs[key]
        assert key not in summary and tuple(r['refs'])==gold and (c,s)==(scored['cut'],scored['speaker'])
        meeting,mic,audio_sha = meta[c]
        assert r['input_audio_sha256']==audio_sha
        text = r['generated']
        scores = five(text,gold)
        assert np.allclose(scores,scored['scores'],rtol=0,atol=1e-12)
        assert all(abs(v-f1(text,g))<1e-12 for v,g in zip(scores,gold))
        summary[key] = dict(meeting=meeting,cut=c,mic=mic,speaker=s,generated=text,refs=gold,
                            ref_f1=scores,best=max(scores),mean_ref=fmean(scores),first_ref=scores[0],
                            stem_best=max(STEM.score(g,text)['rougeL'].fmeasure for g in gold),
                            best_recall=max(PLAIN.score(g,text)['rougeL'].recall for g in gold),
                            native={})
        by_meeting[meeting].append(key)
    assert summary.keys()==refs.keys()
    indices = defaultdict(list)
    for i,(c,s,q) in enumerate(seq):
        if q['qa_type']=='summary':
            indices[c,s].append(i)
    repeat = {}
    for tag,preds in answers.items():
        complete = []
        for key,idx in indices.items():
            match = [i for i in idx if i in preds]
            if not match:
                continue
            scores = [max(five(preds[i],refs[key])) for i in match]
            variant = dict(indices=match,answers=[preds[i] for i in match],max_of_five=scores,distinct_answers=len({preds[i] for i in match}))
            summary[key]['native'][tag] = variant
            if len(match)==5:
                complete.append((key,variant))
        if complete:
            repeat[tag] = dict(complete=len(complete),changed_text=sum(r['distinct_answers']>1 for _,r in complete),
                               by_occurrence=[pct(r['max_of_five'][i] for _,r in complete) for i in range(5)],
                               best_occurrence_per_item=pct(max(r['max_of_five']) for _,r in complete),
                               matched_single=pct(summary[k]['best'] for k,_ in complete))
    asr = {c['cut']:c for m in jsonl(HERE/'asr-meetings.jsonl') if m['dataset']=='nsf' for c in m['cuts']}
    qa_masks = {(r['cut'],r['speaker']):r['official_mask_sha256']
                for r in read(EVIDENCE/'dixtral-speaker-masks.json')['rows']}
    asr_deltas, summary_deltas, meetings = [], [], []
    mic_scores = defaultdict(list)
    choices = Counter()
    mixed = 0
    available = set().union(*(p.keys() for p in answers.values()))
    seq_by_cut = defaultdict(list)
    for i,(c,_,q) in enumerate(seq):
        seq_by_cut[c].append((i,group_of(q)))
    pair_max, meeting_max = [], []
    for meeting, keys in sorted(by_meeting.items()):
        cuts = sorted({c for c,s in keys},key=lambda c:meta[c][1])
        assert len(cuts)==2
        devices = []
        speakers = sorted(s for c,s in keys if c==cuts[0])
        for c in cuts:
            assert speakers==sorted(s for cid,s in keys if cid==c)
            matrix = np.array([[max(five(summary[c,s]['generated'],refs[c,t])) for t in speakers] for s in speakers])
            rows, cols = linear_sum_assignment(-matrix)
            for j,k in zip(rows,cols):
                s = speakers[j]
                r = summary[c,s]
                assert r['best']==matrix[j,j]
                r.update(next_speaker= speakers[(j+1)%len(rows)], next_speaker_best=matrix[j,(j+1)%len(rows)],
                         optimal_ref_speaker=speakers[k],optimal_assignment_best=matrix[j,k])
                assert qa_masks[c,s] == asr[c]['masks'][s]['stno_sha256']
            cp = asr[c]['cp']
            missing = {}
            for kind in ('content','emotion','gender'):
                ids = [i for i,g in seq_by_cut[c] if g==kind and i not in available]
                # Inclusive global native question indices in QA_CUTS file order.
                runs = groupby(enumerate(ids),key=lambda t:t[1]-t[0])
                missing[kind] = []
                for _,items in runs:
                    span = [i for _,i in items]
                    missing[kind].append([span[0],span[-1]])
            devices.append(dict(cut=c,missing_index_ranges=missing, mic=meta[c][1], asr_errors=cp['errors'], asr_words=cp['length'],
                                summary_f1_pct=pct(matrix.diagonal()), summary_speakers=speakers,
                                qa_available=by_cut[c], expected=Counter(g for _,g in seq_by_cut[c])))
        winners = set()
        for s in speakers:
            v = [summary[c,s]['best'] for c in cuts]
            mic_scores['lexical_first'].append(v[0])
            mic_scores['lexical_second'].append(v[1])
            power = [asr[c]['masks'][s].get('target_to_other_power') for c in cuts]
            chosen = int(None not in power and power[1]>power[0])
            choices['missing_acoustic_ratio'] += int(None in power)
            mic_scores['exclusive_target_to_other_power'].append(v[chosen])
            if v[0] != v[1]:
                winners.add(int(v[1]>v[0]))
            for j,c in enumerate(cuts):
                summary[c,s]['chosen_by_power']=j==chosen
            choices['tie' if v[0]==v[1] else ('first' if v[0]>v[1] else 'second')]+=1
            pair_max.append(max(v))
        mixed += len(winners)==2
        meeting_max.extend([max(d['summary_f1_pct'] for d in devices)]*len(speakers))
        a,b=devices
        asr_deltas.append(100*(b['asr_errors']/b['asr_words']-a['asr_errors']/a['asr_words']))
        summary_deltas.append(b['summary_f1_pct']-a['summary_f1_pct'])
        meetings.append(dict(meeting=meeting, devices=devices))
    write('qa-meetings.jsonl',meetings)
    write('summary-speakers.jsonl',list(summary.values()))
    by_metric = {metric:pct(r[metric] for r in summary.values()) for metric in
                 ('best','mean_ref','first_ref','stem_best','best_recall','next_speaker_best','optimal_assignment_best')}
    coverage = {}
    for tag,preds in answers.items():
        coverage[tag]=dict(indices=len(preds), types=Counter(seq[i][2]['qa_type'] for i in preds),
                           meetings=len({meta[seq[i][0]][0] for i in preds}))
    comparisons = {}
    for a,b in [('native-A','native-B'),('pinned-A','pinned-B'),('native-A','pinned-A'),('native-B','single')]:
        common = answers[a].keys() & answers[b].keys()
        comparisons[a+' vs '+b] = dict(common=len(common),different=sum(answers[a][i]!=answers[b][i] for i in common))
    api = read(ART/'docs/nsf-qa.json')
    filenames = [r['rfilename'] for r in api['siblings']]
    code_rev = read(EVIDENCE/'dixtral-asr-protocol.json')['dixtral_commit']
    search = subprocess.run(['git','-C',str(SOURCE),'grep','-inE','gemini|rouge|judge',code_rev,'--','*.py','*.yaml'],
                            capture_output=True,text=True)
    assert search.returncode in (0,1)
    wanted = {i for i,(_,_,q) in enumerate(seq) if group_of(q) in ('content','emotion','gender')}
    available = set().union(*(p.keys() for p in answers.values())) & wanted
    supporting = [ART/'docs/dixtral-isca/polok26b_interspeech.pdf', ART/'docs/nsf-readme.txt', ART/'docs/nsf-qa.json',
                  SOURCE/'src/data/local_datasets.py', SOURCE/'src/utils/evaluation.py', SOURCE/'src/utils/wer.py',
                  SOURCE/'src/utils/trainers.py', SOURCE/'utils/chunk_longform_cutset.py',
                  BASE/'recipes/dixtral_summary.py', BASE/'recipes/dixtral_rouge.py', BASE/'locks/nsf-qa.json',
                  EVIDENCE/'dixtral-judge-release-history.json', EVIDENCE/'dixtral-asr-protocol.json',
                  EVIDENCE/'nsf-microsoft-origin.json']
    report = dict(package_versions={n:version(n) for n in ('meeteval','rouge-score','lhotse','scipy','numpy')},
                  supporting_files={rel(p):sha(p) for p in supporting},public_annotation_types=public, public_questions_on_two_mics=Counter(group_of(q) for _,_,q in seq),
                  available_union_across_predictors=Counter(group_of(seq[i][2]) for i in available),
                  missing_union_across_predictors=Counter(group_of(seq[i][2]) for i in wanted-available),
                  native_roster_sha256=sha(QA_CUTS), source_qa_file_sha256=sha(ANN/'eval_qa_flat.json'),
                  coverage=coverage, agreement=comparisons, diagnostic_counts=totals, corpus_summary_pct=by_metric,
                  summaries=len(summary), native_summary_complete_subset=repeat,
                  fixed_device_rules_pct={k:pct(v) for k,v in mic_scores.items()},
                  hindsight_device_wins=choices, meetings_with_strict_wins_on_both_mics=mixed,
                  perfect_hindsight_best_device_per_speaker_pct=pct(pair_max),
                  perfect_hindsight_best_device_per_meeting_pct=fmean(meeting_max),
                  paired_mic_delta_cpWER_vs_summary_Pearson=float(np.corrcoef(asr_deltas, summary_deltas)[0,1]),
                  source_code=code_rev,scoped_code_metric_search=search.stdout.splitlines(),
                  dataset_revision=api['sha'],dataset_file_count=len(filenames),
                  dataset_judge_named_files=[f for f in filenames if re.search('judge|rubric|scor(er|ing)|prompt',f,re.I)],
                  inputs=files)
    write('qa-results.json',report)


if __name__=='__main__':
    run()
