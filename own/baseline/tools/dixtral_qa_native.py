"""Evaluate the published Table 4 questions in their original four-example inference batches."""
import argparse
import ast
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import yaml

from dixtral_qa_native_batch import base, inventory, load_cuts, prepare_batches, root, roster, sha
from dixtral_rouge import verify_item

inputs = base/'evidence/inputs'
pilot = 1428


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    pending.replace(path)


def qa_paths(independent, pinned=False):
    from dixtral_asr_runs import run_paths
    _, environment = run_paths('lsmix-1', independent=independent, pinned=pinned)
    name = 'dixtral-native-qa' + ('-torch210' if pinned else '') + ('-independent' if independent else '')
    return root/'outputs'/name, environment/'bin/python'


def plan():
    proof, _, sequence = roster()
    summary, qa, remaining = [], [], []
    for start in range(0,len(sequence),4):
        batch = sequence[start:start+4]
        if any(q['qa_type'] == 'summary' for _,_,q in batch):
            summary.append(start)
        elif any(q['qa_category'] == 'content' or q['qa_type'] in ('gender','emotion') for _,_,q in batch):
            qa.append(start)
        else:
            remaining.append(start)
    assert pilot in summary and pilot == proof['first_index']
    assert sum(q['qa_type']=='summary' for _,_,q in sequence)==3790
    groups = [[pilot]]
    for stage in ([i for i in summary if i != pilot], qa, remaining):
        groups.extend(stage[i:i+16] for i in range(0,len(stage),16))
    selected = [i for group in groups for i in group]
    assert sorted(selected) == list(range(0,len(sequence),4))
    return groups, len(summary)


def verify_plan():
    groups, n = plan()
    proof, cuts, sequence = roster()
    released = read(inputs/'dixtral-eval-roster.json')
    sha_by_cut = {r['cut']:r['audio_file_sha256'] for channels in released['meetings'].values() for r in channels.values()}
    assert cuts.keys() == sha_by_cut.keys()
    for cut, recording in cuts.items():
        assert sha(Path(recording['recording']['sources'][0]['source'])) == sha_by_cut[cut]
    signed_indices = [idx+j for group in groups for idx in group for j in range(4)]
    by_category = Counter(sequence[i][2]['qa_type'] for i in signed_indices)
    original = Counter(q['qa_type'] for _,_,q in sequence)
    assert by_category == original and sorted(signed_indices) == list(range(len(sequence)))
    assert {sequence[i][0] for i in signed_indices} == cuts.keys()
    early = signed_indices[:4*n]
    assert {i for i in early if sequence[i][2]['qa_type']=='summary'} == {i for i,r in enumerate(sequence) if r[2]['qa_type']=='summary'}
    authors = root/'src/dixtral'
    official = ['configs/base.yaml','configs/decode_qa/qa_ft.yaml','configs/train_qa/dixtral_ft.yaml',
                'src/train.py','src/data/collators.py','src/data/local_datasets.py','src/utils/evaluation.py','src/utils/trainers.py']
    src = read(base/'locks/sources.json')['dixtral']['commit']
    for file in official:
        released_bytes = subprocess.check_output(['git','-C',authors,'show',src+':'+file])
        assert (authors/file).read_bytes()==released_bytes
    result = dict(source_commit=src,official_code_sha256={f:sha(authors/f) for f in official},
                  checkpoint_revision=read(base/'locks/hub.json')['dixtral']['revision'],
                  cutset_sha256=proof['cutset_sha256'],raw_recording_sha256=sha_by_cut,
                  original_questions=len(sequence),native_batch_size=4,summary_batches=n,
                  summary_and_companion_questions=len(early),total_selected_questions=len(signed_indices),
                  original_counts=original,selected_counts=by_category,groups=groups)
    previous_path = inputs/'dixtral-native-qa-protocol.json'
    previous = read(previous_path)
    assert groups[:len(previous['groups'])] == previous['groups']
    assert result['cutset_sha256'] == previous['cutset_sha256']
    result['previous_protocol_sha256'] = sha(previous_path)
    write(inputs/'dixtral-native-qa-full-protocol.json',result)
    return result


def verify_tokenizer():
    from transformers import AutoProcessor
    tokenizer = AutoProcessor.from_pretrained(root/'models/dixtral',trust_remote_code=True,local_files_only=True).tokenizer
    proof, _, sequence = roster()
    result = dict(cutset_sha256=proof['cutset_sha256'],questions=len(sequence),
                  checkpoint=read(base/'locks/hub.json')['dixtral']['revision'])
    for key in ('prompt','gt_answer'):
        strings = list(dict.fromkeys(q[key] for _,_,q in sequence))
        digest = hashlib.sha256()
        for i in range(0,len(strings),128):
            original = strings[i:i+128]
            tokens = tokenizer(original,add_special_tokens=False,padding=False,truncation=True,
                               max_length=2048,return_tensors=None)['input_ids']
            for text, ids in zip(original,tokens,strict=True):
                assert tokenizer.decode(ids,skip_special_tokens=True).strip() == text.strip()
                digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
        result[key] = dict(unique_strings=len(strings),token_ids_sha256=digest.hexdigest())
    write(inputs/'dixtral-qa-tokenizer-roundtrip.json',result)
    return result


def check_evaluation(log, questions, batch_size):
    text = log.read_text()
    batches = re.findall(r'(?m)^\s*Num examples = (\d+)\s*\n\s*Batch size = (\d+)\s*$',text)
    assert batches == [(str(questions),str(batch_size))]
    metrics, = re.findall(r'(?m)^Metrics (\{.*\})$',text)
    seconds = ast.literal_eval(metrics)['test_qa_eval_runtime']
    assert math.isfinite(seconds) and seconds>0
    return dict(examples=questions,batch_size=batch_size,elapsed_seconds=seconds,log_sha256=sha(log))


def validate(folder, starts, python):
    origin = prepare_batches(folder,starts)
    runtime = read(folder/'runtime.json')
    assert runtime['configuration'] == 'decode_qa/qa_ft' and runtime['python'] == str(python)
    assert runtime['code'] == read(base/'locks/sources.json')['dixtral']['commit']
    assert runtime['checkpoint'] == read(base/'locks/hub.json')['dixtral']['revision']
    assert runtime['inputs'] == origin['selected_cutset_sha256'] and runtime['device'] in ('cpu','cuda')
    assert runtime['source_modified'] == (runtime['device'] == 'cpu')
    if python.parent.parent.parent.name.startswith('dixtral-torch210-'):
        installed = runtime['installation']
        assert installed['python']==str(python) and installed['cuda']=='12.8'
        assert runtime['wheel_lock_sha256']==sha(base/'locks/dixtral-torch210-cuda.json')
        assert installed['torch']==runtime['packages']['torch']==runtime['packages']['torchaudio']=='2.10.0+cu128'
    if 'audio_block_placement_sha256' in runtime:
        placement = read(folder/'audio-block-placement.json')
        assert 'decoder_placement' not in runtime and runtime['device']=='cuda'
        assert placement['environment']==str(python) and placement['encoder_blocks']==32 and placement['decoder_blocks_staged']==0
        assert runtime['audio_block_placement_sha256']==placement['implementation_sha256']==sha(base/'recipes/dixtral_stage_audio_blocks.py')
        assert len(placement['batches'])==len(starts)
        assert all(b['audio_calls']>0 and all(b[key]['shape'][0]==4 for key in ('tokens','labels')) for b in placement['batches'])
    if 'decoder_placement' in runtime:
        placement = read(folder/'decoder-placement.json')
        proof = read(inputs/'dixtral-staged-qa-pilot.json')['placement_attempts'][-1]
        mode=runtime['decoder_placement']
        assert mode in ('staged','native-control') and runtime['device']=='cuda' and mode==placement['placement']
        assert runtime['placement_implementation_sha256']==placement['implementation_sha256']==proof['implementation_sha256']
        blocks=(30,32) if mode=='staged' else (0,0)
        assert (placement['decoder_blocks'],placement['audio_blocks'])==blocks
        assert placement['python']==str(python) and len(placement['batches'])==len(starts)
        assert all(b[key]['shape'][0]==4 for b in placement['batches'] for key in ('tokens','labels'))
    if 'acoustic_cache' in runtime:
        from verify_dixtral_acoustic_cache import certified_staged_cache
        certified_staged_cache()
        trace=read(folder/'qa-acoustic-cache.json')
        assert runtime['device']=='cuda' and runtime['acoustic_cache']==trace['mode'] in ('reuse','verify')
        assert trace['python']==str(python) and len(trace['calls'])==len(starts)
        assert trace['implementation_sha256']==runtime['acoustic_cache_sha256']==sha(base/'recipes/dixtral_acoustic_cache.py')
        previous=None
        for call in trace['calls']:
            assert call['cache_hit']==(previous==call['key'])
            assert call['recomputed']==(trace['mode']=='verify' or not call['cache_hit'])
            previous=call['key']
    config = yaml.safe_load((folder/'hydra/.hydra/config.yaml').read_text())
    train = config['training']
    assert train['train_for_qa'] and train['decode_only'] and train['save_eval_results'] and not train['use_lora']
    assert train['per_device_eval_batch_size'] == 4 and train['generation_num_beams'] == 1 and train['generation_max_length'] == 1000
    assert config['model']['skip_reinit'] and config['model']['dixtral_base_model'] == str(root/'models/dixtral')
    assert config['data']['eval_cutsets'] == [str(folder/'reference.jsonl.gz')]
    path = folder/'decode/test/qa_results.json'
    predictions = read(path)
    expected = inventory(load_cuts(folder/'reference.jsonl.gz'))
    assert len(predictions) == len(expected) == 4*len(starts)
    log = folder/'decode.log'
    if not log.is_file():
        log = root/'logs'/(folder.name+'.log')
    check_evaluation(log,len(expected),4)
    scored = []
    for idx, (row,(cut,speaker,q)) in enumerate(zip(predictions,expected,strict=True)):
        assert q['prompt'].strip() in row['prompt'] and row['gt_answer'].strip() == q['gt_answer'].strip(), (cut,speaker,idx)
        assert isinstance(row['answer'],str)
        scored.append((starts[idx//4] + idx%4, cut, speaker, q, row['answer']))
    receipt = dict(questions=len(scored),batch_starts=starts,environment=str(python),device=runtime['device'],
                   run_sha256=sha(folder/'runtime.json'),config_sha256=sha(folder/'hydra/.hydra/config.yaml'),
                   raw_input_manifest_sha256=sha(folder/'subset.json'),predictions_sha256=sha(path))
    return receipt,scored


def pilot_report(folder):
    from rouge_score.rouge_scorer import RougeScorer
    scorer = RougeScorer(['rougeL'],use_stemmer=False)
    runtime = read(folder/'runtime.json')
    expected = Path(runtime['python'])
    independent_python = root/'env/dixtral-independent/bin/python'
    accepted = {independent_python}
    if runtime['device']=='cuda':
        accepted.add(root/'env/dixtral-gpu/bin/python')
    assert expected in accepted
    receipt,rows = validate(folder,[pilot],expected)
    log = folder/'decode.log'
    receipt['evaluation'] = check_evaluation(log if log.exists() else root/'logs'/(folder.name+'.log'),4,4)
    singles = {(r['cut'],r['speaker']):r for r in map(json.loads,(root/'outputs/dixtral-summary-complete/predictions.jsonl').read_bytes().splitlines())}
    receipt['rows'] = []
    for index,cut,speaker,q,answer in rows:
        detail = dict(index=index,cut=cut,speaker=speaker,qa_type=q['qa_type'],
                      answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),answer_characters=len(answer))
        detail['exact_reference_text'] = answer == q['gt_answer']
        if q['qa_type']=='summary':
            single = singles[(cut,speaker)]
            assert q['prompt'] == single['prompt'] and q['gt_answer'] in single['refs']
            detail.update(single_prompt_device=single['device'],same_text_as_single_prompt=answer==single['generated'],
                          single_text_sha256=hashlib.sha256(single['generated'].encode()).hexdigest())
            for key, text in [('native',answer),('single',single['generated'])]:
                scores = [scorer.score(ref,text)['rougeL'].fmeasure for ref in single['refs']]
                detail[key+'_five_reference_F1'] = scores
                detail[key+'_best_ROUGE_L'] = 100*max(scores)
        receipt['rows'].append(detail)
    suffix = '-independent' if runtime['device']=='cuda' and expected==independent_python else ''
    write(inputs/f"dixtral-native-qa-pilot-{runtime['device']}{suffix}.json",receipt)
    return receipt


def compare_cpu_batches():
    from rouge_score.rouge_scorer import RougeScorer
    scorer = RougeScorer(['rougeL'],use_stemmer=False)
    native = root/'outputs/dixtral-qa-native-batch-1428-cpu'
    control = root/'outputs/dixtral-qa-native-single-1428-cpu'
    receipt, rows = validate(native,[pilot],root/'env/dixtral-independent/bin/python')
    single = read(control/'runtime.json')
    assert single.pop('diagnostic_batch_size') == 1 and single == read(native/'runtime.json')
    config_path = Path('hydra/.hydra/config.yaml')
    configs = [yaml.safe_load((f/config_path).read_bytes()) for f in (native,control)]
    for f, cfg, size in zip((native,control),configs,(4,1),strict=True):
        assert cfg['training'].pop('per_device_eval_batch_size') == size
        assert cfg['training'].pop('output_dir') == str(f/'decode')
    assert configs[0] == configs[1]
    path = Path('decode/test/qa_results.json')
    joined = zip(read(native/path),read(control/path),rows,strict=True)
    pairs = []
    for group, one, (idx,cut,speaker,q,answer) in joined:
        assert all(group[k]==one[k] for k in ('prompt','gt_answer')) and answer == group['answer']
        pair = dict(index=idx,cut=cut,speaker=speaker,qa_type=q['qa_type'],identical_text=answer==one['answer'],
                    answer_sha256=[hashlib.sha256(r['answer'].encode()).hexdigest() for r in (group,one)])
        if q['qa_type']=='summary':
            refs = [q2['gt_answer'] for q2 in roster()[1][cut]['custom']['speakers'][speaker] if q2['qa_type']=='summary']
            assert len(refs)==5
            pair['reference_F1'] = [[scorer.score(ref,r['answer'])['rougeL'].fmeasure for ref in refs] for r in (group,one)]
            pair['best_ROUGE_L'] = [100*max(scores) for scores in pair['reference_F1']]
        pairs.append(pair)
    assert len(pairs)==4
    report = dict(batch_sizes=[4,1],raw_recordings=read(native/'subset.json')['raw_recordings'],
                  native_batch=receipt,control_predictions_sha256=sha(control/path),
                  control_config_sha256=sha(control/config_path),control_runtime_sha256=sha(control/'runtime.json'),
                  control_evaluation=check_evaluation(control/'decode.log',4,1),rows=pairs)
    write(inputs/'dixtral-cpu-native-batch-comparison.json',report)
    return pairs


def audit_completed_groups(role, groups, pinned=False):
    """Read each complete raw group and count official examples without scoring a partial split."""
    folder, python = qa_paths(role=='independent',pinned)
    counts = Counter()
    recordings, speakers = set(), set()
    details = []
    for starts in groups:
        part = folder / f'group-{starts[0]:05d}'
        if not (part / 'completed.json').is_file():
            break
        receipt, rows = validate(part, starts, python)
        assert read(part / 'completed.json') == receipt and receipt['device'] == 'cuda'
        execution = read(part / 'execution.json')
        assert execution['returncode'] == 0 and execution['log_sha256'] == sha(part / 'decode.log')
        evaluation = check_evaluation(part / 'decode.log', len(rows), 4)
        for _, cut, speaker, question, answer in rows:
            counts[question['qa_type']] += 1
            recordings.add(cut)
            if question['qa_type'] == 'summary':
                speakers.add((cut, speaker))
        details.append(dict(group=part.name, completed_sha256=sha(part / 'completed.json'),
                            predictions_sha256=receipt['predictions_sha256'], batch_starts=starts,
                            seconds=evaluation['elapsed_seconds']))
    return dict(environment=str(python), groups=details, questions=sum(counts.values()),
                batches=sum(len(g['batch_starts']) for g in details), counts_by_type=dict(counts),
                recordings=len(recordings), summary_speaker_device_pairs=len(speakers))


def summarize(rows):
    from rouge_score.rouge_scorer import RougeScorer
    scorer = RougeScorer(['rougeL'],use_stemmer=False)
    summaries = defaultdict(list)
    for index,cut,speaker,q,answer in rows:
        if q['qa_type']=='summary':
            summaries[(cut,speaker)].append((index,q,answer))
    assert len(summaries) == 758 and len({cut for cut,_ in summaries}) == 160
    items = []
    for (cut,speaker), values in summaries.items():
        values.sort(key=lambda value:value[0])
        assert len(values)==5 and len({q['prompt'] for _,q,_ in values})==1
        answers = [answer for _,_,answer in values]
        scores = [scorer.score(q['gt_answer'],answers[0])['rougeL'].fmeasure for _,q,_ in values]
        items.append(dict(cut=cut,speaker=speaker,indices=[i for i,_,_ in values],distinct_answers=len(set(answers)),
                          answer_hashes=[hashlib.sha256(s.encode()).hexdigest() for s in answers],scores=scores,best=max(scores)))
    return dict(recordings=160,speakers_and_devices=758,native_summary_examples=3790,metric='ROUGE-L F1, max of 5, no stemming',
                nonidentical_repeated_prompts=sum(r['distinct_answers']>1 for r in items),
                first_occurrence_ROUGE_L=100*math.fsum(r['best'] for r in items)/len(items),items=items)


def summary_answers(folder, record, sequence):
    path = folder / 'decode/test/qa_results.json'
    assert sha(path) == record['predictions_sha256']
    indices = [i+j for i in record['batch_starts'] for j in range(4)]
    assert len(indices) == record['questions']
    for i, generated in zip(indices, read(path), strict=True):
        cut, speaker, question = sequence[i]
        if question['qa_type'] == 'summary':
            assert question['prompt'].strip() in generated['prompt']
            assert question['gt_answer'].strip() == generated['gt_answer'].strip()
            yield (cut, speaker), (i, question['gt_answer'], generated['answer'])


def full_summary(independent, pinned=False):
    folder, python = qa_paths(independent,pinned)
    path = folder/'native-summary.json'
    if not path.is_file():
        return None
    s = read(path)
    protocol = read(inputs/'dixtral-native-qa-full-protocol.json')
    assert s['recordings']==160 and s['speakers_and_devices']==len(s['items'])==758
    assert s['native_summary_examples']==3790 and sum(len(r['indices']) for r in s['items']) == 3790
    sequence = roster()[2]
    expected = {i for i,r in enumerate(sequence) if r[2]['qa_type']=='summary'}
    assert {i for r in s['items'] for i in r['indices']} == expected
    assert all(len(r['scores'])==5 and r['best']==max(r['scores']) for r in s['items'])
    assert math.isclose(s['first_occurrence_ROUGE_L'],100*math.fsum(r['best'] for r in s['items'])/758,abs_tol=1e-10)
    assert sum(r['distinct_answers']>1 for r in s['items']) == s['nonidentical_repeated_prompts']
    counted = set()
    actual = defaultdict(list)
    for part, digest in s['completed_group_sha256'].items():
        assert Path(part).name==part
        meta=folder/part/'completed.json'
        assert sha(meta)==digest
        record=read(meta)
        assert record['device']=='cuda' and record['environment']==str(python)
        if pinned:
            checked, _ = validate(folder/part, record['batch_starts'], python)
            assert checked==record
        for key, row in summary_answers(folder/part, record, sequence):
            actual[key].append(row)
        check_evaluation(folder/part/'decode.log',record['questions'],4)
        assert counted.isdisjoint(record['batch_starts'])
        counted.update(record['batch_starts'])
    assert len(counted)==protocol['summary_batches'] and counted=={i-i%4 for i in expected}
    assert {(r['cut'],r['speaker']) for r in s['items']} == actual.keys() and len(actual) == 758
    independent_scores = [verify_item(r, actual[r['cut'], r['speaker']]) for r in s['items']]
    assert math.isclose(100*math.fsum(independent_scores)/len(actual), s['first_occurrence_ROUGE_L'], rel_tol=0, abs_tol=1e-10)
    return folder.name,s['first_occurrence_ROUGE_L'],s['nonidentical_repeated_prompts']


def host_start(pid):
    try:
        return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
    except FileNotFoundError:
        return None


def preserve_rebooted_group(part,starts,python,boot):
    marker=part/'started.json'
    if not marker.is_file() or (part/'execution.json').exists():
        return
    old=read(marker)
    assert old['environment']==str(python) and old['batch_starts']==starts
    assert old['reference_sha256']==sha(part/'reference.jsonl.gz')
    if old['boot_id']==boot:
        raise RuntimeError(f'Unfinished four-question run in this boot: {part}')
    archive=part.parent/'interrupted-attempts'
    archive.mkdir(exist_ok=True)
    files={str(p.relative_to(part)):sha(p) for p in sorted(part.rglob('*'))
           if p.is_file() and p.name!='interrupted.json'}
    write(part/'interrupted.json',dict(previous_boot=old['boot_id'],current_boot=boot,files=files))
    part.rename(archive/(part.name+'-'+old['boot_id']))


def resident_oom(part, starts, python, audio_only=False):
    execution = part/'execution.json'
    if not execution.is_file():
        return False
    result = read(execution)
    if result['returncode'] == 0 or 'colocated_pid' in result:
        return False
    runtime = read(part/'runtime.json')
    log = part/'decode.log'
    assert sha(log) == result['log_sha256']
    subset = read(part/'subset.json')
    assert runtime['python'] == str(python) and subset.get('batch_starts',list(range(subset['start'],subset['end'],4))) == starts
    assert runtime['inputs'] == sha(part/'reference.jsonl.gz')
    assert not (part/'decode/test/qa_results.json').exists() and not (part/'completed.json').exists()
    return (runtime['device'] == 'cuda' and 'decoder_placement' not in runtime
            and ('audio_block_placement_sha256' in runtime)==audio_only
            and re.search(r'^torch.OutOfMemoryError: CUDA out of memory', log.read_text(), re.M) is not None)


def certified_staging():
    check = inputs/'dixtral-native-staged-token-control.json'
    proof = read(check)
    assert proof['native_generation_tensor_comparison'] and proof['original_questions'] == 4
    runs = proof['runs']
    assert [r['placement'] for r in runs] == ['staged','staged','native-control']
    for run in runs:
        details = Path(run['folder'])/'decoder-placement.json'
        assert sha(details) == run['receipt_sha256']
        assert read(details)['implementation_sha256'] == sha(base/'recipes/dixtral_decoder_offload.py')
        assert run['answers_sha256'] == proof['release_answers_sha256'] and run['tensors'] == runs[0]['tensors']
    return sha(check)


def audio_staging_controls():
    receipts = {}
    implementation = sha(base/'recipes/dixtral_stage_audio_blocks.py')
    for index in (1428,608):
        path = inputs/f'dixtral-audio-blocks-{index}.json'
        proof = read(path)
        assert proof['native_batch']==index and proof['implementation_sha256']==implementation
        assert all(proof['identical_'+k] for k in ('tokens','labels','answers'))
        placement = root/'outputs'/f'dixtral-audio-blocks-{index}'/'audio-block-placement.json'
        assert sha(placement)==proof['placement_sha256']
        if index==608:
            actual=read(placement)['batches'][0]
            assert set(proof['canonical_comparisons'])=={'dixtral-native-qa','dixtral-native-qa-independent'}
            for name,comparison in proof['canonical_comparisons'].items():
                canonical=root/'outputs'/name/'group-00604'
                assert sha(canonical/'completed.json')==comparison['completed_sha256']
                assert sha(canonical/'decoder-placement.json')==comparison['placement_sha256']
                assert comparison['tensors']=={k:actual[k] for k in ('tokens','labels')}
        receipts[str(index)]=sha(path)
    return receipts


def decode_group(part, starts, python, env, gpu_lock, host, host_identity, boot, pinned=False):
    archived = part.parent/'resident-oom-attempts'/part.name
    audio_attempt = part.parent/'audio-block-oom-attempts'/part.name
    while True:
        preserve_rebooted_group(part,starts,python,boot)
        prepare_batches(part,starts)
        execution = part/'execution.json'
        if execution.is_file():
            record = read(execution)
            assert record['log_sha256'] == sha(part/'decode.log')
            if record['returncode'] == 0:
                return
            audio_only = 'audio_block_placement_sha256' in read(part/'runtime.json')
            failed = audio_attempt if audio_only else archived
            if host is not None or failed.exists() or not resident_oom(part,starts,python,audio_only):
                raise RuntimeError(f'Native QA group failed. See {part}/decode.log')
            failed.parent.mkdir(exist_ok=True)
            part.rename(failed)
            continue
        log = part/'decode.log'
        if log.exists() or (part/'decode/test/qa_results.json').exists():
            raise RuntimeError(f'Incomplete native run at {part}. Preserve and diagnose the first failure before repeating.')
        launch_env = env
        recovery = {}
        for prior,audio_only,key in [(archived,False,'resident_failure_sha256'),
                                     (audio_attempt,True,'audio_block_oom_sha256')]:
            if prior.exists():
                assert resident_oom(prior,starts,python,audio_only)
                assert sha(part/'reference.jsonl.gz') == sha(prior/'reference.jsonl.gz')
                if host is not None:
                    raise SystemExit(os.EX_TEMPFAIL)
                recovery[key]=sha(prior/'execution.json')
        # Both installations produced identical native tokens in the placement controls.
        # Keep the decoder on the GPU and reserve its generation memory before each new group.
        check = inputs/'dixtral-torch210-qa-placement.json'
        control = read(check) if pinned and check.is_file() else {}
        pinned_audio_matches = (control.get('identical_native_and_staged_tensors') is True
                                and control.get('identical_native_and_staged_answers') is True
                                and control.get('implementation_sha256')==sha(base/'recipes/dixtral_stage_audio_blocks.py'))
        if pinned and starts==[pilot] and not archived.exists():
            launch_env=dict(env,DIXTRAL_DECODER_PLACEMENT='native-control',DIXTRAL_CUDA_MEMORY_FRACTION='0.96')
        elif pinned and pinned_audio_matches and not audio_attempt.exists():
            launch_env=dict(env,DIXTRAL_AUDIO_LAYER_STAGING='1')
            recovery['pinned_audio_block_control_sha256']=sha(check)
        elif pinned:
            if recovery:
                raise RuntimeError(f'Pinned QA memory failure at {part}. Inspect the preserved failed attempt before retrying.')
            launch_env=env
        elif host is None and gpu_lock.resolve()==root/'large-gpu.lock' and not audio_attempt.exists():
            recovery['audio_block_controls_sha256']=audio_staging_controls()
            launch_env=dict(env,DIXTRAL_AUDIO_LAYER_STAGING='1')
        elif recovery:
            recovery['four_question_token_control_sha256']=certified_staging()
            launch_env = dict(env,DIXTRAL_DECODER_PLACEMENT='staged',DIXTRAL_CUDA_MEMORY_FRACTION='0.96')
        with gpu_lock.open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            if host is not None and host_start(host)!=host_identity:
                raise SystemExit(os.EX_TEMPFAIL)
            write(part/'started.json',dict(boot_id=boot,pid=os.getpid(),environment=str(python),
                                          batch_starts=starts,reference_sha256=sha(part/'reference.jsonl.gz'),**recovery))
            cmd = list(map(str,['bash',base/'recipes/dixtral_asr.sh',part/'reference.jsonl.gz',part,'qa']))
            with log.open('x') as stream:
                process = subprocess.run(cmd,env=launch_env,cwd=base,stdout=stream,stderr=subprocess.STDOUT)
            record=dict(command=cmd,returncode=process.returncode,log_sha256=sha(log),**recovery)
            if host is not None:
                record.update(colocated_pid=host,gpu_lock=str(gpu_lock),allocator_fraction=env.get('DIXTRAL_CUDA_MEMORY_FRACTION'))
            write(execution,record)
        if process.returncode and host is not None:
            attempts=part.parent/'colocated-attempts'
            attempts.mkdir(exist_ok=True)
            suffix=len(list(attempts.glob(part.name+'-*')))+1
            failed=attempts/(part.name+f'-{suffix:03d}')
            part.rename(failed)
            if env.get('DIXTRAL_DECODER_PLACEMENT')=='staged' and 'torch.OutOfMemoryError:' in (failed/'decode.log').read_text():
                raise SystemExit(os.EX_TEMPFAIL)
            process.check_returncode()


def run(independent, gpu_lock, host=None, pilot_only=False, pinned=False):
    groups, summary_batches = plan()
    host_identity = host_start(host) if host is not None else None
    if host is not None and host_identity is None:
        raise SystemExit(os.EX_TEMPFAIL)
    folder, python = qa_paths(independent,pinned)
    assert Path(sys.executable).parent.parent.resolve() == python.parent.parent.resolve()
    if pinned:
        installed=read(python.parent.parent.parent/'runtime.json')
        assert installed['python']==str(python) and installed['torch']==installed['torchaudio']=='2.10.0+cu128'
    folder.mkdir(exist_ok=True)
    weights = read(inputs/'dixtral-asr-protocol.json')['weights']
    assert all(sha(root/'models/dixtral'/f)==digest for f,digest in weights.items())
    env = dict(os.environ,DIXTRAL_PYTHON=str(python),HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    ranked = []
    receipts = {}
    done_batches = 0
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    with (folder/'.decode.lock').open('a') as write_lock:
        if pilot_only:
            # A full-split writer owns the folder until all 19,512 items finish.
            # Its atomically published first group can be validated while it continues.
            first=folder/f'group-{pilot:05d}'
            while True:
                if (first/'completed.json').is_file():
                    receipt,_=validate(first,[pilot],python)
                    assert receipt==read(first/'completed.json')
                    return
                try:
                    fcntl.flock(write_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(2)
        else:
            fcntl.flock(write_lock,fcntl.LOCK_EX)
        for starts in groups:
            part = folder/f'group-{starts[0]:05d}'
            decode_group(part,starts,python,env,gpu_lock,host,host_identity,boot,pinned)
            receipt,rows = validate(part,starts,python)
            assert receipt['device']=='cuda'
            if (part/'completed.json').exists():
                assert read(part/'completed.json') == receipt
            else:
                write(part/'completed.json',receipt)
            receipts[part.name]=sha(part/'completed.json')
            if starts == [pilot] and not pinned:
                pilot_report(part)
            ranked.extend(rows)
            done_batches += len(starts)
            if done_batches == summary_batches:
                summary = summarize(ranked)
                summary['completed_group_sha256']=dict(receipts)
                write(folder/'native-summary.json',summary)
                assert full_summary(independent,pinned)[1]==summary['first_occurrence_ROUGE_L']
                print('summary',summary['first_occurrence_ROUGE_L'],summary['nonidentical_repeated_prompts'],flush=True)
                subprocess.run([sys.executable,base/'tools/results.py','--model','dixtral'],check=True)
            print('native questions processed',len(ranked),flush=True)
            if pilot_only:
                assert starts==[pilot] and len(ranked)==4
                return
    counts = Counter(q['qa_type'] for _,_,_,q,_ in ranked)
    sequence = roster()[2]
    assert sorted(i for i,*_ in ranked) == list(range(len(sequence)))
    assert counts == Counter(q['qa_type'] for _,_,q in sequence)
    complete = dict(raw_recordings=len({cut for _,cut,*_ in ranked}), counts=counts,
                    full_protocol_sha256=sha(inputs/'dixtral-native-qa-full-protocol.json'),
                    native_summary_sha256=sha(folder/'native-summary.json'), groups=len(groups))
    write(folder/'full-roster-completed.json',complete)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('plan','tokenizer-check','pilot-check','compare-cpu-batches','audit-progress','primary','independent'))
    p.add_argument('--folder',type=Path)
    p.add_argument('--gpu-lock',type=Path,default=root/'large-gpu.lock')
    p.add_argument('--while-process',type=int,help='Yield at a batch-group boundary when this colocated process ends.')
    p.add_argument('--pilot-only',action='store_true',help='Complete and retain the first canonical four-question batch.')
    p.add_argument('--pinned-runtime',action='store_true',help='Use the corresponding isolated PyTorch 2.10 CUDA installation and its own raw inference directory.')
    args = p.parse_args()
    if args.action=='plan':
        verified=verify_plan()
        print(len(verified['groups']),'groups;',verified['summary_batches'],'summary-containing batches;',
              verified['total_selected_questions'],'questions;',verified['selected_counts'])
    elif args.action=='pilot-check':
        print(pilot_report(args.folder.resolve()))
    elif args.action=='tokenizer-check':
        print(verify_tokenizer())
    elif args.action=='compare-cpu-batches':
        print(compare_cpu_batches())
    elif args.action=='audit-progress':
        groups, summary_count = plan()
        progress = {role:audit_completed_groups(role, groups,args.pinned_runtime) for role in ('primary','independent')}
        progress['released_questions'] = len(roster()[2])
        progress['summary_containing_batches'] = summary_count
        version = '-torch210' if args.pinned_runtime else ''
        dest = inputs / f"dixtral-native-qa{version}-progress-{progress['primary']['questions']}-{progress['independent']['questions']}.json"
        write(dest, progress)
        print(dest, [(r,progress[r]['counts_by_type']) for r in ('primary','independent')])
    else:
        run(args.action=='independent',args.gpu_lock,args.while_process,args.pilot_only,args.pinned_runtime)
