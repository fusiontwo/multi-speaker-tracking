"""Collect terminal evidence from the existing trainer without starting a training or evaluation worker."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = HERE.parent / 'final-20261206/gemma'
LOCAL = HERE.parent / 'resolution-20261207/gemma-local-final.json'
END = 11000


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evidence(step):
    folder = TRAIN / f'original-g3-{step}'
    verdict = read(folder/'g3-verdict.json')
    archive = TRAIN/'checkpoints'/f't1-first-{step:05d}.pt'
    assert verdict['step'] == step and verdict['checkpoint'] == sha(archive)
    hits = sum(verdict['hits'].values())
    assert {task: len(cases) for task, cases in verdict['cases'].items()} == dict(T1=2,T2=2,T3=2,T4=2)
    assert verdict['all_eight_expected_changes'] == (hits == 8)
    control_folder = TRAIN/f't1-controls-{step}'
    controls = read(control_folder/'summary.json')
    rotations = read(control_folder/'bearings-summary.json')
    assert controls['checkpoint'] == verdict['checkpoint']
    assert controls['n'] == rotations['recordings'] == 32
    for prefix in ('tasks-dry', 'tasks'):
        rows = [read(p) for p in (TRAIN/f'{prefix}-{step}').glob('T*-*.json')]
        for task in ('T1','T2','T3','T4'):
            panel = [r for r in rows if r['task'] == task and r['step'] == step]
            assert len({r['id'] for r in panel}) == len(panel) == 4
            assert all(len(r['generated']) == len(r['reference']) == 2 for r in panel)
    return dict(g3_hits=verdict['hits'], g3_passed=hits==8, checkpoint=verdict['checkpoint'],
                g3_receipt_sha256=sha(folder/'g3-verdict.json'), controls=controls['results']['all'],
                bearings_sha256=sha(control_folder/'bearings-summary.json'),
                official_cells=verdict['official_sft_measured_cells'])


def published_questions(stage):
    """Bind the scored manifests and the complete generated population to the final publication."""
    publication = read(stage/'results/publication.json')
    cohorts = {}
    for split in ('test', 'rsl'):
        pred = f'sft/eval/sft-{split}.jsonl'
        spec = f'sft/data/specs-{split}.jsonl'
        for name in (pred,spec):
            assert sha(stage/'results'/name) == publication['files'][name]
        scenes = [json.loads(line) for line in (stage/'results'/spec).read_bytes().splitlines()]
        questions = {(s['id'],idx):q for s in scenes for idx,q in enumerate(s['qa'])}
        tasks, capped, blank = Counter(), Counter(), Counter()
        seen = set()
        for line in (stage/'results'/pred).read_bytes().splitlines():
            row = json.loads(line)
            key = row['id'],row['qa']
            assert key not in seen and key in questions
            expected = questions[key]
            assert (row['task'],row['user'],row['reference']) == (expected['task'],expected['user'],expected['answer'])
            assert row['condition']=='sft' and row['audio_id']==row['spatial_id']==row['id']
            seen.add(key)
            tasks[row['task']] += 1
            capped[row['task']] += row['new_tokens'] == 1024
            blank[row['task']] += not row['prediction'].strip()
        assert seen == set(questions)
        score_name = f'sft/eval/score-A-{split}.json'
        assert sha(stage/'results'/score_name) == publication['files'][score_name]
        scores = read(stage/'results'/score_name)['sft']
        assert scores['n'] == dict(tasks)
        populations = {task:{key:scores[task]['primary'][key] for key in
                       ('n_az','n_el','n_dist','coverage','count_accuracy','slot_misses','slot_false_alarms')}
                       for task in ('T1','T3')}
        wer_counts = {task:{key:scores[task]['wer'][key] for key in ('n','filtered_over_3')}
                      for task in ('T3','T4')}
        cohorts[split] = dict(scenes=len(scenes), questions=len(seen), task_counts=dict(tasks),
            at_token_limit=dict(capped), blank_predictions=dict(blank), location_populations=populations,
            wer_counts=wer_counts, predictions_sha256=publication['files'][pred],
            manifest_sha256=publication['files'][spec])
    return cohorts


def write_report(dest, final, progress, development):
    tasks = ('T1','T2','T3','T4')
    lines = ['# Gemma 로컬 SFT 종료 실측', '',
             f"Adam {progress['step']:,}/11,000. 2,000부터 실제 9,000 update, "
             f"GPU 학습 {progress['train_seconds_from_2000']/3600:.3f}시간. "
             f"인수 후 {progress['step']-progress['arrival_step']:,} update, "
             f"GPU 학습 {progress['train_seconds_from_arrival']/3600:.3f}시간. 저장·평가·대기는 제외했다.",
             '', '| 과제 | 누적 학습 표본 | 인수 이후 | 독립 G3 적중 | 개발 자유 생성 쌍 적중 |',
             '|---|---:|---:|---:|---:|']
    for task in tasks:
        dev = development['development_pairs']['tasks-dry-11000'][task]
        lines.append(f"| {task} | {progress['task_presentations'][task]:,} | "
                     f"{progress['task_presentations_since_arrival'][task]:,} | "
                     f"{final['g3_hits'][task]}/2 | {dev['free_pair_hits']}/{dev['pairs']} |")
    answers = progress['actual_answers']
    first, second, absent = (
        sum(category.get(label, 0) for category in answers['T4_target_counts'].values())
        for label in ('source_1', 'source_2', 'none'))
    yes, no = (sum(category.get(label, 0) for category in answers['T2_answer_counts'].values())
               for label in ('yes', 'no'))
    lines += ['', f"T2 학습에서 정답이 yes인 표본은 {yes:,}개, no인 표본은 {no:,}개였다. "
              f"T4에서 첫 번째 발화의 전사가 정답인 표본은 {first:,}개, 두 번째는 {second:,}개, "
              f"질문에 해당하는 화자가 없어 정답이 none인 표본은 {absent:,}개였다. "
              f"실제 사용한 T4 장면·질문 조합은 {answers['distinct_scene_questions']['T4']:,}개다. "
              "마이크 중심·음원 좌표와 질문으로 각 T4 표본의 목표 화자를 검산했다."]
    full = read(dest/'full-development.json')
    lines += ['', '| 독립 개발 전체 | 정상 입력에서 종료 | 공간 제거 시 종료 | 제거 시 답변 변경 |',
              '|---|---:|---:|---:|']
    for task in tasks:
        native = full['modes']['native']['tasks'][task]
        zero = full['modes']['zero_projected']['tasks'][task]
        lines.append(f"| {task} | {native['ended']}/32 | {zero['ended']}/32 | {full['changed'][task]}/32 |")
    lines += ['', '| T4 요청 대상 | 입력 | 질문 | 정답과 완전히 일치 | 다른 화자 전사와 완전히 일치 | 단어 오류 / 참조 단어 |',
              '|---|---|---:|---:|---:|---:|']
    for speaker, label in [('source_1', '첫 발화'), ('source_2', '둘째 발화'), ('none', '해당 화자 없음')]:
        for mode, display in [('native', '정상'), ('zero_projected', '공간 제거')]:
            counts = full['modes'][mode]['tasks']['T4']['transcription_by_requested_source'][speaker]
            correct = counts.get('literal_none' if speaker == 'none' else 'exact_target_transcript', 0)
            lines.append(f"| {label} | {display} | {counts['questions']} | {correct} | "
                         f"{counts.get('exact_other_audible_transcript', 0)} | "
                         f"{counts['word_errors']}/{counts['reference_words']} |")
    lines += ['', '| 실제 두 화자가 있는 장면 | 입력 | 방위 | 고도 | 거리 | 두 화자의 6필드 전체 일치 |',
              '|---|---|---:|---:|---:|---:|']
    for task in ('T1', 'T3'):
        for mode, display in [('native', '정상'), ('zero_projected', '공간 제거')]:
            group = full['modes'][mode]['tasks'][task]['fields_by_audible_speakers']['2']
            scores = [f"{group[k+'_exact']}/{group[k+'_expected']}" for k in
                      ('azimuth_degrees', 'elevation_degrees', 'distance_meters', 'six_fields')]
            lines.append(f"| {task} | {display} | " + " | ".join(scores) + " |")
    exchanged = read(dest/'source-exchange.json')['tasks']
    lines += ['', '| 화자 위치 교환 | 두 조건에서 각각 올바른 목표를 선호한 질문 | 두 답변의 텍스트가 달라진 질문 |',
              '|---|---:|---:|']
    for task in tasks:
        result = exchanged[task]
        lines.append(f"| {task} | {result['paired_hits']}/{result['cases']} | {result['text_changed']}/{result['cases']} |")
    lines += ['', '[동일한 배열·방·모노 발화에서 화자 위치만 교환한 결과](source-exchange.json)']
    lines += ['', '[개발 128문항의 과제별 점수, 화자별 위치 정확도 및 전사 오류](full-development.json)']
    lines += ['', f"등록 G3는 {sum(final['g3_hits'].values())}/8이다. "
              f"공식 평가 {final['official_cells']}/24, 별도 로컬 평가 {len(final['local_cells'])}/24.",
              '', '| 개발 입력 | 과제 | 전사 단어 오류 / 참조 단어 | 종료 토큰까지 생성 |',
              '|---|---|---:|---:|']
    for panel, name in [('tasks-dry-11000','원래 mono'), ('tasks-11000','잔향 mono')]:
        for task in ('T3', 'T4'):
            row = development['development_pairs'][panel][task]
            score = row['transcription']
            lines.append(f"| {name} | {task} | {score['word_errors']}/{score['reference_words']} | "
                         f"{score['completed_replies']}/{row['replies']} |")
    lines += ['', 'T3 전사는 먼저 들린 화자와 다음 화자를 각 위치 슬롯에 맞춰 채점했다. '
              'T4 전사는 요청된 화자와 비교했다. 모든 개발 응답의 삽입·삭제·치환을 포함한다.',
              '', '| 32장면 T1 | 방위 | 고도 | 거리 | 두 화자 6필드 모두 일치 |', '|---|---:|---:|---:|---:|']
    for name, control in final['controls'].items():
        fields = [control['fields'][k] for k in ('azimuth_degrees','elevation_degrees','distance_meters')]
        values = ' | '.join(f"{v['correct']}/{v['expected']}" for v in fields)
        lines.append(f"| {name} | {values} | {control['all_fields_correct']}/{control['n']} |")
    heldout = final['heldout_tasks']
    members = final['heldout_membership']['fields']
    lines += ['', '| 등록 G3 표본 구성 | 고유 수 | 학습과 일치 | 개발과 일치 |',
              '|---|---:|---:|---:|']
    for key, name in [('room_dimensions','방 크기 조합'), ('utterance_ids','배정된 발화 ID'),
                      ('speaker_ids','배정된 화자 ID'), ('audible_transcripts','발화된 정규화 전사')]:
        group = members[key]
        lines.append(f"| {name} | {group['registered']} | {group['shared_with_train']} | {group['shared_with_development']} |")
    lines += ['', '| 독립 G3 과제 | 물리·질문 쌍 적중 | 원래 출력의 EOT | projector 제거 후 답이 바뀐 수 |',
              '|---|---:|---:|---:|']
    for task, row in heldout.items():
        raw, zero = row['modes']['sft'], row['modes']['zero']
        lines.append(f"| {task} | {row['g3_hits']}/2 | {raw['terminated']}/2 | {zero['changed_from_native']}/2 |")
    t4 = heldout['T4']['modes']['sft']
    lines += ['', f"T4 독립 패널에서 빈 위치에 실제로 `none`을 생성한 응답은 "
              f"{t4['literal_none']}/{t4['none_reference']}개다. 그중 빈 문자열로 정규화된 비어 있지 않은 "
              f"응답은 {t4['nonempty_normalized_away']}개다."]
    if final['local_cells']:
        cohorts = final['local_populations']
        lines += ['', '## 로컬 재구성 Synthetic·RSL2019 전체 평가', '',
                  '| 평가 입력 | 장면 | 자유 생성 문항 | T1 | T2 | T3 | T4 | 최대 토큰 도달 | 빈 응답 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, split in [('Synthetic','test'), ('RSL2019','rsl')]:
            cohort = cohorts[split]
            counts = ' | '.join(str(cohort['task_counts'][task]) for task in tasks)
            lines.append(f"| {name} | {cohort['scenes']:,} | {cohort['questions']:,} | {counts} | "
                         f"{sum(cohort['at_token_limit'].values())} | {sum(cohort['blank_predictions'].values())} |")
        lines += ['', '| 입력 | 과제 | 방위·극각·거리 MAE에 들어간 필드 수 | 참조 화자의 방위 출력률 | 누락·오검출 슬롯 |',
                  '|---|---|---|---:|---|']
        for name, split in [('Synthetic','test'), ('RSL2019','rsl')]:
            for task, counts in cohorts[split]['location_populations'].items():
                fields = [str(counts[key]) for key in ('n_az','n_el','n_dist')]
                coverage = '정의되지 않음' if counts['coverage'] is None else f"{100*counts['coverage']:.2f}%"
                lines.append(f"| {name} | {task} | {' / '.join(fields)} | {coverage} | "
                             f"{counts['slot_misses']} / {counts['slot_false_alarms']} |")
        lines += ['', '| 입력 | 과제 | 전사가 있는 WER 표본 | 논문 WER > 3.0 제외 수 |',
                  '|---|---|---:|---:|']
        for name, split in [('Synthetic','test'), ('RSL2019','rsl')]:
            for task, counts in cohorts[split]['wer_counts'].items():
                lines.append(f"| {name} | {task} | {counts['n']} | {counts['filtered_over_3']} |")
        lines += ['', '| 로컬 평가 입력 | 과제 | 지표 | 실측 |', '|---|---|---|---:|']
        for cell in final['local_cells']:
            value = '정의되지 않음' if cell['local'] is None else f"{cell['local']:.4f}"
            lines.append(f"| {cell['dataset']} | {cell['task']} | {cell['metric']} | {value} |")
        lines += ['', '공개 기반 모델에 독립 재구성한 학습 데이터를 사용했다. 두 채점기가 전체 예측을 독립적으로 읽었다. '
                  '저자 공식 평가 24셀은 전부 미측정이다.']
    lines += ['', '[저장한 optimizer와 다음 표본](optimizer.json) · [단계별 개발 평가](development.json) · '
              '[종료 판정과 체크포인트 SHA-256](result.json)']
    pending = dest/'REPORT.pending'
    pending.write_text('\n'.join(lines)+'\n')
    pending.replace(dest/'REPORT.md')


def publish_result(dest):
    """Publish the optimizer record, evaluation receipts and their source JSON on the approved branch."""
    files = [dest/n for n in ('REPORT.md','result.json','optimizer.json','development.json','full-development.json','source-exchange.json')]
    files.extend(sorted((TRAIN/f'source-exchange-{END}').glob('*.json')))
    files.extend(sorted((TRAIN/f'full-development-{END}').glob('*.json')))
    files.extend(TRAIN/n for n in ('commits.jsonl','timing.jsonl'))
    for step in (3500,5000,8000,END):
        for panel in ('tasks-dry', 'tasks'):
            files.extend(sorted((TRAIN/f'{panel}-{step}').glob('T[1-4]-val-*.json')))
    files.extend(sorted((TRAIN/'matched-dev').glob('dev-[0-9][0-9][0-9][0-9][0-9].json')))
    controls = TRAIN/f't1-controls-{END}'
    files.extend(controls/n for n in ('summary.json','bearings-summary.json'))
    files.extend(sorted(controls.glob('val-t1-*.json')))
    files.extend(sorted(controls.glob('bearings-val-t1-*.json')))
    gate = TRAIN/f'original-g3-{END}'
    files.extend(gate/n for n in ('g3-verdict.json','g3-scores.json'))
    files.extend(sorted((gate/'g3-predictions').glob('*-test-t[1-4]-*.json')))
    if read(dest/'result.json')['g3_passed']:
        files.append(LOCAL)
    publish_files(files, 'Record completed local Gemma curriculum and registered development results')


def publish_files(files, message):
    branch = 'baseline-community-ready'
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    if git('branch','--show-current') != branch:
        raise RuntimeError('Terminal evidence is ready in the workspace; the checked-out branch changed.')
    old = git('rev-parse','HEAD')
    remote = git('ls-remote','--heads','origin',f'refs/heads/{branch}').split()[0]
    paths = [str(p.relative_to(ROOT)) for p in files]
    if old != remote:
        # A network interruption may have left precisely our completed local commit awaiting push.
        changed = set(git('diff-tree','--no-commit-id','--name-only','-r',old).splitlines())
        prefix = git('rev-parse','--show-prefix')
        if not (git('rev-parse','HEAD^') == remote and git('log','-1','--format=%s') == message
                and changed <= {prefix + p for p in paths} and not git('diff','--name-only','HEAD','--',*paths)):
            raise RuntimeError('Terminal evidence is ready; the local and remote branch histories differ.')
        git('push','origin',f'{old}:refs/heads/{branch}')
        return
    git('add','--intent-to-add','--', *paths)
    git('diff','--check','HEAD','--', *paths)
    if not git('diff','--name-only','HEAD','--', *paths):
        return
    git('commit','--only','-m',message,'--', *paths)
    commit = git('rev-parse','HEAD')
    git('push','origin',f'{commit}:refs/heads/{branch}')
    assert git('ls-remote','--heads','origin',f'refs/heads/{branch}').split()[0] == commit


def verify_stage(step, dest):
    """Verify the exact saved stage even when the trainer has already advanced."""
    panels = [TRAIN/f'{prefix}-{step}' for prefix in ('tasks-dry','tasks')]
    for panel in panels:
        paths = list(panel.glob('T[1-4]-val-*.json'))
        if len(paths) != 16:
            return False
        assert all(read(p)['step'] == step for p in paths)
    if not (TRAIN/f'full-development-{step}/complete.json').is_file():
        return False
    if step == 8000 and not (TRAIN/f'source-exchange-{step}/complete.json').is_file():
        return False
    archive = TRAIN/'checkpoints'/f't1-first-{step:05d}.pt'
    dest.mkdir(exist_ok=True, parents=True)
    optimizer, development = dest/'optimizer.json', dest/'development.json'
    gpu_python = ROOT/'.artifacts/env/dixtral-gpu/bin/python'
    independent = ROOT/'.artifacts/env/dicow-independent/bin/python'
    subprocess.run([str(gpu_python), '-IB', str(HERE/'gemma_progress.py'), '2955',
                    '--checkpoint', str(archive), '--output', str(optimizer)], check=True)
    subprocess.run([sys.executable, '-IB', str(HERE/'gemma_development.py'), '--progress', str(optimizer),
                    '--output', str(development)], check=True)
    subprocess.run([str(independent), '-IB', str(HERE/'verify_gemma_transcripts.py'), str(development)], check=True)
    info, dev = read(optimizer), read(development)
    assert info['step'] == dev['through_step'] == step and info['sha256'] == dev['training_checkpoint']
    assert sum(info['task_presentations'].values()) == step*8
    assert set(dev['development_pairs'][panels[0].name]) == {'T1','T2','T3','T4'}
    verify_full_development(step, dest, info['sha256'])
    if step == 8000:
        verify_exchange(step, dest, info['sha256'])
    return True


def verify_exchange(step, dest, checkpoint):
    path = dest/'source-exchange.json'
    subprocess.run([sys.executable, '-IB', str(HERE/'gemma_source_exchange.py'), '--verify', str(step),
                    '--output', str(path)], check=True)
    assert read(path)['checkpoint'] == checkpoint
    return sha(path)


def verify_full_development(step, dest, checkpoint):
    path = dest/'full-development.json'
    subprocess.run([sys.executable, '-IB', str(HERE/'gemma_full_development.py'), str(step),
                    '--output', str(path)], check=True)
    receipt = read(path)
    assert receipt['checkpoint'] == checkpoint and receipt['questions'] == {5000:32, 8000:64, END:128}[step]
    measured = receipt['modes']['native']['tasks']
    independent = ROOT/'.artifacts/env/dicow-independent/bin/python'
    if 'T1' in measured or 'T3' in measured:
        subprocess.run([str(independent), '-IB', str(HERE/'verify_gemma_transcripts.py'), '--locations', str(path)],
                       check=True)
    if 'T4' in measured:
        subprocess.run([str(independent), '-IB', str(HERE/'verify_gemma_transcripts.py'), '--t4-sources', str(path)],
                       check=True)
    return sha(path)


def publish_stages():
    for step in (5000,8000):
        dest = HERE/f'gemma-{step}'
        while not verify_stage(step,dest):
            time.sleep(60)
        files = [dest/'optimizer.json',dest/'development.json']
        files.append(dest/'full-development.json')
        files.extend(sorted((TRAIN/f'full-development-{step}').glob('*.json')))
        if step == 8000:
            files.append(dest/'source-exchange.json')
            files.extend(sorted((TRAIN/f'source-exchange-{step}').glob('*.json')))
        for prefix in ('tasks-dry','tasks'):
            files.extend(sorted((TRAIN/f'{prefix}-{step}').glob('T[1-4]-val-*.json')))
        publish_files(files,f'Verify Gemma Adam {step} curriculum draws and independent development generations')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--publish', action='store_true', help='Commit terminal evidence and push the approved branch')
    parser.add_argument('--check-existing', type=int, choices=(2000,11000))
    args = parser.parse_args()
    if args.check_existing:
        print(json.dumps(evidence(args.check_existing)['g3_hits']))
        return
    verdict = TRAIN/f'original-g3-{END}/g3-verdict.json'
    def ready():
        return verdict.is_file() and (not read(verdict)['all_eight_expected_changes'] or LOCAL.is_file())
    if args.wait:
        if args.publish:
            publish_stages()
        while not ready():
            time.sleep(60)
    if not ready():
        raise SystemExit('The terminal checkpoint and its registered results are pending.')
    final = evidence(END)
    assert final['official_cells'] == 0
    dest = HERE/'gemma-terminal'
    dest.mkdir(exist_ok=True)
    optimizer = dest/'optimizer.json'
    archive = TRAIN/'checkpoints/t1-first-11000.pt'
    subprocess.run([str(ROOT/'.artifacts/env/dixtral-gpu/bin/python'), '-IB', str(HERE/'gemma_progress.py'),
                    '2955', '--checkpoint', str(archive), '--output', str(optimizer)], check=True)
    subprocess.run([sys.executable,'-IB',str(HERE/'gemma_development.py'),'--progress',str(optimizer),
                    '--output',str(dest/'development.json')],check=True)
    independent_python = ROOT/'.artifacts/env/dicow-independent/bin/python'
    subprocess.run([str(independent_python), '-IB', str(HERE/'verify_gemma_transcripts.py'),
                    str(dest/'development.json')], check=True)
    heldout = subprocess.check_output([str(independent_python), '-IB', str(HERE/'gemma_heldout.py'), str(END)])
    breakdown = json.loads(heldout)
    assert breakdown['checkpoint'] == final['checkpoint']
    final['heldout_tasks'] = breakdown['tasks']
    final['heldout_membership'] = breakdown['split_membership']
    progress = read(optimizer)
    assert progress['step'] == END and progress['sha256'] == final['checkpoint']
    assert sum(progress['task_presentations'].values()) == 8*END and not progress['next_batch']
    final['full_development_sha256'] = verify_full_development(END, dest, final['checkpoint'])
    final['source_exchange_sha256'] = verify_exchange(END, dest, final['checkpoint'])
    development = read(dest/'development.json')
    assert len(development['development_pairs']) == 10
    final['local_cells'] = []
    if final['g3_passed']:
        local = read(LOCAL)
        assert local['official_cells'] == 0 and len(local['local_cells']) == 24
        stage = ROOT/'.artifacts/outputs/phasecoder-llm-20261202/gemma-runs/t1-first-11000-local-eval'
        assert read(stage/'run.json')['checkpoint'] == final['checkpoint']
        assert sha(stage/'run.json') == local['run'] and sha(stage/'results/publication.json') == local['publication']
        final['local_cells'] = local['local_cells']
        final['local_populations'] = published_questions(stage)
    pending = dest/'result.pending'
    pending.write_text(json.dumps(final, indent=2)+'\n')
    pending.replace(dest/'result.json')
    write_report(dest, final, progress, development)
    if args.publish:
        publish_result(dest)


if __name__ == '__main__':
    main()
