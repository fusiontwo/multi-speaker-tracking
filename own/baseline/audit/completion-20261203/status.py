"""Publish receipt-linked progress separately from the frozen adjudication."""
import csv
import fcntl
import hashlib
import json
import re
import shutil
from decimal import Decimal
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import refresh
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ART=ROOT/'.artifacts'
PF=ROOT/'research_baseline/paper_faithful'

def read(p):
    return json.loads(p.read_bytes())

def latest_table():
    rows=list(csv.DictReader((PF/'GEMMA_TABLE3_20261203.csv').open()))
    assert len(rows)==48 and sum(r['system']=='spatial SFT' for r in rows)==24
    pilot=HERE/'gemma/kv/g3-training.json'
    pilot_state=read(pilot) if pilot.is_file() else {}
    pilot_done=pilot_state.get('done') and pilot_state['global_step']==5
    verdict=HERE/'gemma/g3-verdict.json'
    function_status=read(verdict)['status'] if verdict.is_file() else '공간 기능 대조 대기'
    for row in rows:
        adapted=row['system']=='spatial SFT'
        row.update(licensed_weights='verified', weight_manifest='gemma/weights.json', G1='PASS', G2='PASS' if (HERE/'gemma/kv/g2.json').is_file() else '수정 후 재평가 중',
                   training_assets='gemma/kv/g3-training.json' if adapted and pilot_done else '',
                   reduced_pilot='5/5 updates, 40 examples' if adapted and pilot_done else '',
                   G3=function_status if adapted else '',
                   current_reason=('공식 평가 명단·정답과 학습 및 기능 검증 필요' if row['system']=='spatial SFT'
                                   else '공식 평가 명단·정답 필요'), official_measurement='미측정')
        row['historical_reason']=row.pop('reason')
    refresh.write_csv(HERE/'gemma/table3-current.csv',rows)

def status():
    now=datetime.now(ZoneInfo('Asia/Seoul'))
    with (PF/'CONDITION_EVIDENCE_20261203.csv').open() as f:
        local={r['condition_id']:r['local_execution_evidence'].partition(':')[0] for r in csv.DictReader(f)}
    assert len(local)==126 and set(local.values()) <= {'measured','prepared','blocked'}
    measurable=sum(v!='blocked' for v in local.values())
    measured_conditions=sum(v=='measured' for v in local.values())
    current=sorted((ROOT/'evidence/inputs').glob('acceptance-test-20261203-*.json'))[-1]
    test=read(current)
    diari=list(csv.DictReader((ROOT/'audit/diarizen-v2-followup/full-meeting/per-record.tsv').open(),delimiter='\t'))
    dar_finished=[r for r in diari if r['comparison_DER_percent'] and r['release_DER_percent'] and r['RTTM_equal']]
    dar_equal=sum(r['RTTM_equal']=='True' and float(r['comparison_minus_release_pp'])==0 for r in dar_finished)
    by_uid={r['recording']:r for r in dar_finished}
    additional={}
    restored=HERE/'diarizen/continued.json'
    if restored.is_file():
        row=read(restored)
        additional[row['uid']]=(row['native_release']['DER_percent'],row['continued_comparison']['DER_percent'],row['rttm_equal'])
    remaining=HERE/'diarizen/remaining-progress.json'
    if remaining.is_file():
        for uid,row in read(remaining)['finished_here'].items():
            additional[uid]=(row['sides']['release']['score'],row['sides']['comparison']['score'],row['rttm_equal'])
    for uid in additional.keys() & by_uid.keys():
        a,b,equal_rttm=additional[uid]
        raw=by_uid[uid]
        assert a==float(raw['release_DER_percent']) and b==float(raw['comparison_DER_percent']) and equal_rttm==(raw['RTTM_equal']=='True')
    extra=additional.keys()-by_uid.keys()
    unique=len(by_uid)+len(extra)
    equal_outputs=dar_equal+sum(additional[k][0]==additional[k][1] and additional[k][2] for k in extra)
    dar_note=f"DiariZen AISHELL-4의 PyTorch 버전 대조는 {unique}/20개, RTTM·DER 일치 {equal_outputs}개다."
    if restored.is_file():
        dar_note+=" 이 중 L_R004S06C01은 설치 B의 원본 segmentation 출력을 복원하고 실제 embedding·clustering과 두 scorer를 다시 실행했다. [재개 증빙](diarizen/continued.json)."
    variable=read(ROOT/'audit/spatex-ditd-followup/progress.json')
    ditd=f"새 전수 재계산은 {variable['complete']}/{variable['expected']}장면."
    target_path=HERE/'variable/target-1000.json'
    if target_path.is_file():
        result=read(target_path)
        assert result['complete_scenes']==1000
        ditd+=f" 9·10채널 대상 각 500장면의 CPU FP32 dITD는 {result['pooled_us']:.6f} µs이고 공식 scorer는 {result['official_us']:.6f} µs다. [전체 대상 쌍별 검산](variable/target-1000.json)."
    ditd_dir=ROOT/'audit/spatex-ditd-followup'
    if (ditd_dir/'SHA256SUMS').is_file():
        full=read(ditd_dir/'summary.json')['pooled_9_10_unmatched']
        assert variable['complete']==1500 and full['scenes']==1000
        ditd=(f"1,500장면 전수 재계산 완료. 9–10채널 1,000장면의 독립 CPU dITD "
              f"{full['independent_us']:.6f} µs, 동일 파형의 공식 scorer {full['release_cpu_us']:.6f} µs. "
              f"두 scorer의 장면별 불일치 {full['independent_vs_release_different_scenes']}개. "
              "[9·10채널 하위 집계와 500장면 대조](../spatex-ditd-followup/RESULTS.md).")
    b_path=HERE/'variable/fp32-B-result.json'
    if b_path.is_file():
        b=read(b_path)
        ditd+=(f" 별도 설치 B의 전체 1,000장면 FP32 결과는 {b['cpu_B_us']:.6f} µs다. "
               f"마이크 쌍별 지연 벡터와 장면 점수가 일치한 장면은 {b['cpu_lag_vector_equal']}/1,000, "
               f"{b['cpu_scene_score_equal']}/1,000이며 출력 파형 해시 일치는 {b['cpu_wave_hash_equal']}/1,000이다. "
               "FP32 보충 평가 1셀은 기존 사후 공차 이내이고 원래 AMP 30/31 판정은 유지한다. "
               "[두 설치 및 기존 AMP 비교](variable/fp32-B-result.json).")
    elif target_path.is_file() and read(target_path)['inside_previous_posthoc_band']:
        wave_root=ART/'outputs/spatex-ditd-fp32-b-20261203'
        receipts={(p.parent.name,p.name) for p in wave_root.glob('*/*.json')}
        pointer=HERE/'variable/ram-storage.path'
        if pointer.is_file():
            stage=Path(pointer.read_text().strip())
            assert stage.parent==Path('/dev/shm')
            receipts.update((p.parent.name,p.name) for p in (stage/'waves').glob('*/*.json') if not p.is_symlink())
        ditd+=f" CPU A는 기존 사후 공차 이내이며, 별도 설치 B의 동일 FP32 평가 증빙은 {len(receipts)}/1,000개다."
    nsfdir=ART/'outputs/dicow-direct-20261203'
    arms=[]
    for mode in ('oracle','diar'):
        for side in ('a','b'):
            out=HERE/'dicow'/f'nsf-{mode}-{side}.json'
            stage=f'{mode} {side.upper()}'
            if out.exists():
                receipt=read(out)
                reference=Decimal('16.0' if mode=='oracle' else '26.6')
                distance=abs(100*Decimal(receipt['counts']['errors'])/Decimal(receipt['counts']['length'])-reference)
                arms.append(f"{stage} {len(receipt['per_session'])}/160, tcpWER {receipt['tcpwer']:.6f}% (논문 차이 {distance:.6f}%p, 공차 0.1%p)")
                continue
            recovery=ART/'outputs/dicow-nsf-b-token-recovery'
            if (mode,side)==('diar','b') and (recovery/'events.jsonl').is_file():
                stored=len(list((recovery/'tokens').glob('[0-9]*.json')))
                arms.append(f"{stage} 이전 실행 137/389에서 RAM 보호 중단, 새 실행은 {stored}/389배치의 토큰·라벨 저장. [복구 등록](dicow/recovery/registration.md)")
                continue
            measured=sorted((nsfdir/side/'nsf').glob(f'{mode}-*/result.json'),key=lambda p:p.stat().st_mtime)
            if measured:
                raw=read(measured[-1])
                assert raw['sessions']==160
                arms.append(f"{stage} 공식 채점 160/160, {raw['tcp_errors']:,}/{raw['tcp_length']:,}단어, tcpWER {raw['tcpWER_percent']:.6f}% (독립 검산 중)")
                continue
            logs=sorted((nsfdir/side/'nsf').glob(f'{mode}-*/decode.log'),key=lambda p:p.stat().st_mtime)
            if not logs:
                arms.append(f'{stage} 대기')
                continue
            matches=re.findall(rb'(\d+)/(\d+) \[',logs[-1].read_bytes()[-18000:])
            arms.append(stage+((' %s/%s 배치'%tuple(x.decode() for x in matches[-1])) if matches else ' 초기화'))
    complete=sum((HERE/'dicow'/f'nsf-{mode}-{s}.json').exists() for mode in ('oracle','diar') for s in ('a','b'))
    upd=HERE/'spatex/corrected/updates.json'
    steps=read(upd)[-1]['step']-2840 if upd.exists() and (upd.parent/'resume.pt').is_file() else 0
    decisions_path=HERE/'dicow/nsf-decisions.json'
    decisions=read(decisions_path) if decisions_path.is_file() else {}
    coverage_notes=[]
    coverage_dir=HERE/'dicow/track-coverage'
    for side in ('a','b'):
        track_file=coverage_dir/(side+'.json')
        spk_file=HERE/'dicow/speakers'/('nsf-diar-'+side+'.json')
        if not spk_file.exists():
            continue
        if not track_file.exists():
            import subprocess
            checker=([str(HERE/'dicow/recovery/coverage_b.py')] if side=='b' and (HERE/'dicow/recovery/verified/nsf-diar-b.json').is_file() else [str(coverage_dir/'assess.py'),side])
            subprocess.run([sys.executable,'-IB',*checker],check=True)
        tracks=read(track_file)
        missing=tracks['no_emitted_segments']
        coverage_notes.append(f"설치 {side.upper()}의 {tracks['tracks']}개 입력 화자 트랙 중 전사 구간이 없는 트랙은 "
                              f"{missing}개이며, 이 중 정답 발화 시간과 겹친 트랙은 {tracks['missing_with_reference_overlap']}개다. "
                              f"[화자별 조건부 입력·출력](dicow/track-coverage/{side}.json).")
    stream_coverage=' '.join(coverage_notes)
    new_matches=sum(x['status']=='NUMERICALLY MATCHED BUT NOT PROMOTED' for x in decisions.values())
    adjudicated=sum(x['status']!='INCONCLUSIVE' for x in decisions.values())
    paired_verdict=' · '.join(f"{x['mode']} {x['status']} (전사 파일 동일 {x['equal_hypothesis_meetings']['raw_identical']}/160)" for x in decisions.values())
    if paired_verdict:
        paired_verdict=' [A/B 조건별 판정](dicow/nsf-decisions.json) '+paired_verdict+'.'

    native=read(ROOT/'audit/spatex-full-pair-training/direction/corrected/status.json')
    native_text=f"네이티브 CUDA 수정본은 {native['phase']} 단계다."
    standard=HERE/'spatex/native-standard/result.json'
    if native['phase']=='complete' and standard.is_file():
        four=read(Path(read(standard)['receipt']))['endpoints']
        endpoint=ROOT/'audit/spatex-full-pair-training/direction/corrected'/native['attempt']/'comparison.json'
        comp=read(endpoint)
        gate=comp['endpoints']['eval-corrected-gate']['requested']
        arms4=' · '.join(f"{name} {row['requested']['joint']}/16 및 {row['requested']['quiet']}/16" for name,row in four.items())
        training=read(endpoint.parent/'train-corrected/done.json')
        seconds=sum(x['seconds'] for x in training['updates'])/len(training['updates'])
        native_text=(f"RTX 5080 수정본 축소 경로에서 {training['presentations']}개 제시·{len(training['updates'])}회 업데이트에 {training['elapsed_seconds']:.2f}초, 업데이트 구간 평균 {seconds:.3f}초, 최대 CUDA 예약 {training['cuda_peak_reserved_bytes']/2**30:.2f} GiB였다. "
                     f"수정본의 공식 장면 방향 전환은 {gate['switched']}/16으로 12/16 미달이다. 같은 새 CUDA holdout의 양방향 전환 및 조용한 화자 선택은 {arms4}. "
                     "[네 가중치의 장면별 CUDA 대조](spatex/native-standard/four-arm-readback.json) · [수정본 Gate 판정](../spatex-full-pair-training/direction/corrected/RESULT.md).")
    scores=HERE/'spatex/cpu-comparison.json'
    spatex='새 holdout 채점 전'
    if scores.exists():
        spatex=' · '.join(f"{arm} 방향 동시 전환 {r['modes']['requested']['joint']}/16, quiet {r['modes']['requested']['quiet']}/16" for arm,r in read(scores).items())
    repaired=HERE/'spatex/single/continuation/result.json'
    if repaired.is_file():
        v=read(repaired)
        if 'scored' in v:
            vals=v['scored']
            items=', '.join(f"{name} {vals[name]['fresh']['quiet']}/16" for name in ('original','radial','release85'))
            spatex+=f". 단일 목표 방위 보정의 별도 8-update 대조에서 64개 학습 장면 중 {v['changed']}개의 파형이 달라졌다. 새 dev의 quiet 선택은 {items}이다. [실제 원본·수정본 비교](spatex/single/continuation/result.json)"
    elif (HERE/'spatex/single/continuation/independent-endpoints.json').is_file():
        validation=read(HERE/'spatex/single/continuation/independent-endpoints.json').get('release85')
        if validation:
            scores85=validation['fresh']['counts']
            spatex+=(f". 단일 목표 실험의 새 dev에서 공개 85.pt는 전환 {scores85['joint']}/16, "
                     f"quiet {scores85['quiet']}/16이었다. [장면별 재집계](spatex/single/continuation/independent-endpoints.json)")
        leases=HERE/'spatex/single/continuation/arm-leases.json'
        if leases.exists():
            location=ART/'outputs/spatex-fixed4-single-radial-20261203/bounded-epoch-2'
            def steps_in(arm):
                progress=location/arm/'progress.json'
                return len(read(progress)) if progress.exists() else 0
            spatex+=(f". 메모리 보호선에서 CPU 학습이 한 번 중단됐다. 같은 초기점의 optimizer에서 현재 "
                     f"원본 {steps_in('original')}/8, 방위 보정 {steps_in('radial')}/8 업데이트를 저장했다. "
                     "[실행 시간 및 재개](spatex/single/continuation/arm-leases.json)")
    offline=HERE/'spatex/single/continuation/frozen-validation/result.json'
    if offline.is_file():
        v=read(offline)
        if 'counts' in v:
            contrast=', '.join(f"{arm} 전환 {out['fresh']['joint']}/16 · quiet {out['fresh']['quiet']}/16"
                               for arm,out in v['counts'].items())
            spatex+=(f". 원본·방위 수정본을 각각 {v['training_presentations']}개 동일 학습 장면에 노출한 저장 가중치의 "
                     f"독립 dev 판정은 {contrast}이다. [동일 노출량 검산](spatex/single/continuation/frozen-validation/result.json)")
    paired=HERE/'spatex/paired'
    if (paired/'updates.json').is_file() and (not scores.exists() or 'paired' not in read(scores)):
        count=len(read(paired/'updates.json'))
        receipts={p.name for p in paired.glob('dev-*.json')}
        ram_path=paired.parent/'ram-holdout.path'
        if ram_path.exists():
            stage=Path(ram_path.read_text().strip())
            assert stage.parent==Path('/dev/shm')
            receipts.update(p.name for p in (stage/'view/paired').glob('dev-*.json'))
        spatex+=f". 기존 paired CPU 대조는 [저장 위치](spatex/paired/updates.json) Adam {2840+count}단계, {count}/12 업데이트, 새 holdout 개별 채점 {len(receipts)}/16개"
    level_file=HERE/'spatex/equal/results.json'
    equal=''
    if level_file.is_file():
        levels=read(level_file)
        metrics=[f"{name} {levels[name+'/all/0']['joint']}/16" for name in ('85.pt','hold3','corrected') if name+'/all/0' in levels]
        equal=' 두 화자를 같은 음량으로 맞춘 test-clean 별도 대조의 양방향 성공은 '+', '.join(metrics)+'이다. [동일 음량과 ±9 dB](spatex/equal/results.json).'
        verifier=HERE/'spatex/equal/independent.json'
        if verifier.is_file():
            v=read(verifier)
            assert v['fresh_forwards']==160 and v['max_abs_si_snr_or_si_snri_error_db']<1e-8
            assert all(levels[k]==row for k,row in v['checks'].items())
            quiet=levels['corrected/all/-9']['hits'][1]+levels['corrected/all/9']['hits'][0]
            release_quiet=levels['85.pt/all/-9']['hits'][1]+levels['85.pt/all/9']['hits'][0]
            equal+=f' 16개 장면의 음량 우위를 뒤바꿔 조용한 화자를 요청한 32회에서 수정본은 {quiet}/32, 같은 입력의 공개 85.pt는 {release_quiet}/32였다. 새 출력 파형 160개의 SI-SNR·SI-SNRi를 [독립 재채점](spatex/equal/independent.json)했다.'
        delays=HERE/'spatex/equal/direct-delays.json'
        if delays.is_file():
            gap=read(delays)['strata']['pair_at_least_one']
            equal+=(f" 같은 음량이고 두 화자의 양 끝 마이크 간 직접음 지연이 1샘플 이상 벌어진 "
                    f"{gap['n']}장면에서 양방향 선택은 85.pt {gap['joint']['85.pt']}/{gap['n']}, "
                    f"수정본 {gap['joint']['corrected']}/{gap['n']}이었다. "
                    "[실제 좌표와 장면별 지연](spatex/equal/direct-delays.json).")
    objective_path=HERE/'spatex/equal/objective/result.json'
    if objective_path.exists():
        measurement=read(objective_path)
        errors=measurement['summary']['corrected/quiet/False']
        assert measurement['controls'] and sum(row['n'] for row in measurement['summary'].values())==160
        equal+=(f" ±9 dB에서 조용한 요청 화자를 놓친 {errors['n']}회 중 {errors['targetward']}회에서 "
                "공식 파형 손실의 기울기와 두 유한차분 모두 출력에 요청 화자 성분을 더하고 간섭 화자 성분을 빼는 방향을 선호했다. "
                f"실제 두 cue로 얻은 출력 중 요청 cue 출력의 손실이 더 낮았던 경우는 {errors['cue']}/{errors['n']}였다. "
                "[파형별 손실과 미분](spatex/equal/objective/result.json).")
    block_summary=HERE/'spatex/equal/block-results/summary.json'
    if block_summary.is_file():
        g=read(block_summary)['groups']
        assert g['85.pt']['joint']==14 and g['corrected']['joint']==2
        equal+=(f" 수정본의 여섯 방향 게이트 모두 입력 방향에 반응한 장면은 {g['corrected']['all_six_gates_vary']}/16개다. "
                f"복소 스펙트럼부터 독립 복원해도 두 모델의 64개 화자 선택은 모두 원래 결과와 같았다. "
                f"앞 세 블록의 방향 변경이 요청 화자 쪽으로 출력의 SI-SNR 차이를 옮긴 장면은 85.pt "
                f"{g['85.pt']['positive_early_effect']}/16, 수정본 {g['corrected']['positive_early_effect']}/16이었다. "
                "[블록별 방향·파형 검증](spatex/equal/block-results/summary.json).")
    population=HERE/'spatex/single/population.json'
    single=''
    if population.is_file():
        pop=read(population)
        epochs=pop['epochs'].values()
        single=f"단일 목표의 복원 샘플 {pop['complete']:,}/{pop['expected']:,}개 중 화자 결합 오류 {sum(e['speaker_errors'] for e in epochs)}개, 정답 파형 오류 {sum(e['source_errors'] for e in epochs)}개, 독립 FFT 활동 표지 차이 {sum(e['activity_errors'] for e in epochs)}프레임이다. 실제 렌더링된 target 방향이 요청 방향과 다른 경우는 {sum(e['rendered_target_mismatch'] for e in epochs)}개이며 정수 방향 bin까지 달라진 경우는 {sum(e['changed_target_degree_bin'] for e in epochs)}개다."
    single_check=HERE/'spatex/single/verified.json'
    if single_check.exists():
        checked_pop=read(single_check)
        assert checked_pop['verified'] and checked_pop['scenes']['scenes']==6000
        single+=f" 세 음원 중 하나 이상의 방향이 달라진 장면 {checked_pop['scenes']['repaired_scene']}개는 좌표 수정 후 검산했다. 원본 target의 최대 오차는 {checked_pop['max_original_target_error_deg']:.2f}°였다."
    rewind=''
    rewind_path=HERE/'phasecoder/rewind/result.json'
    if rewind_path.is_file():
        experiment=read(rewind_path)
        assert experiment['passed_both_50_update_controls']
        a,b=(experiment['arms'][k]['history'][-1] for k in ('fresh_dense_on_endpoint','learned_dense_on_initial'))
        rewind=(f" 48k 모델의 두 dense 층만 초기화한 대조는 학습 {a['train']['full_hits']}/32, "
                f"독립 화자 {a['dev']['full_hits']}/24였다. 반대 교환은 각각 {b['train']['full_hits']}/32, "
                f"{b['dev']['full_hits']}/24였다. [동일 600-update 대조](phasecoder/rewind/result.json).")
    component_path=HERE/'phasecoder/replay/components/endpoint.json'
    if component_path.is_file():
        z=read(component_path)
        assert z['target']==23 and z['n']==32 and z['changed']==32
        bias=z['groups']['azimuth_bias']['reverted']['all']
        reset=z['groups']['azimuth_kernel']['reverted']['all']
        hits=z['within_10_degrees']['azimuth_kernel_reverted']
        rewind+=(f" 48k 방위 head의 bias만 초기값으로 되돌려도 {bias}/32개가 +50°였다. "
                 f"kernel만 되돌리면 +50°는 {reset}/32개가 되었지만 Acc@10은 {hits}/32였다. "
                 "[32개 입력의 구성요소별 교체와 원래 logits 대조](phasecoder/replay/components/endpoint.json).")
    cohort_cert=HERE/'phasecoder/readout/cohorts-result.json'
    if cohort_cert.is_file():
        cohort=read(cohort_cert)['results']['pooled']
        assert cohort['n']==1024 and cohort['first_certified']=='resid2'
        gap=cohort['cuts']['resid2']['minimum']
        rewind+=(f" 기존 두 평가군의 1,024개 GPU 예측을 CPU에서도 모두 확인했다. 두 번째 인코더 블록의 "
                 f"마지막 잔차합에서 각 성분의 관측 최솟값과 최댓값 사이를 독립적으로 조합해도, "
                 f"저장 가중치의 실수 연산으로 계산한 +50°의 보수적 logit 하한은 모든 경쟁 class 대비 {gap:.6f}이다. "
                 "[단계별 범위 검산](phasecoder/readout/cohorts-result.json).")
    cp=ART/'outputs/phasecoder-llm-20261202/gemma-runs'
    cursors=list(cp.glob('*/g3-cpu-shared-kv-five-updates/train/committed-cursor.json'))
    assert len(cursors)<=1
    gsteps=read(cursors[0])['state']['global_step'] if cursors else 0
    training_time=''
    if cursors and gsteps:
        cursor=read(cursors[0])
        log=(cursors[0].parent/'train.jsonl').read_bytes()[:cursor['log_end']]
        updates=[json.loads(line) for line in log.splitlines()]
        assert len(updates)==gsteps and all(r['step']==i+1 and len(r['examples'])==8 for i,r in enumerate(updates))
        wall=sum(r['sec'] for r in updates)
        training_time=f"실제 {gsteps*8}예제의 CPU BF16 연산은 누적 {wall/60:.1f}분, 시간당 {gsteps*8*3600/wall:.1f}예제였다."
        if gsteps==5:
            plan=read(HERE/'gemma/g3-plan.json')['stages']
            hours=sum(r['sec']*plan[r['stage']-1]['paper_steps'] for r in updates)/3600
            training_time+=f" 업데이트당 8예제와 같은 CPU를 가정해 각 단계 실측 1회를 논문 단계 수로 외삽하면 {hours:,.0f}시간이다. 논문 배치 크기를 적용한 비용과 RTX 5080 실측은 미확정이다."
    fixed_g2=HERE/'gemma/kv/g2.json'
    g2_status='수정본 전체 G2 재검증 대기'
    if fixed_g2.is_file():
        g2=read(fixed_g2)
        assert g2['status']=='PASS' and g2['frozen_with_grad']==0 and len(g2['donors'])==15
        verified=g2['corrected_uncached_vs_native_cached']
        g2_status=(f"수정본 [전체 G2](gemma/kv/g2.json) 통과, loss {g2['loss']:.6f}. "
                   f"원본 캐시 경로와 정답 {g2['answer_tokens']}개 위치의 전체 어휘 logit 최대 차이 "
                   f"{verified['max']:.4g}, 최상위 토큰 일치 {verified['greedy_equal']}/{g2['answer_tokens']}")
    trial_verdict=HERE/'gemma/g3-verdict.json'
    g3_result=read(trial_verdict)['status'] if trial_verdict.is_file() else '공간 기능 대조 전'
    if trial_verdict.exists():
        functional=read(trial_verdict)['cases']
        scores=read(HERE/'gemma/g3-scores.json')
        responses=list((HERE/'gemma/g3-predictions').glob('*.json'))
        assert len(responses)==50 and len(scores)==7
        passed=sum(r['expected_change']['strictly_prefers_own_on_both'] for rows in functional.values() for r in rows)
        g3_result+=(f". 실제 응답 50개, scorer 공통 항목 {sum(r['verified_common_fields'] for r in scores.values())}개 일치. "
                    f"회전 또는 화자 질의 변경 양쪽이 각자의 정답을 선호한 사례 {passed}/8개. "
                    "[T1–T4 쌍별 근거](gemma/g3-verdict.json)")
    else:
        predictions={p.name for p in (HERE/'gemma/g3-predictions').glob('*.json')}
        pointer=HERE/'gemma/ram-panel.path'
        if pointer.is_file():
            stage=Path(pointer.read_text().strip())
            assert stage.parent==Path('/dev/shm')
            predictions.update(p.name for p in (stage/'view/g3-predictions').glob('*.json'))
        g3_result=f'공간 대조 {len(predictions)}/50개 응답 저장, 판정 대기'
    token_check=HERE/'gemma/first-token.json'
    if token_check.is_file():
        t=read(token_check)
        assert len(t['cases'])==8 and t['free_generation_verdict_sha256']==hashlib.sha256(trial_verdict.read_bytes()).hexdigest()
        g3_result+=(f". 동일 여덟 사례에서 정답의 공통 접두 뒤 첫 분기 토큰을 양 조건 모두 맞게 선호한 경우는 "
                    f"{t['correct_under_both']}/8, 공간 입력을 0으로 만들면 {t['zero_correct_under_both']}/8이다. "
                    "[실제 logit과 교차 정답](gemma/first-token.json)")
    panel=HERE/'gemma/encoder-panel/measured.json'
    if panel.is_file():
        rows=read(panel)['rows']
        heldout=[s for row in rows if row['split']=='test' for s in row['source']]
        members=[s for s in heldout if 'both_majority' in s]
        hits=sum(s['both_majority'] for s in members)
        g3_result+=(f" 같은 공간 토큰의 공개 6M 방향 헤드는 T1–T3의 화자 {len(members)}명 중 {hits}명에서 "
                    "원래 좌표와 회전 좌표 모두 단독 발화 구간의 과반을 10° 이내로 판별했다. "
                    "[화자·프레임별 6M 헤드와 Gemma 입력 해시](gemma/encoder-panel/measured.json).")
    proj_check=HERE/'gemma/encoder-panel/projector-result.json'
    if proj_check.exists():
        z=read(proj_check)
        g3_result+=(f" 별도 선택한 {z['n']}개 토큰의 BF16 투영값에서 동결 6M 방위 class를 "
                    f"{z['bf16_hits']}/{z['n']}개 복원했다. [투영 후 판독](gemma/encoder-panel/projector-result.json).")
    t2_control=HERE/'gemma/t2-learning/upstream.json'
    if t2_control.exists():
        z=read(t2_control)
        g3_result+=(f" T2 축소 학습용 녹음의 180° 쌍 대조에서 6M의 양방향 전후 부호가 "
                    f"train {z['majorities']['train']}/4, val {z['majorities']['val']}/4쌍에서 과반 일치했다. "
                    "[사전 등록한 동일 음원 대조](gemma/t2-learning/registration.md).")
    mini=HERE/'gemma/t2-learning/result.json'
    if mini.exists():
        z=read(mini)
        g3_result+=(f" 실제 E4B의 T2 별도 8회 업데이트 후 양쪽 정답의 첫 토큰과 순위가 모두 일치한 쌍은 "
                    f"train {z['endpoint']['train']['correct']}/4, val {z['endpoint']['val']['correct']}/4다. "
                    "[실제 E4B 결과](gemma/t2-learning/result.json) · [독립 재채점](gemma/t2-learning/endpoint-rescore.json).")
    else:
        working=ART/'outputs/phasecoder-llm-20261202/gemma-runs/t2-physical-20261203'
        baseline=working/'parent-answers.json'
        if baseline.exists():
            g3_result+=(f" 짝지은 T2의 시작점에서 양쪽 정답을 맞힌 학습 쌍은 {read(baseline)['correct']}/4였고 "
                        f"추가 8회 중 저장된 Adam 업데이트는 {len(list(working.glob('update-*.json')))}/8이다.")
    paper_gain=HERE/'gemma/t2-learning/level/result.json'
    if paper_gain.exists():
        z=read(paper_gain)
        g3_result+=(f" 같은 T2 검증 4쌍의 채널 평균에 논문 평가의 +10 dB를 적용하면 양방향 성공은 "
                    f"{z['corrected_gain']}/4다. [고정 가중치 재채점](gemma/t2-learning/level/result.json).")
    bindings=HERE/'acceptance/pass-bindings.json'
    pass_proof=''
    if bindings.exists():
        saved=read(bindings)
        assert len(saved['conditions'])==35 and all(len(v['sides'])==2 for v in saved['conditions'].values())
        n=sum(s['n'] for v in saved['conditions'].values() for s in v['sides'])
        pass_proof=(f" 기존 Strict 35조건의 70개 실행에서 예측 {n:,}건의 실제 바이트·명단과 가중치, "
                    "데이터셋 증빙, 등록 공차, 재채점 기록을 연결해 확인했다. [조건별 해시와 재채점](acceptance/pass-bindings.json).")
    held_path=HERE/'resources/paused-by-capture-guard.json'
    held=read(held_path) if held_path.is_file() else {}
    pressure=(f" 녹음 볼륨 42.0 GB 보호선 아래로 내려가 {len(held)}개 baseline 서비스가 일시 정지 상태다. "
              "공간이 회복되면 정지한 동일 실행을 자동 재개한다." if held else '')
    transfer_info=""
    public_wavs=HERE/'resources/rsl-public-wavs-transfer.json'
    if public_wavs.is_file():
        moved=read(public_wavs)
        transfer_info=(f" 공개 Dixtral 가중치 2개·RSL2019 배포 아카이브 27,803,472,525바이트는 녹음 볼륨에서, "
                       f"공개 RSL2019 WAV {len(moved['files'])}개 {moved['bytes']:,}바이트는 메모리 파일시스템에서 별도 NTFS 볼륨으로 이전했다. "
                       "[가중치](resources/public-weight-transfer.json) · [아카이브](resources/rsl-archive-transfer.json) · [WAV 해시와 원래 경로](resources/rsl-public-wavs-transfer.json).")
    boot_note=''
    boot_file=HERE/'resources/boot-20261204.json'
    if boot_file.is_file():
        boot=read(boot_file)
        cause=('EFI pstore 21개 조각이 시스템 전체 OOM에 따른 kernel panic을 기록했다.'
               if boot.get('pstore_verification') else '종료 원인은 미확정이다.')
        boot_note=(f"12월 4일 00:24에 재부팅됐다. {cause} {boot['at'][11:16]} KST 검증에서 "
                   f"DiCoW B 32개 배치를 복원하고 {boot['restored_counts'].get('raw',0)}개를 새로 계산했다. "
                   "36 GiB의 시작 여유, 24 GiB 조기 중단, 작업 cgroup 9/12 GiB(high/max), swap 0을 적용했다. "
                   "재부팅 직후 재가동한 무거운 작업은 DiCoW B 하나다. 이때 공개 자산 NTFS 볼륨은 로컬 인증 대기였다. "
                   "[재부팅·메모리·복구 실측](resources/boot-20261204.json).")
    crop_dir=HERE/'community/crops'
    if (crop_dir/'result.json').is_file():
        crop=read(crop_dir/'result.json')
        bad=sum(len(ids) for ids in crop['whole_file_mismatches'].values())
        crop_text=(f" 8월 코드와 4.0.0의 내장 오디오 리더로 {crop['meetings']}개 원본 전체와 {crop['windows']:,}개 임베딩 입력 구간을 PCM16과 대조했다. "
                   f"전체 파일 불일치 {bad}건, 구간 불일치 {crop['divergent_windows']}건이다. [오디오 리더 전수 검산](community/crops/result.json).")
    else:
        crop_text=f" 두 버전의 임베딩 입력 전수 검산은 {len(list((crop_dir/'meetings').glob('*.json')))}/490개를 저장했다."
    locked=read(ROOT/'evidence/inputs/directive-protected-20261202.json')['sha256']
    assert len(locked)==100
    checked={}
    for name,expected in locked.items():
        with (ROOT/name).open('rb') as f:
            checked[name]=hashlib.file_digest(f,'sha256').hexdigest()
    assert checked==locked
    (HERE/'acceptance/protected.json').write_text(json.dumps(dict(at=now.isoformat(),matches=len(checked),sha256=checked),indent=1)+'\n')
    r=f"""# 8개 baseline의 실제 실행 결과

기준은 2026-12-03 10:53 KST, 확인 시각은 {now.strftime('%Y-%m-%d %H:%M KST')}다. 등록 조건은 126개다. [126개 조건별 판정·등록 공차·체크포인트·재개 명령](conditions.csv), [24개 Gemma SFT 목표 및 24개 untuned 대조](gemma/table3-current.csv).

{boot_note}

| 판정 또는 실행 | 10:53 | 현재 |
|---|---:|---:|
| 대표 공개 구성 추론 / 필수 구성요소 구현 완료 | 8/8 · 6/8 | 8/8 · 6/8 |
| 승인 범위 Strict READY / 논문 전체 Strict | 4/8 · 0/8 | 4/8 · 0/8 |
| 전체 Strict PASS / 승인 범위 PASS | 35/126 · 27/35 | 35/126 · 27/35 |
| 사후 등록 제외 전체 / 승인 범위 PASS | 29/126 · 21/35 | 29/126 · 21/35 |
| 새 A/B 조건 수치 일치 / 새 Strict 승격 | 기준 시각 | {new_matches} · 0 |
| 로컬 실행 경로 / 1개 이상 전체 평가 측정 근거 | 88/126 · 86/88 | {measurable}/126 · {measured_conditions}/{measurable} |
| Acceptance / 승인 범위 실패 | 256/266 · 0 | {test['passed']}/{test['total']} · {len(test['failures_approved_scope']) if isinstance(test['failures_approved_scope'],list) else test['failures_approved_scope']} |
| 보호 파일 SHA-256 | 100개 | {len(checked)}/100 |

**DiCoW.** NOTSOFAR-1은 전사·독립 채점을 마친 arm {complete}/4, 판정 완료 조건 {adjudicated}/2.{paired_verdict} {' · '.join(arms)}. 각 arm의 평가 단위는 160개 녹음이다. DiariZen A/B의 [전사 입력 마스크](dicow/nsf-mask-equivalence.json)는 압축을 풀면 바이트가 동일하며, 777개 화자 트랙의 32,036개 구간 모두 각 설치의 원본 RTTM과 일치했다. {stream_coverage} Libri3Mix both는 Oracle 45,651/164,797단어(27.701354%), DiariZen 63,585/164,797단어(38.583833%)이며 양 설치에 각 3,000개다. 독립 시간제약 편집거리 재계산과 화자 소속 대조를 마쳤다. 사용자가 승인 범위를 유지해 두 조건은 별도 수치 일치로 확정했다. [판정 근거](dicow/adjudication.md) · [녹음별 화자 검사](dicow/speakers).

**SPATEX.** 저자가 제공한 7개 세트의 LFS 해시·3,500개 장면·10,500개 WAV를 검증했다. Variable-array는 사전 등록 19/19, 확장 사후 검증 30/31셀이다. 9–10채널 dITD는 7.35417 µs 대 논문 6.89 µs. {ditd} Fixed-4의 단일 목표와 기존 paired 비교 checkpoint가 있고, 활동 정답 수정 CPU 대조는 같은 2,840-step 초기점에서 {steps}/12 업데이트, {spatex}. {native_text} 기존 Gate 3 방향 전환 2/16(기준 ≥12/16), 자연 음량 quiet-target 4/16, 강제 음량차 0/24, 85.pt 21/24. Gate 4와 125,000-step 본학습 미진입. 과거 축소 별도 학습 750 step은 본학습 진척에 가산하지 않는다.{equal} {single} [단일 목표 샘플](spatex/single/population.json) · [6,000개 장면 독립 검산](spatex/single/verified.json) · [공식 자산](spatex/author-release.json) · [새 holdout 사전 기준 판정](spatex/cpu-transfer.json) · [각 화자 SI-SNR·활동·방향 대조](spatex/cpu-comparison.json) · [수정본 CPU 스텝](spatex/corrected/updates.json) · [단일 목표 trainer 회귀 검사](acceptance/spatex-geometry.log) · [공식 CUDA 대기열](../spatex-full-pair-training/direction/corrected/status.json).

**PhaseCoder 1.5M.** 48,000-step 원본은 원형 회전·임의 배열에서 MAE 85.71°, Acc@10 7.62%. 다른 입력의 raw logit은 변화하지만 최상위는 class 23(+50°)로 고정됐고, 첫 dense 층의 ReLU에서 활성 유닛은 2/256개였다. 동일 입력을 독립 지연 추정기가 32/32개 복원했다. 상대 위상을 쓴 별도 진단에서 네 학습 배열의 새 음성 384/384를 맞혔으나 새 배열은 각 384개에서 원형 MAE 58.93°·Acc@10 9.90%, 임의 배열 62.08°·38.28%였다. 첫 블록에서 첫 잔차합의 방향 간 RMS 1.996이 LayerNorm 후 0.094가 됐다. 두 번째 블록의 대응 값은 0.03635와 0.00114였다. 두 방향 600-step 진단에서 논문 warmup 2,000을 적용한 모델은 동일 조건의 학습 24/32·다른 화자 12/24를 맞혔다. 기존 200-step warmup은 32/32·13/24였다. [동일 샘플·optimizer 대조](phasecoder/warmup/result.json). 공식 경로 붕괴 미해결. 이전 축소 학습 기록은 103,433 step이다.{rewind} Gate 4·5와 약 700,000-step 본학습 미진입. 32입력 진단 중 −125°·+55°의 8개 정답에 반올림 동점 차이가 있어 실제 trainer의 격자 규칙으로 gradient를 다시 구했다. +50° bias의 이 배치 gradient는 −0.0960이며 저장된 32개 예측은 동일하다. [정답·gradient 독립 검산](phasecoder/gradient-targets.json) · [블록 내부 검증](phasecoder/attention.json) · [텐서·독립 대조](phasecoder/independent.json) · [원형](phasecoder/unseen/circle.json) · [임의 배열](phasecoder/unseen/arbitrary.json) · [이전 학습의 최초 붕괴 검증](phasecoder/replay/registration.md).

**PhaseCoder Gemma.** 공식 3n-E4B-it 리비전 c1221e9c에 인증 성공, 4개 가중치 SHA-256 일치. 실제 7,849,978,192개 파라미터와 음향·공간 경로로 G1을 통과했다. 첫 버전의 실제 backward와 축소 학습 40예제·5회 업데이트에서 마지막 15개 층의 학습 경로에 잘못된 KV 연결이 확인됐다. 체크포인트의 해당 층 K/V 30개는 모두 0이며, 생성에서는 18·19번 층의 값을 재사용한다. 격리 수정본의 두 실제 attention 대조에서 출력과 gradient가 캐시 기준과 일치했다. {g2_status}. 올바른 KV 연결로 수행한 축소 학습은 {gsteps}/5 업데이트다. {training_time} G3 판정은 {g3_result.rstrip('.')}. G4 논문 SFT 미진입, G5 공식 0/24셀. [실제 가중치](gemma/weights.json) · [G1](gemma/g1.json) · [이전 실행의 gradient](gemma/g2.json) · [이전 다섯 업데이트](gemma/g3-verified-updates.json) · [15개 층 전수 검사](gemma/kv/inventory.json) · [출력과 역전파 회귀 검사](gemma/kv/layers.json) · [실제 optimizer의 층별 업데이트](gemma/kv/optimizer-paths.json) · [독립 Transformers 5.18 전 층 대조](gemma/kv/verify-15.json) · [RMSNorm 연산 일치 대조](gemma/kv/verify-matched-norm-15.json) · [공식 구현과 수정본 재검증](gemma/kv/registration.md) · [G3 공간 대조](gemma/g3-registration.md).

**나머지 모델.** Nemotron의 24GB 이상 원본 CUDA 전체 행렬 0/24, TS3003c 원본·패치 CPU FP32에서 DER 8.710604%, 화자 4/4. AMI SDM 0.32초의 두 CUDA 설치는 기존 3,000초 feature budget에서 16/16개 회의의 첫 posterior 프레임부터 달랐다. 10/16개는 화자 캐시 압축 결과가 반영되기 전 발화 결정도 달랐다. TS3003c의 첫 발화 결정 차이는 7.59초다. 화자 수가 어긋난 7조건의 두 설치에서 1,680개 녹음·설치 관측을 검산했다. 과다 집계 412개 관측 중 최적 대응에서 남은 슬롯이 참조 무음에서만 활동한 경우는 1개였다. 과소 집계 9개에서는 각각 같은 예측 슬롯이 서로 다른 화자의 단독 발화에 대응한 시간이 있었다. [녹음별 슬롯과 참조 발화 대응](nemotron/slot-summary.json). [16회의 최초 차이](nemotron/sdm-first.json). LS-EEND의 AMI eval 16개·dev 18개 회의별 A/B 독립 집계가 일치했고 DER은 20.992594%/21.451234%(논문 20.76%/20.97%)다. {dar_note} Community-1 MSDWild는 발화시간 가중 23.41619%, 녹음 동일 가중 28.41063%, 논문 22.8%. 2024년 calibration 자료의 epoch 109 모델과 490개 녹음 각각의 중앙 5초를 비교해 490/490개의 posterior 평균 절대차가 0.0001 미만이었다. 시간 반전 대조는 0/490개였다. 19,997,836개 참조 화자 표지가 정확히 일치했고 UEM은 176/490개가 정확히 일치했다. 과거 UEM을 사용한 기존 재채점은 23.3310%.{crop_text} Dixtral 표식 처리 변경 후 AMI 오류 17,692개, NSF 60,527개. 6M의 Table 1은 저자의 녹음 명단·발화 프레임 선택 규칙 미확보. [Nemotron](../nemo-phase-followup/section6/README.md) · [LS-EEND](lseend/meetings.csv) · [DiariZen](../diarizen-v2-followup/full-meeting/per-record.tsv) · [MSDWild 490건 비교](community/msdwild-2024.json) · [Dixtral](../dixtral-meeting-followup/insertion-attribution/REPORT.md).

**Acceptance 및 실행 자원.** 남은 10건은 모두 기존 승인 범위 밖이다. RAMC reference provenance 6건, Community-1의 RAMC·MSDWild 기존 DER 재채점 4건이다. 음성 대조 73/73과 SPATEX·PhaseCoder 학습 경로의 회귀 검사 4건 통과. 한 호스트의 독립 소프트웨어 설치 A/B다.{transfer_info}{pass_proof} 현재 볼륨 여유 {shutil.disk_usage(ROOT).free/2**30:.1f} GiB.{pressure} RECOVER-16 12월 4일 01:00 N03에는 31.0 GB가 필요하고 baseline의 추가 안전 여유는 11.0 GB다. S01–S09 Jieli 출력 장치는 현장에서 연결해야 한다. [실패별 원인·조치](acceptance/failures.csv) · [보호 파일 검산](acceptance/protected.json) · [외부 자산과 재개](RESUME.md).
"""
    tmp=HERE/'STATUS.pending'
    tmp.write_text(r)
    tmp.replace(HERE/'STATUS.md')

if __name__=='__main__':
    sys.path.insert(0,str(HERE/'dicow'))
    import nsf_decision
    with (HERE/'publication.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        nsf_decision.refresh()
        sys.path.insert(0,str(HERE/'spatex'))
        from holdout_readback import observe
        observe()
        refresh.main()
        latest_table()
        status()
