"""Render the end-of-window report from actual measured results."""
from pathlib import Path
from datetime import datetime
import json
import sys
import time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import account as a

def fmt(x,n=2):return '미측정' if x is None else f'{x:,.{n}f}'
def short(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def render(data):
    o=[]
    add=o.append
    add('# 8개 baseline 후속 재현 결과')
    latest=max((i['end'] for worker in data['resources'].values() for i in worker['intervals']),default=None)
    end_text=datetime.fromtimestamp(latest).astimezone().isoformat(timespec='seconds') if latest else '측정 없음'
    add(f'2026-12-06 16:15:11 ~ 2026-12-07 04:15:11 KST. 신규 진입 마감은 04:05:11 KST였다. 관측된 마지막 worker 종료 시각은 {end_text}다. A/B는 같은 물리 호스트의 두 소프트웨어 설치다.')
    closed=a.get(D/'closed.json',{})
    if closed.get('existing_c1_finish'):
        add(f"04:05:11 이후 새 회의·모델 진입을 닫았다. 이미 실행 중이던 DiariZen 비교 설치의 마지막 embedding·RTTM·DER 저장에 최대 4분을 사용했다. 해당 회의의 A/B stage 영수증 저장 {closed['stage_receipt']}.")
    add('핵심 세 경로의 실제 optimizer 학습은 472.1분이었다. SPATEX는 세 경로 모두 개발에서 큰 화자에 치우쳤다. PhaseCoder 1.5M은 같은 독립 배열 512개에서 좌표계 진단 Acc@10이 23.63%까지 올라갔지만 새 방에서는 5.70%였다. Gemma는 개발 T1의 네 방향 대조쌍 모두에서 공간 입력에 맞게 답을 바꿨고, 두 화자의 위치 필드를 모두 정확하게 생성한 답은 0/8이었다. 신규 정식 Gate 및 등록 benchmark 완료는 각각 0건이다.')
    add('## SPATEX fixed-4')
    table=['|경로|기본 계획 신규 update|기본 최종 Adam|단계별 update|별도 발화 / 배치 진단 update|독립 방향·quiet|','|---|---:|---:|---|---|---|']
    for arm,stages in data['spatex']['arms'].items():
        h=next((s['holdout'] for s in stages.values() if s['holdout']),None)
        last=max([2968,*[s['global_step'] for s in stages.values()]])
        summary=', '.join(f"{k} {s['stage_updates']}" for k,s in stages.items())
        held=f"{h['joint']}/{h['n']}, {h['quiet']}/{h['quiet_n']}" if h else '선택 시점 미도달'
        var=data['diversity'].get(arm,{}).get('updates',0)
        swapped=data['diversity'].get('bearing-swap/'+arm,{}).get('updates',0)
        table.append(f"|{arm}|{last-2968}|{last}|{summary}|{var} / {swapped}|{held}|")
    add('\n'.join(table))
    table=['|경로·단계·step|조건|enrollment|방향 전환|대상 SI-SNRi dB|올바른 목표 선택|quiet 선택|최대 에너지 선택|loss|','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for key,r in sorted(data['spatex']['dev'].items()):
        panel_name=key[:-5]+('' if r['complete'] else f" (부분 {r['saved_rows']}/90)")
        for cond,arms in r['conditions'].items():
            for name,v in arms.items():
                table.append(f"|{panel_name}|{cond}|{name}|{v['joint']}/{v['n']}|{fmt(v['target_si_snri'])}|{v['selected']}/{v['outputs']}|{v['quiet_correct']}/{v['quiet_count']}|{v['loudest_selected']}/{v['unequal_outputs']}|{fmt(v['loss'],4)}|")
    if len(table)>2:add('\n'.join(table))
    for key,panel in sorted(data['spatex']['dev'].items()):
        if '/four/' not in key:continue
        cols=('train_equal','A_same_speakers_new_speech','B_swapped_bearings','E_replaced_speaker_at_fixed_bearing')
        if all(k in panel['conditions'] for k in cols):
            values=[panel['conditions'][k]['same_enrollment'] for k in cols]
            add(f"{key.split('/')[0]} Adam 3,096, enrollment 고정. 원 훈련 장면 / 같은 화자의 새 발화 / 같은 방에서 물리적 방위 교체 / 동일 방위의 화자 교체에서 양방향 목표 선택 "+' · '.join(f"{v['joint']}/{v['n']}" for v in values)+'. 방위와 화자 교체 대조의 분모는 각각 한 장면이다.')
    for arm,stages in data['spatex']['arms'].items():
        for stage,c in stages.items():
            for step,trial in c['evals'].items():
                results={k:v for k,v in trial.items() if isinstance(v,dict)}
                add(f"{arm} / {stage} / {step}. " + ' · '.join(f"{k} 방향 {v['joint']}/{v['n']}, quiet {v['quiet']}/{v['quiet_n']}, SI-SNRi {fmt(v['target_si_snri'])} dB" for k,v in results.items()))
                if stage=='levels' and 'validation' in results:
                    tr,dev=(results[k]['gain_reversal'] for k in ('rows','validation'))
                    add(f"같은 장면에서 음량 우위를 뒤집은 뒤 두 방향 요청이 모두 큰 화자를 따르는 패턴은 {arm} step {step}에서 훈련 {tr['loudest_for_both_cues_and_gains']}/{tr['scenes']}장면, 개발 {dev['loudest_for_both_cues_and_gains']}/{dev['scenes']}장면이었다. 두 음량 모두에서 양방향 추출에 성공한 개발 장면은 {dev['correct_for_both_cues_and_gains']}개였다.")
    for arm,v in data['diversity'].items():
        add(f"{arm} 단일 요인 진단. Adam {v['adam']}, 신규 {v['updates']}, 마지막 훈련 loss {fmt(v.get('loss'),4)}. " + ' · '.join(
            f"{k} 전체 방향 {r['joint']}/{r['n']}, 동음량 방향 {r['equal_joint']}/{r['equal_n']}, quiet {r['quiet']}/{r['quiet_n']}, 최대 음량 선택 {r['loudest']}/{r['directions']}, SI-SNRi {fmt(r['si_snri'])} dB, 개발 loss {fmt(r.get('dev_loss'),4)}" for k,r in v['evaluations'].items()))
        for label,trial in v['evaluations'].items():
            q=trial['gain_reversal']
            add(f"개발 {arm}/{label}. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 {q['loudest_for_both_cues_and_gains']}/{q['scenes']}개였다.")
        for path in Path(v['folder']).glob('*-train-placements.json'):
            report=a.get(path)
            results=[f"{name} {sum(x['joint'] for x in rows)}/{len(rows)}" for name,rows in report['rows'].items()]
            add(f"{arm}/{path.stem}. 같은 화자·음량·발화·방의 훈련 장면에서 방위 배치별 양방향 추출 "+', '.join(results)+'.')
    shifts=a.get(D/'spx-cue-margins.json',{}).get('results',{})
    for key,row in shifts.items():
        if key.endswith('/fixed-placement-dev'):
            add(f"{key} 개발에서 SI-SNR(A) − SI-SNR(B)가 방향 요청에 맞게 움직인 장면은 −9/0/+9 dB 순서로 "+' / '.join(f"{row[l]['toward_target']}/{row[l]['n']}" for l in ('-9','0','9'))+'였다. 해당 cue 효과 중앙값 '+ ' / '.join(fmt(row[l]['median_signed_cue_shift_db']) for l in ('-9','0','9'))+f" dB, 두 방향 요청의 평균으로 측정한 음량 반전 효과 절댓값 중앙값 {fmt(row['level_effect']['median_abs_18db_gain_reversal_effect_db'])} dB. [같은 파형·enrollment 대조](spx-cue-margins.json)")
    rooms=[a.get(p) for p in (D/'diverse/single').glob('room-*.json')]
    if rooms:
        error=max(err for room in rooms for err in room['absolute_error'])
        add(f"발화 교체 대조 {len(rooms)}개 방에서 요청 방위와 실제 배치 방위의 최대 차이는 {error:.2g}°였다.")
    placement=a.get(D/'spx-dev-placement.json')
    if placement:
        errors=[e for row in placement['rows'] for e in row['error'][:2]]
        add(f"개발 16개 장면의 첫 두 화자에 대해 native renderer가 실제 배치한 위치와 목표 방위를 비교했다. 최대 오차 {fmt(max(errors),5)}°, 0.01°를 넘은 화자 {sum(e>.01 for e in errors)}/{len(errors)}명. [배치된 좌표](spx-dev-placement.json)")
    native=a.get(a.M.parent/'native-cuda/gate3-admission.json',{})
    add('Gate 3 직전 등록 결과 7/16, 기준 12/16. 이번 native 판정은 '+native.get('decision','미도달')+'이다. 학습 완료 97.pt는 미확보다. 공개 85.pt는 fixed-4에 사용하지 않았다.')
    add('## PhaseCoder 1.5M')
    add('정상 연속 회전 Adam 98,656의 모델·optimizer에서 시작하며, 복원한 두 sampler의 후속 상태는 기존 Adam 122,656의 보존 상태와 일치했다. 첫 번째 optimizer·배열 대조의 effective batch는 128, 공식 global batch는 512다. 별도 batch-512 훈련 결과는 아래에 표시했다.')
    table=['|분기|신규 update|훈련 표본 노출|최초 단일 클래스 batch|동일 unseen-array MAE °|Acc@10 %|','|---|---:|---:|---|---:|---:|']
    for arm,v in data['phase']['branches'].items():
        e=(v['endpoint'] or {}).get('unseen',{});c=v['first_constant']
        table.append(f"|{arm}|{v['updates']}|{v['samples']:,}|{str(c['update'])+' / class '+str(c['cls']) if c else '관측 없음'}|{fmt(e.get('mae'))}|{fmt(e.get('acc10'))}|")
    add('\n'.join(table))
    for arm,v in data['phase']['branches'].items():
        e=v['endpoint']
        if e and 'shape_development_parent' in e:
            add(f"{arm} 동종 geometry 개발 Acc@10 {fmt(e['shape_development_parent']['acc10'])} → {fmt(e['shape_development_endpoint']['acc10'])}%, MAE {fmt(e['shape_development_parent']['mae'])} → {fmt(e['shape_development_endpoint']['mae'])}°.")
    probes=['|Adam 조건|update|최다 클래스 비율|정답 logit|최다 클래스 logit|방위 gradient L2|1차 moment L2|2차 moment L2|방위 가중치 변화 L2|loss|좌표 교란 logit 평균 절대차|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,v in data['phase']['branches'].items():
        for r in v['optimizer_probes']:
            probes.append('|'+arm+'|'+str(r['i'])+'|'+'|'.join(fmt(x,5) for x in (r['concentration'],r['correct'],r['dominant'],*r['az_grad_mu_nu_update_l2'],r['loss'],r['geom_logit_delta']))+'|')
    if len(probes)>2:add('\n'.join(probes))
    planar=a.get(D/'phase/geometry-planar-initial.json')
    if planar:
        add(f"평면 배열 개발 대조 {planar['n']}개에서 정답 거리와 무잡음 채널 간 도달 시간으로 계산한 방위 MAE는 {fmt(planar['ideal_range_known_tdoa_oracle_mae'])}°, Acc@10은 {fmt(planar['ideal_range_known_tdoa_acc10'])}%였다. 해당 합성 조건의 단일 클래스 출력을 물리적 방위 모호성만으로 설명하기 어렵다.")
    deform=data['phase']['geometry_curriculum']
    if deform['cursor']:
        c=deform['cursor']
        add(f"Spacing endpoint 후속 geometry curriculum {c['updates']} update, Adam {c['adam_step']}, checkpoint audit/final-20261206/phase/geometry-curriculum/{c['file']}.")
        for stage,e in deform['stages'].items():
            add(f"{stage}. 개발 동종 배열 MAE {fmt(e['domain_dev']['mae'])}°, Acc@10 {fmt(e['domain_dev']['acc10'])}%. 원래 임의 3D 배열 개발 MAE {fmt(e['raw_dev']['mae'])}°, Acc@10 {fmt(e['raw_dev']['acc10'])}%.")
    if 'channel_order' in deform['stages']:
        u=deform['stages']['channel_order']['unseen']
        add(f"동일 독립 임의 배열 {u['n']}개에서 MAE 85.10° → {fmt(u['mae'])}°, Acc@10 5.27% → {fmt(u['acc10'])}%, 좌표 permutation 시 출력 클래스 변화 {u['geometry_changed_argmax']}/{u['n']}. 이 비교는 합성 임의 배열이며 RSL dev의 논문 조건은 별도다.")
    add('동일 임의 3D 스트림에서 기존 Adam과 논문 LR 대조 모두 단일 클래스에 수렴했다. Moment만 지우면 붕괴가 더 빨랐다. 고정 topology의 회전·간격·작은 위치 변화에서 유지되던 방향 분별력이 연속 임의 평면 배열에서 먼저 무너졌다. 독립적으로 마이크 반경, 평면각, 높이, 채널 순서를 도입한 curriculum에서는 임의 3D 개발 성능도 개선됐다.')
    matched=data['phase']['matched_exposure']['comparison']
    if matched:
        u=matched['unseen']
        add(f"기존 붕괴 분기와 같은 Adam {matched['final_adam']:,}, 전환 후 {matched['updates_since_continuous']:,} update 및 {matched['cumulative_comparison_exposure']:,} 표본 노출에서 독립 MAE {fmt(u['mae'])}°, Acc@10 {fmt(u['acc10'])}%, geometry 순서 변경에 반응한 예측 {u['geometry_changed_argmax']}/{u['n']}. [동일 예산 endpoint](phase/matched-transfer-24k/comparison.json)")
    for role,filename in [('정상 Adam 98,656','geometry-carry-initial.json'),('붕괴 Adam 122,656','collapsed-geometry.json'),('공개 6M','6m-control.json')]:
        record=a.get(D/'phase'/filename)
        if record and 'results' in record:
            r=record['results']['coordinates_only']
            add(f"{role} 좌표만 순서 변경. Encoder CLS 평균 절대 차이 {fmt(r['encoder_cls_mae'],6)}, raw logit 차이 {fmt(r['logit_mae'],6)}, argmax 변화 {r['changed_argmax']}/128. [입력·표현·logit 대조](phase/{filename})")
    for arm,v in data['phase']['gate4'].items():
        c=v['cursor'];h=c['history'][-1] if c['history'] else {}
        dec=v['decision']
        add(f"등록 Gate 4 {arm}. 신규 {c['updates']:,}/6,000 update, {c['exposures']:,} 표본 노출, Adam {c['adam']:,}. 마지막 평가 step {h.get('step')}, 개발 Acc@10 {fmt(h.get('acc10'))}%, 클래스 수 {h.get('classes_predicted')}, 최다 클래스 비율 {fmt(h.get('top_class_share'),4)}, 좌표 교란 Acc@10 {fmt(h.get('permuted_coordinates',{}).get('acc10'))}%. 판정 "+(f"{'PASS' if dec['passed'] else 'FAIL'} {short(dec['criteria'])}" if dec else '평가 진행 중')+f". 보존 상태 {v['checkpoint']}.")
        trace=[(r['step'],r['direct_four']['acc10'],r['per_C']['4']['acc10']) for r in c['history'] if 'direct_four' in r]
        if trace:add('같은 4채널 개발 발화의 직접음 / 잔향 Acc@10. '+' · '.join(f"step {i} {fmt(direct)} / {fmt(room)}%" for i,direct,room in trace)+'.')
    acoustics=a.get(D/'phase/registered-gate4/repeat-acoustic/paired-acoustics.json')
    if acoustics:
        probes={**acoustics['anechoic'],'native_reverberant':acoustics['reverberant']}
        add('G4 개발 데이터의 발화·배열·방위를 고정한 초기 Adam 118,656 대조. '+' · '.join(
            f"{name} Acc@10 {fmt(r['acc10'])}% ({r['n']}개)" for name,r in probes.items())+
            '. [마이크 수별 직접음·잔향 대조](phase/registered-gate4/repeat-acoustic/paired-acoustics.json)')
    for arm,v in data['phase']['paired_geometry'].items():
        c=v['cursor'];u=v['unseen'] or {}
        add(f"동일 파형의 배열 전체 회전 대조 {arm}. 신규 {c['updates']}회, Adam {c['adam_step']}, 누적 표본 {c['exposure']}, 독립 MAE {fmt(u.get('mae'))}° 및 Acc@10 {fmt(u.get('acc10'))}%.")
    for arm,v in data['phase']['transition_controls'].items():
        c=v['cursor'];trial=v['comparison']
        add(f"4채널 직접음 전환 진단 {arm}. 신규 {c['updates']:,}/1,000, Adam {c['adam']:,}, 표본 노출 {c['exposures']:,}.")
        if trial:
            a0,b0=trial['baseline'],trial['intervention']
            add(f"동일 1,000 update의 기준 → {arm}. 4채널 직접음 Acc@10 {fmt(a0['direct_four']['acc10'])} → {fmt(b0['direct_four']['acc10'])}%, 4채널 잔향 {fmt(a0['per_C']['4']['acc10'])} → {fmt(b0['per_C']['4']['acc10'])}%. 보존 상태 {v['checkpoint']}.")
    gradients=a.get(D/'phase/transition-controls/first-shared-gradients.json')
    if gradients:
        add(f"첫 훈련 microbatch에서 출력 head를 제외한 공유 가중치의 방위·고도 gradient cosine {fmt(gradients['shared_gradient_cosines'][0][1],5)}, 방위·거리 {fmt(gradients['shared_gradient_cosines'][0][2],5)}. [손실 및 gradient 크기](phase/transition-controls/first-shared-gradients.json)")
    for path in sorted((D/'phase/channel-count').glob('*.json')):
        r=a.get(path)
        for acoustic in ('direct','room'):
            entries=[(k,v) for k,v in r['results'].items() if k.startswith(acoustic+'/')]
            add(f"{r['model']} 동일 8채널 {acoustic} 개발 장면, 방위는 원 배열 좌표계에 고정. "+' · '.join(f"{k.split('/')[-1]} {fmt(v['acc10'])}%" for k,v in entries)+f". 분모 {entries[0][1]['n']}, 지표는 음성 frame 강제 방위 Acc@10이다. [채널 중복·순열·독립 4채널 부분집합](phase/channel-count/{path.name})")
    for path in sorted((D/'phase/channel-positions').glob('*.json')):
        r=a.get(path)
        for source in ('direct','room'):
            v=r['results'];centre=v[source+'/four_centered']
            add(f"{r['model']} {source} 첫 4채널의 native 재중심화 후 원래 좌표계 / 부분 배열 좌표계 Acc@10 {fmt(centre['acc10'])} / {fmt(centre['acc10_in_subset_frame'])}%. "+" · ".join(f"{case}의 기존 / geometry 위치 / 절대 token 위치 / 두 위치 변경 Acc@10 "+' / '.join(fmt(v[f'{source}/{case}/{change}']['acc10']) for change in ('native','geometry_positions','absolute_positions','both'))+'%' for case in ('four_twice','eight'))+f". [동일 조건의 raw logits](phase/channel-positions/{path.name})")
    for name,v in data['phase']['eight_training'].items():
        c=v['cursor']
        add(f"8채널 native 입력 슬롯을 고정한 {name}. 신규 {c['updates']:,}/2,000, Adam {c['adam']:,}, {c['exposures']:,}표본. "+" · ".join(f"step {h['step']} 직접음 8채널 {fmt(h['direct8_acc10'])}%, 잔향 8채널 {fmt(h['native_room8']['acc10'])}%, 잔향 전체 {fmt(h['native_room_all_acc10'])}%" for h in c['history'])+f". 모델·Adam·sampler {v['checkpoint']}.")
    support=a.get(D/'phase/source-support.json')
    if support:
        add('동일 방·발화·4채널·방위에서 직접음의 거리와 고도만 교차했다. '+', '.join(f"{k} Acc@10 {fmt(v['acc10'])}%, MAE {fmt(v['mae'])}°" for k,v in support['results'].items())+'. [기존 학습 분포 1–3 m와 자연 거리의 대조](phase/source-support.json)')
    large=data['phase']['batch512'];lg=large['cursor']
    if lg:
        add(f"연속 회전 Adam 98,656에서 native 임의 배열로 넘어가며 batch만 128 → 512로 바꾸었다. 신규 {lg['updates']:,}회, 표본 {lg['exposures']:,}개, 최초 단일 클래스인 128/512개 훈련 묶음 {short(lg['first'])}. Batch-512의 1,000회에서 batch-128의 4,000회와 source·geometry sampler 동일 {lg['matched_streams']}.")
        for row in lg['history']:
            if row['step'] in (1000,4000):
                dev=row['development']
                add(f"Batch-512 step {row['step']:,} 개발 MAE {fmt(dev['mae'])}°, Acc@10 {fmt(dev['acc10'])}%.")
        if large['endpoint']:
            u=large['endpoint']['unseen']
            add(f"미리 정한 batch-512 최종 4,000회의 독립 512개 배열 MAE {fmt(u['mae'])}°, Acc@10 {fmt(u['acc10'])}%. [동일 표본·동일 update 대조](phase/transition-batch512/endpoint.json)")
    for name,v in data['phase']['batch512_controls'].items():
        cur=v['cursor']
        add(f"Batch-512 동일 입력 순서에서 {name} 한 요인만 변경했다. 신규 {cur['updates']:,}/4,000, Adam {cur['adam']:,}, {cur['exposures']:,} 표본, 첫 단일 출력 {short(cur['first'])}. [모델·Adam·두 sampler](phase/batch512-optimizer/{name}/state.npz). 학습 {fmt(3600*cur['updates']/cur['training_seconds'],1)} update/h.")
        if v['endpoint']:
            u=v['endpoint']['unseen']
            add(f"{name} 고정 종점의 같은 독립 512개 배열 MAE {fmt(u['mae'])}°, Acc@10 {fmt(u['acc10'])}%. [측정](phase/batch512-optimizer/{name}/endpoint.json)")
    frame=a.get(D/'phase/array-frame/cursor.json') or {}
    if frame:
        ftest=a.get(D/'phase/array-frame/endpoint.json')
        add(f"동일 파형·거리·샘플 순서에서 첫 마이크의 방위를 10° 단위로 정해 배열과 방위 label을 같은 좌표계로 회전했다. Adam {frame['adam_step']:,}, 신규 {frame['updates']:,}회. 모델·optimizer·sampler는 [state.npz](phase/array-frame/state.npz)에 보존했다. {fmt(3600*frame['updates']/frame['train_seconds'],1)} update/h, 남은 {4000-frame['updates']}회.")
        if ftest:
            u=ftest['unseen'];dev=ftest['development']['metrics']
            add(f"배열 좌표계 학습의 개발 MAE {fmt(dev['mae'])}°, Acc@10 {fmt(dev['acc10'])}%, 사전에 고정한 종점에서 원래 좌표계로 환산한 독립 512개 MAE {fmt(u['mae'])}°, Acc@10 {fmt(u['acc10'])}%. [동일 예산 좌표계 대조](phase/array-frame/endpoint.json)")
    frooms=a.get(D/'phase/array-frame/rooms.json')
    if frooms:
        add('새 방의 동일 파형에서 경로별 원래/국소 좌표계를 교차했다. '+', '.join(f"{k} {fmt(v['acc10'])}%" for k,v in frooms['pooled'].items())+'. 모든 방위는 세계 좌표계로 복원해 평가했다. [채널 수별 결과](phase/array-frame/rooms.json)')
    physical=a.get(D/'phase/array-frame/physical-development.json')
    if physical:
        for source in ('direct','room'):
            rows=physical['conditions']
            pair=rows[source+'/3']['oracle_two_solution']
            add(f"동일 {source} 개발 파형에서 GCC-PHAT 지연과 실제 마이크 간격으로 구한 4–8채널 방위 Acc@10은 "+', '.join(f"{channels}채널 {fmt(rows[f'{source}/{channels}']['one_solution']['acc10'])}%" for channels in range(4,9))+f"였다. 3채널은 평면 법선 부호가 정해지지 않아, 두 해 중 정답에 가까운 것을 택하는 oracle 상한만 {fmt(pair['acc10'])}%로 표시했다. [채널 수·배열 conditioning별 수치](phase/array-frame/physical-development.json)")
        if not (D/'phase/array-frame/physical-directions.json').is_file():
            add('해당 물리 대조는 채널 수별 분모·적중·MAE가 저장됐다. 부가 frame별 JSON 저장은 NumPy 정수 직렬화에서 중단돼 재개 코드를 수정했다. 이미 저장한 집계를 다시 실행하지 않았다.')
    labels0=a.get(D/'phase/transition-controls/first-label-groups.json')
    if labels0 and gradients:
        z=labels0['loss_by_group']
        add("첫 128표본의 공유 가중치 gradient L2는 방위·고도·거리 순서로 "+' / '.join(fmt(x) for x in gradients['shared_gradient_norms'])+"였다. 발화 121개의 세 CE는 "+' / '.join(fmt(x) for x in z['speech']['mean'])+"였고, 거리 CE는 1–3 m에서 "+fmt(z['within_1_to_3m']['mean'][2])+", 그 밖에서 "+fmt(z['outside_1_to_3m']['mean'][2])+"였다. [거리 구간별 손실](phase/transition-controls/first-label-groups.json)")
    add('## PhaseCoder Gemma')
    g=data['gemma']
    add('Appendix C 표 4와 대조한 다섯 구간은 0–2,000 T1, 2,000–3,500 T1+T3, 3,500–5,000 T1+T2+T3, 5,000–8,000 전체, 8,000–11,000 전체 비중 조정이다. 188개 공간 토큰을 음향 토큰 앞에 배치하고 답변 토큰에 CE를 적용했다. Projector는 256→2048→2048 GELU MLP, LoRA는 rank 8·α 16·dropout 0.1, effective batch는 8이다. [논문 본문과 부록](../../.artifacts/docs/phasecoder-pmlr.pdf) · [데이터의 차이](gemma-data.json) · [160 ms 토큰 정렬 대조](gemma-alignment.json)')
    add(f"원본 mono와 8채널 RIR 공간 토큰을 정렬한 T1-first 재구성 경로에서 {g['updates']} update를 커밋했다. 첫·마지막 10 update의 훈련 CE는 {fmt(g['first10'],4)} → {fmt(g['last10'],4)}다. 기존 mixed-task Adam 133은 별도 보존했다.")
    if g['optimizer']:
        meta=g['optimizer'];steps=g['parameter_updates']
        add(f"동일 T1 표본의 재노출을 포함한 누적 {meta['consumed_examples']:,}개, 고유 질문 {meta['unique_examples']:,}개, 저장 Adam {meta['adam']:,}, 마지막 learning rate {meta['lr']:.6g}.")
        if steps:
            idx=max(steps);v=steps[idx]
            add(f"Step {idx}의 LoRA 및 projector 실제 파라미터 L2 변화 {fmt(v['delta'][0],6)} / {fmt(v['delta'][1],6)}, clipping 전 gradient L2 "+' / '.join(fmt(x,6) for x in v['grad'])+'.')
    source_fields=a.get(D/'gemma-native-fields.json')
    if source_fields:
        parts=[]
        for field in ('azimuth_degrees','elevation_degrees','distance_meters'):
            val=source_fields['groups']['val/'+field]
            encoder=val.get('native_1_gemma_1',0)+val.get('native_1_gemma_0',0)
            decoder=val.get('native_1_gemma_1',0)+val.get('native_0_gemma_1',0)
            parts.append(f"{field} {encoder}/{val['sources']} → {decoder}/{val['sources']} (encoder 최빈 동률 {val['ties']})")
        add('동일 개발 4장면 원방향의 8개 발화에서 각 화자 단독 구간에 완전히 들어가는 250 ms 창의 공개 6M 최빈값과 Gemma 자유생성 값을 같은 정답 격자에서 비교했다. '+', '.join(parts)+'. [발화별 정답·부재·동률](gemma-native-fields.json)')
    for step,ev in g['evals'].items():
        for who,v in ev['splits'].items():
            add(f"{step} / {who} T1, 동일 renderer 대조 {ev['same_renderer']}. CE {fmt(v['native_answer_ce'],4)}, 정답·대조 log-p {fmt(v['correct_logp'],4)} / {fmt(v['alternative_logp'],4)}, margin {fmt(v['margin'],5)}, teacher-forced pair {v['teacher_forced_pairs']}/{v['n']}, 자유 생성 {v['generated_pairs']}/{v['generated_n']}.")
    cohort=a.get(D/'gemma-cohort.json',{})
    for split in ('train','val'):
        if split not in cohort:continue
        q=cohort[split];az=q['heads']['azimuth'];dist=q['heads']['distance']
        add(f"T1 {split} {q['cohort']:,}개 장면의 원래 6M 출력. 단일 발화 구간의 대상 {az['sources']:,}개, 250 ms 창 {az['windows']:,}개에서 방위 출력률 {fmt(az['coverage']*100)}%, 무출력 포함 Acc@10 {fmt(100*az['within10']/az['windows'])}%. 각 발화의 최빈 방위가 유일하고 정답 ±10°인 비율 {fmt(100*az['unique_mode_within10']/az['sources'])}%. 거리 정답 bin에 맞은 창은 {fmt(100*dist['all_frame_grid_accuracy'])}%였다. [전체 T1 readout](gemma-cohort.json)")
    if g['evals']:
        step=max(g['evals'])
        for name,v in g['evals'][step]['splits'].items():
            e=v['conditions']
            n,total=v['exact_generated_answers']
            add(f"Step {step}의 {name} 자유 생성에서 양방향 정답 선호는 {v['generated_pairs']}/{v['generated_n']}쌍, 위치 필드 전체가 정확히 일치한 답변은 {n}/{total}개였다. 필드별 정확 일치 개수와 분모는 {short(v['exact_generated_fields'])}다.")
            if 'changed_answer_token_logp' in e:
                add(f"최종 T1 {name} 위치가 달라지는 정답 토큰만의 방향 대조 margin {fmt(e['changed_answer_token_logp'].get('correct_minus_alternative_native_and_opposite'),5)} nats/token. 원래 답 대 반대 답 선호 log-p 차이는 정상 {fmt(e['logp'].get('native'),5)}, 다른 방향 {fmt(e['logp'].get('opposite'),5)}, zero spatial {fmt(e['logp'].get('zero_encoder'),5)}, 시간 shuffle {fmt(e['logp'].get('shuffled'),5)}다.")
    fields=a.get(D/'gemma-field-errors.json',{}).get('steps',{}).get(str(g['updates']),{})
    for split,v in fields.items():
        az,el,dist=[v[k] for k in ('azimuth_degrees','elevation_degrees','distance_meters')]
        add(f"T1-only step {g['updates']:,}의 {split} 자유 생성. 발화 순서로 대응시킨 방위·고도 MAE {fmt(az['mae'])}° / {fmt(el['mae'])}°, 거리 MAE {fmt(dist['mae'])} m. 유효 방위 출력 {az['numeric']}/{az['expected']}, 정답 방향을 뒤집었을 때 생성 방위 변화량의 평균 절대오차는 {fmt(az['directional_change_mae_deg'])}° ({az['numeric_pairs']} 화자쌍)다. 원문의 거리 문자열 단위는 decimeter다. [생성 필드와 분모](gemma-field-errors.json)")
    for key,tasks in g['terminal_tasks'].items():
        add(f"{key}의 개발 T1–T4 결과. "+' · '.join(f"{k} teacher-forced {r['teacher']}/{r['n']}, 자유 생성 {r['generation']}/{r['n']}" for k,r in sorted(tasks.items())))
    add('학습 schedule의 T1 첫 단계는 2,000 update, 전체는 11,000 update다. 원저자의 SFT 데이터가 미공개이며 재구성 데이터의 마지막 단계 T4 고유 표본은 3,000/5,000개다.')
    add(f"로컬 T1-first {min(g['updates'],2000):,}/2,000, 전체 계획 {g['updates']:,}/11,000. 검증된 논문 전체 SFT는 미완료이며 독립 24 metric cell 신규 완료는 0이다. 혼합 과제 Adam 133의 기존 G3 0/8과 현 T1 학습 결과를 분리했다.")
    add('## 후속 benchmark')
    d=a.get(D/'dicow/comparison.json')
    add('**DiCoW.** '+(f"B target {d['target']}, 실제 partner {d['partner']}. Raw token 동일 {d['raw_tokens']['identical']}, segment {len(d['segments_singleton'])} → {len(d['segments_paired'])}, session 채점 {short(d['singleton_counts'])} → {short(d['pair_counts'])}." if d else 'B 마지막 pairing 대조 영수증 미완료.')+' 논문 당시 batch 구성의 동등성은 INCONCLUSIVE다.')
    if d:
        for key in ('attention_mask','stno_mask','input_features'):
            l,r=d['singleton_inputs'][key],d['paired_target_inputs'][key]
            add(f"{key}의 B target 단독/paired shape {l['shape']} / {r['shape']}, 전체 텐서 동일 {l==r}.")
        add(f"B 최초 변경 raw token 인덱스 {d['raw_tokens']['first_different_token']}, EOS까지 동일 {d['raw_tokens']['identical_through_eos']}, 최초 변경 segment 인덱스 {d['first_changed_segment']}, 최종 transcript 동일 {d['transcript_equal']}. [토큰·경계·전사·채점](dicow/comparison.json)")
    for p in sorted((D/'stft').glob('*.json')):
        v=a.get(p)
        add(f"**SPATEX variable {p.stem}.** 단독 / batch 8 / 단독에 batch 8 STFT 주입 / batch 8에 단독 STFT 주입의 dITD는 "+' / '.join(fmt(v[k]['ditd_us'],4) for k in ('single','batch','single_using_b8','batch_using_b1'))+" µs다. 동일 STFT에서 최대 차이는 "+short(v['common_b1_stft'])+'와 '+short(v['common_b8_stft'])+'다.')
    if not list((D/'stft').glob('*.json')):add('**SPATEX variable.** STFT 교차 주입 영수증 미완료.')
    else:
        changed=[row for row in (a.get(p) for p in (D/'stft').glob('*.json')) if row['single']['ditd_us']!=row['batch']['ditd_us']]
        follows=sum(r['single_using_b8']['ditd_us']==r['batch']['ditd_us'] and r['batch_using_b1']['ditd_us']==r['single']['ditd_us'] for r in changed)
        add(f"원래 dITD가 달랐던 {len(changed)}개 장면 중 {follows}개는 두 방향 교차 주입 모두에서 dITD가 STFT 제공 쪽을 따랐다. 논문 당시 실행 명령은 미확보다.")
    downstream=a.get(D/'stft-downstream.json')
    if downstream:
        rr=downstream['results'];first=downstream['identical_input_different_output'][0]
        add(f"9채널 장면에서 동일 입력에 대한 최초의 모듈 출력 차이는 {first}에 있었고, 화자 branch에서도 spk_encoder.fc가 달랐다. B1의 decoder 출력을 B8에 이식한 뒤에도 복원 파형 최대 차이는 {fmt(rr['same_decoder']['wave_max_abs'],8)}, dITD는 {fmt(rr['same_decoder']['ditd_us'],4)} µs였다. [후단별 대조](stft-downstream.json)")
    inverse=a.get(D/'stft-inverse.json')
    if inverse:
        rr=inverse['results']
        add('동일 장면의 B1 → B8 이식. '+', '.join(f"{name} 파형 최대 차이 {fmt(v['wave_max_abs'],8)}, dITD {fmt(v['ditd_us'],4)} µs" for name,v in rr.items())+f". 동일 복소 스펙트럼에서 raw iSTFT 출력 최대 차이는 {fmt(rr['same_inverse_input']['inverse_max_abs_before_override'],9)}였다. [역변환 대조](stft-inverse.json)")
    fft=a.get(D/'stft-fft.json')
    if fft:
        for label in ('repeat_batch_native_stride','zeros_after_target_native_stride','repeat_batch_contiguous'):
            v=fft['results'][label]
            add(f"동일 복소 입력 {label}. 프레임별 inverse FFT·overlap-add·native iSTFT의 B1 대비 최대 차이 {fmt(v['irfft_frame_diff'],9)} / {fmt(v['overlap_signal_diff'],9)} / {fmt(v['native_istft_diff'],9)}, dITD {fmt(v['ditd_us'],4)} µs. [역변환 분해](stft-fft.json)")
    edges=a.get(D/'stft-edges.json')
    if edges:
        add('짝수 길이의 C2R 변환에서 DC와 Nyquist의 허수부는 0이어야 한다. NVIDIA는 이 전제를 위반한 입력의 결과를 미정의로 명시한다. [cuFFT 입력 형식](https://docs.nvidia.com/cuda/archive/12.1.1/pdf/CUFFT_Library.pdf#page=12)')
        for subset,v in edges['scenes'].items():
            orig=a.get(D/'stft'/(subset+'-'+str(v['index'])+'.json'))
            h=v['fft']
            add(f"{subset} 장면 {v['index']}에서 decoder 출력의 DC·Nyquist 허수부를 각각 0으로 두는 진단 수정을 검증했다. 동일 복소 입력 B1/B8의 프레임별 역 FFT 최대 차이는 원본 {fmt(h['native']['max_frame_diff'],8)}, DC만 {fmt(h['dc']['max_frame_diff'],8)}, Nyquist만 {fmt(h['nyquist']['max_frame_diff'],8)}, 둘 다 {fmt(h['both']['max_frame_diff'],8)}였다. 전체 파형 경로 dITD는 원래 B1/B8 {fmt(orig['single']['ditd_us'],4)} / {fmt(orig['batch']['ditd_us'],4)} µs, 수정 후 {fmt(v['projected_single_ditd'],4)} / {fmt(v['projected_batch_ditd'],4)} µs였다. 두 장면에 대한 인과 진단이며 논문 규모 평가 명령과 Strict 판정은 그대로다. [두 자기켤레 주파수 bin 대조](stft-edges.json)")
    n=a.get(D/'nemo/comparison.json')
    add('**Nemotron.** '+(f"최초 모듈 출력 차이 {short(n['first_different_module_output'])}, 입력 feature 일치 {n['chunk_equal']}, 초기 상태 일치 {n['initial_equal']}, 원본 16개 posterior 일치 {short(n['archive_matched'])}." if n else '0.32초 첫 update의 A/B 비교 미완료.')+' 원본 CUDA 24조건에는 승인된 24GB 이상 GPU가 필요하다.')
    if n and n.get('native_difference'):
        add(f"0.32초 실제 경로의 최초 관측 경계에서 입력·출력 수치 차이 {short(n['native_difference'])}. 각 설치의 최초 posterior 16개를 과거 전체 실행과 대조한 후 측정했다. [모듈별 비교 및 수치](nemo/comparison.json)")
    if n:
        groups=n['module_groups']
        add('0.32초 경로 모듈의 (관측, 출력이 달라진 수)는 '+', '.join(f"{k} ({groups[k]['observed']}, {groups[k]['different']})" for k in ('GELU','normalization','attention','residual_named'))+'. 단독 residual 모듈은 trace에 없고, 첫 차이보다 뒤의 normalization과 attention 전파는 모듈별로 기록했다.')
    residual=a.get(D/'nemo/residual-bounds.json')
    if residual:
        rr=residual['summary']
        add('두 설치의 실제 TransformerBlock forward에서 norm2 입력은 attention residual의 합이고 블록 반환값은 FFN residual의 합이었다. '+', '.join(f"{k} 합이 달라진 블록 {v['different']}/{v['sums']}, 최초 {v['first']}, 두 피연산자가 같은데 합이 달라진 블록 {v['equal_inputs_different_sum']}" for k,v in rr.items())+'. [실제 피연산자·합 대조](nemo/residual-bounds.json)')
    if n and n.get('actual_chunk_gelu_triples'):
        v=n['actual_chunk_gelu_triples']
        add(f"실제 0.32초 청크의 GELU {v['n']:,}개 중 {v['differences']:,}개가 달랐다. 보존된 bfloat16의 입력·A출력·B출력 조합과 대응되지 않은 차이는 {v['unresolved_differences_on_other_inputs']}개였다.")
    for outcome in sorted((D/'nemo/intervention').glob('*/outcome.json')):
        v=a.get(outcome);r=v['compared_to_archived_first_posterior']
        add(f"실제 0.32초에서 관측된 GELU 입력·출력 7종만 A에서 B 값으로 교체한 {v['layer_scope']} 대조. A 보존 posterior와 {r['A']['matching_recordings']}/16, B와 {r['B']['matching_recordings']}/16 녹음이 완전히 같았다. B와 다른 posterior 원소는 {r['B']['differing_elements']}/3,072, 최대 절대 차이는 {fmt(r['B']['max_abs'],9)}였다. [치환·posterior](nemo/intervention/{outcome.parent.name}/outcome.json)")
    linear=a.get(D/'nemo/linear/comparison.json')
    if linear:
        v=linear['differences']['output']
        add(f"첫 GELU를 B와 일치시킨 뒤 최초 남은 차이는 {linear['name']} Linear (call {linear['call']})였다. 실제 입력 차이 {linear['differences']['inputs']['different']}개, weight 동일 {linear['weight_equal']}, bias 동일 {linear['bias_equal']}, 출력 차이 {v['different']}/{v['n']}개, 최대 {fmt(v['max_abs'],8)}. [두 번째 경계](nemo/linear/comparison.json)")
    dix=a.OLD/'dixtral/result.json'
    add('**Dixtral.** '+('새 trace '+str(a.get(dix).get('path')) if dix.exists() and dix.stat().st_mtime>=a.START else '새 raw-token 대조 미완료. 읽기 전용 NTFS를 확인하지 못한 동안 원본 GPU 실행을 보류했다.')+' QA·요약 신규 공식 자산은 미확보다.')
    meetings=list((D.parent/'diarizen-v2-followup/full-meeting').glob('*/stages.json'))
    new=[p for p in meetings if p.stat().st_mtime>=a.START]
    add(f"**DiariZen.** 신규 {len(new)}개, 총 {len(meetings)}/20개. "+', '.join(p.parent.name for p in new))
    root=D.parent/'diarizen-v2-followup/full-meeting'
    if new:
        import csv
        with (root/'per-record.tsv').open() as f: scores={r['recording']:r for r in csv.DictReader(f,delimiter='\t')}
        for p in new:
            report=a.get(p);layers=report['stages'];score=scores.get(p.parent.name,{})
            seg_change=sum(v.get('argmax_mismatches',0) for k,v in layers.items() if k.startswith('powerset-'))
            add(f"{p.parent.name}. Segmentation argmax 불일치 {seg_change}, embedding 기존 비교 {layers.get('embeddings',{}).get('changed')}, 활성 clustering 배정 차이 {layers.get('active_assignments',{}).get('changed')}, RTTM 동일 {report['rttm_byte_equal']}, DER A/B {score.get('release_DER_percent','미산출')} / {score.get('comparison_DER_percent','미산출')}%.")
    pending=[g for g in root.iterdir() if g.is_dir() and (g/'reference.rttm').exists() and not (g/'stages.json').exists()]
    for meeting_dir in pending:
        for side in ['release','comparison']:
            cache=meeting_dir/side/'batch-cache'
            if not cache.exists():continue
            committed=a.get(meeting_dir/side/'score.json')
            latest=max((meeting_dir/side).glob('attempt-*/progress.json'),key=lambda p:p.stat().st_mtime,default=None)
            progress=a.get(latest,{}) if latest else {}
            stage=progress.get('stage','초기화')
            fraction=(progress.get('completed_batches'),progress.get('total_batches')) if stage=='embeddings' else (progress.get('completed_chunks'),progress.get('total_chunks'))
            status=f"이 설치의 DER {fmt(committed['DER_percent'],6)}% 저장" if committed else f"마지막 상태 {stage} {fraction[0]}/{fraction[1]}"
            add(f"미완료 회의 {meeting_dir.name} {side}. {status}. Segmentation 저장 배치 {len(list(cache.glob('seg-*.npy')))}, embedding 저장 배치 {len(list(cache.glob('emb-*.npy')))}. 재개 worker c1, 위치 {a.compact(cache)}.")
    if len(meetings)<20:add('전체 20회 측정이 끝나지 않아 2화자·4화자 overlap 전체 불일치의 최초 발생 단계를 확정할 수 없다.')
    add('이번 동일 PCM의 PyTorch A/B 실험은 4화자 overlap checkpoint 대상이다. 2화자 checkpoint에는 SoX 렌더가 달라진 선택 회의의 기존 powerset·embedding·VBx 대조가 있다. 전체 A/B의 원인 판정에는 당시 mono 입력과 변환 기록이 필요하다. [2화자 입력 대조](../../evidence/inputs/diarizen-sox-powerset.json) · [4화자 실행 조건](../diarizen-v2-followup/full-meeting/preregistration.json)')
    c=a.get(D/'community-cause.json')
    measured=[a.get(p) for p in (D/'community').glob('*.json')]
    delta=sum(v['renumber_delta_seconds'] for v in measured)*100/c['total_reference_seconds']
    rem=c['remaining_unattributed_pp']+c['new_assignment_pp']-delta
    add(f"**Community-1.** 신규 {len(measured)}개 녹음에서 segmentation·embedding을 고정하고 8월판 cluster renumbering을 적용했다. 전체 기준 {fmt(delta,6)}%p가 새로 설명됐고, 이전 확인분 {fmt(c['previous_assignment_pp'],6)}%p를 포함한 잔여 차이는 {fmt(rem,6)}%p다. 처음 22.8%를 기재한 2025-08-14 카드에서 당시 실행 pipeline commit은 특정되지 않는다.")
    device_delta=sum(v['release_gpu_minus_cpu_seconds'] for v in measured)*100/c['total_reference_seconds']
    add(f"같은 release의 저장 GPU 결과와 CPU 대조 사이의 신규 측정 기여는 {fmt(device_delta,6)}%p다. 재번호화와 이 실행 경로 차이를 각각 반영한 뒤 남은 전체 차이는 {fmt(rem-device_delta,6)}%p다.")
    cohort=a.get(D/'community-segment-changes.json',{})
    if cohort:
        split=cohort['count_summary']
        add(f"저장된 두 판의 출력에서 오류 구성 요소가 달라진 {cohort['changed_metric_components']}개 녹음 중 {split['same_count_throughout']['recordings']}개는 UEM 안에서 순간별 발화 화자 수가 끝까지 같았다. 이 녹음들에서 바뀐 오류는 혼동 {fmt(split['same_count_throughout']['delta_seconds']['confusion'],4)}초였다. 전체 차이 녹음 중 8월판의 고유 화자 수가 증가한 경우 {cohort['extra_speaker_track']}개, 감소한 경우 {cohort['fewer_speaker_tracks']}개다. [기존 예측의 구간 비교](community-segment-changes.json)")
    tracks=a.get(D/'community-track-changes.json')
    if tracks:
        q=tracks['summary']['unique_matching'];rows=tracks['records']
        matched_only=[r for r in measured if r['uid'] in rows and not rows[r['uid']]['labels_unmatched'] and abs(r['remaining_same_device_seconds'])<1e-5 and abs(r['renumber_delta_seconds'])>1e-5]
        add(f"정답을 쓰지 않고 두 판의 동시 발화 시간이 최대가 되도록 화자를 일대일 대응했다. 바뀐 {q['n']}개 모두에서 양의 중첩을 가진 최적 대응은 유일했다. 화자 할당이 달라진 {fmt(q['changed_seconds'],3)}초 중 대응되지 않은 8월 화자가 활성인 시간은 {fmt(q['has_unmatched_august_seconds'],3)}초였다. 대응되지 않은 새 출력 화자 없이도 재번호화만으로 같은 장치의 8월 오류와 일치한 신규 대조는 {len(matched_only)}개였다. 구간 시간과 DER 기여는 별도 집계다. [출력 화자별 대조](community-track-changes.json)")
    tested=[r for r in measured if 'august_turns_equal_after_global_relabel' in r]
    if tested:add(f"신규 대조 중 전체 turn까지 비교한 {len(tested)}개에서 화자 이름을 일대일 대응한 후 8월판의 turn이 전부 같은 녹음은 {sum(x['august_turns_equal_after_global_relabel'] for x in tested)}개였다.")
    counter=a.get(D/'community/02631.json')
    if counter:
        add(f"02631의 false alarm은 release GPU {fmt(counter['release_gpu']['false alarm'],6)}초, release CPU {fmt(counter['release_cpu']['false alarm'],6)}초, 8월 CPU {fmt(counter['august_cpu']['false alarm'],6)}초였다.")
        add(f"UEM 안의 순간 화자 수까지 달랐던 02631에서 release clustering에 8월 재번호화를 적용했을 때 8월판과 화자 대응 후 전사 구간 동일 {counter.get('august_turns_equal_after_global_relabel')}. 총 오류 차이 {fmt(counter['renumber_delta_seconds'],6)}초, 8월판 대비 잔여 {fmt(counter['remaining_same_device_seconds'],6)}초. [동일 녹음 대조](community/02631.json)")
    add('**LS-EEND.** 신규 당시 checkpoint·scorer·회의별 출력 근거 미확보. AMI 전체 재실행과 판정 변경은 없었다.')
    add('**PhaseCoder 6M.** LOCATA T1+2 dev/eval 합산에서 음성 522 frame 중 74개에 방향이 있었다. Pooled coverage 14.1762%, 조건부 MAE 5.3034°, 조건부 Acc@10 86.4865%, 전체 음성 Acc@10 12.2605%다. dev/eval 동등 가중 방식에서는 각각 12.1958%, 3.8166°, 92.5877%, 11.1875%다. 공식 recording·mask·분모는 미확보다.')
    add('## 실제 자원 사용')
    mount_checks=[r for r in a.lines(D/'dispatch.jsonl') if r['job']=='dix6' and r['event']=='ntfs-unmounted-or-not-ro']
    if mount_checks:
        first=datetime.fromtimestamp(mount_checks[0]['at']).astimezone().isoformat(timespec='seconds')
        add(f"Dixtral의 원본 마운트를 처음 확인한 GPU queue 시각은 {first}였다. 단독 읽기 전용 마운트 대기 루프에서 별도로 계측된 시간은 {fmt(data['resources']['dix6']['passive_external_asset_wait_seconds'],1)}초다. 계측기 도입 이전·다른 모델 실행 중의 마운트 미가용 시간은 이 수치에서 제외했다.")
    add('배정 시간은 분, 측정 시간은 초다. admission은 자원 보호기 제출 후 모델 진입까지의 시간이다. 다른 모델을 기다린 직렬 대기 시간은 학습에서 제외했다.')
    totals={'gemma6':g['updates'],'spx6':sum(c['stage_updates'] for arm in data['spatex']['arms'].values() for c in arm.values())+sum(v['updates'] for v in data['diversity'].values())}
    extras=('low_lr','rehearse','rehearse_low_lr')
    ph=data['phase']
    totals['phase6']=sum(v['updates'] for k,v in ph['branches'].items() if k not in extras)
    totals['pfix6']=sum(v['updates'] for k,v in ph['branches'].items() if k in extras)+(deform['cursor'] or {}).get('updates',0)
    totals['pgate6']=sum(v['cursor']['updates'] for k,v in ph['gate4'].items() if not k.startswith('repeat-acoustic'))+(ph['matched_exposure']['cursor'] or {}).get('updates',0)
    totals['prot6']=sum(v['cursor']['updates'] for v in ph['paired_geometry'].values())+sum(v['cursor']['updates'] for k,v in ph['gate4'].items() if k.startswith('repeat-acoustic'))
    totals['prot6']+=sum(v['cursor']['updates'] for group in ('transition_controls','eight_training') for v in ph[group].values())
    totals['prot6']+=(ph['batch512']['cursor'] or {}).get('updates',0)+frame.get('updates',0)+sum(v['cursor']['updates'] for v in ph['batch512_controls'].values())
    labels={'SPATEX fixed-4':('spx6','spgate6'),'PhaseCoder 1.5M':('phase6','pfix6','pgate6','prot6'),'PhaseCoder Gemma':('gemma6',),'DiCoW':('tail6',),'SPATEX variable':('stft6',),'Nemotron':('nemo6',),'Dixtral':('dix6',),'DiariZen CPU':('c1',),'Community-1 CPU':('c2',),'SPATEX 개발 CPU':('fixed-shared-objective',)}
    agg=['|대상|배정 분|자원·admission 대기 초|초기화 초|훈련 초|inference 초|평가 초|추론·평가 미분리 초|저장 초|자식 실행 초|update|보호중단/OOM|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for name,keys in labels.items():
        rs=[data['resources'][k] for k in keys]
        measurement=lambda kind:sum(data['measured_seconds'].get(k,{}).get(kind,0) for k in keys)
        allocation=sum(x['allocation_minutes'] or 0 for x in rs)
        wait=a.interval_seconds(span for r in rs for span in [*r['pre_admission_intervals'],*r['admission_intervals']])
        agg.append('|'+name+'|'+str(allocation or 'CPU')+'|'+fmt(wait,1)+'|'+'|'.join(fmt(measurement(k),1) for k in ('initialization','training','inference','evaluation','inference_evaluation_combined','checkpoint'))+'|'+fmt(sum(r['child_wall_seconds'] for r in rs),1)+'|'+f"{sum(totals.get(k,0) for k in keys):,}"+'|'+str(sum(x['guard_stops'] for x in rs))+'/'+str(sum(x['oom_count'] for x in rs))+'|')
    add('\n'.join(agg))
    core=[k for group in list(labels.values())[:3] for k in group]
    core_wall=sum(data['resources'][k]['child_wall_seconds'] for k in core)
    core_training=sum(data['measured_seconds'][k].get('training',0) for k in core)
    add(f"핵심 세 구성요소의 배정은 630분, 측정 자식 실행은 {fmt(core_wall/60,1)}분, optimizer에 사용한 학습은 {fmt(core_training/60,1)}분이다. PhaseCoder의 여러 분기 update 합은 자원 집계에서만 사용했다.")
    add('PhaseCoder 1.5M의 210분 배정 중 실제 자식 실행은 121.7분이었다. optimizer 대조는 정해진 4,000회에서 종료했고 등록 Gate 4는 시험한 모든 경로에서 실패했다. 700,000회 공식 훈련으로 넘어가지 않았다. SPATEX와 Gemma의 실제 자식 실행은 각각 239.7분, 176.8분이었다.')
    table=['|worker|배정 분|자원 보호 대기 초|admission 초|자식 실행 초|훈련 초|신규 update|중단 / OOM|중단 후 재개 대기 초|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,r in data['resources'].items():
        table.append(f"|{k}|{r['allocation_minutes'] if r['allocation_minutes'] is not None else 'CPU'}|{fmt(r['pre_admission_resource_wait_seconds'],1)}|{fmt(r['observed_admission_seconds'],1)}|{fmt(r['child_wall_seconds'],1)}|{fmt(data['measured_seconds'].get(k,{}).get('training',0.),1)}|{totals.get(k,0):,}|{r['guard_stops']} / {r['oom_count']}|{fmt(sum(r['restarts_after_interruption_seconds']),1)}|")
    add('\n'.join(table))
    table=['|worker|초기화|훈련|inference|평가|inference·채점 통합|훈련 진단|checkpoint|종료 포함 미분리|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,s in data['measured_seconds'].items():
        table.append('|'+k+'|'+'|'.join(fmt(s.get(v,0),1) for v in ('initialization','training','inference','evaluation','inference_evaluation_combined','training_diagnostics','checkpoint','unattributed_including_exit'))+'|')
    add('보호기 자체와 별개로 GPU 배정 프로세스의 import 오류를 고쳐 22:53:45–22:55:12에 재시작했다. DiariZen의 CPU 인계 프로세스도 누락된 import를 고쳐 00:28:55–00:29:56에 재시작했다. 해당 프로세스의 중단 시간은 optimizer 실행 시간에서 제외했다.')
    add('단위는 초다. 최초 four 단계는 모델 진입·checkpoint 파일 시각으로 추정했다. 후속 단계의 CUDA forward와 저장은 개별 타이머로 측정했다. 별도 타이머가 없었던 구간은 합산 또는 미분리 열에 남겼다.')
    add('DiCoW 첫 시도는 Python 데이터 로더의 UNIX 소켓 경로 길이 제한으로 종료됐다. 짧은 임시 소켓 경로로 재개한 시도의 초기화·추론만 분리 계측했고, 첫 시도 실행 시간은 종료 포함 미분리에 남겼다.')
    add('\n'.join(table))
    for arm,v in data['diversity'].items():
        add(f"훈련 장면 준비 CPU {arm} {fmt(v['renderer_seconds'],1)}초. 이 시간과 optimizer 학습 시간을 분리했다.")
    cpu_scoring={'SPATEX fixed-4':['spx-cue-margins'],'Gemma':['gemma-field-errors','gemma-native-fields','gemma-cohort'],'Community-1':['community-segment-changes','community-track-changes']}
    add('저장된 tensor·전사·점수만 읽은 별도 CPU 분석 중 타이머가 있는 구간은 '+', '.join(f"{name} {fmt(sum(a.get(D/(stem+'.json'),{}).get('seconds',0) for stem in files),2)}초" for name,files in cpu_scoring.items())+'였다. GPU 자식 시간과 분리했다.')
    c1_disk=[r for r in data['resources']['c1']['guard_receipts'] if r.get('host',{}).get('disk_free',float('inf'))<43_500_000_000]
    if c1_disk:
        add('DiariZen 실행 중 파일시스템 여유 공간이 43.50 GB 아래로 순간 하락해 보호기가 중단한 시각·실측값은 '+', '.join(f"{datetime.fromtimestamp(v['at']).strftime('%H:%M:%S')} {fmt(v['host']['disk_free']/1e9,3)} GB" for v in c1_disk)+'. 복구 시 재개 가능한 segmentation·embedding 배치를 보존했다. native 배열 직렬화가 앞선 동일 설치의 저장본과 바이트 단위로 일치하면 경로로 연결하고, 활동 배열도 쓰기 완료 후 무손실 저장했다. [재개 시 저장 경로](diarizen_capture.py). DiariZen inference에는 native 경로의 캐시 복원시간이 포함된다.')
    archive=a.lines(D/'bytecode-storage.jsonl')
    packages=a.lines(D/'installer-cache.jsonl');build=a.lines(D/'build-cache.jsonl')
    audio=a.lines(D/'audio-cache.jsonl')
    links=[x for x in audio if x['op']=='link']
    if links:
        add(f"DiariZen의 46 GiB 입장을 위해 영구본과 바이트가 같은 입력 RAM 캐시 {sum(x['bytes'] for x in links)/1e9:.3f} GB의 논리 경로를 영구본으로 임시 연결했다. 마감 복원 영수증 {any(x['op']=='restored' for x in audio)}. 디스크의 입력·이전 모델 체크포인트는 보존했다.")
    if audio and audio[-1]['op']=='restore_deferred':
        add('마감 시 보호 기준 또는 최종 보고 시각에 도달해 남은 RAM 사본 복원을 보류했다. 같은 입력은 영구본 링크에서 계속 읽을 수 있다. 자원 회복 후 복원 명령은 `python3 -IB audit/final-20261206/audio_cache.py restore`다.')
    if archive or build or packages:
        add(f"시스템 Snap 갱신 후 디스크 여유가 축소됐다. 43.50 GB 기준을 유지하면서 기존 패키지 바이트코드 백업 {sum(x['original_bytes']-x['patch_bytes'] for x in archive)/1e6:.1f} MB 및 재생성 가능한 빌드 캐시 {sum(x['original_allocated']-x['archive_bytes'] for x in build)/1e6:.1f} MB를 무손실 재포장했다. 공개 wheel 캐시 {sum(x['size'] for x in packages)/1e6:.1f} MB의 대체 원본 URL과 SHA-256은 [installer-cache.jsonl](installer-cache.jsonl)에 보존했다. bytecode 복구 명령은 `python3 -IB audit/final-20261206/bytecode_backups.py restore NAME`이다.")
    sparse=a.lines(D/'sparse-libraries.jsonl')
    if sparse:add(f"로컬 설치 ELF 파일의 연속 영 블록을 sparse extent로 표현해 {sum(r['released'] for r in sparse)/1e6:.1f} MB를 확보했다. 파일 내용과 개별 inode는 유지했다.")
    extra_space=a.lines(D/'sparse-training.jsonl')
    install=a.lines(D/'installer-storage.jsonl')
    if extra_space or install:
        add(f"프로젝트 훈련 캐시·설치용 아카이브의 영 블록에서 {sum(x['released'] for x in extra_space)/1e6:.1f} MB를 추가 확보했다. 이 저장소의 설치 캐시·빌드 scratch·바이트코드 manifest의 원본 경로와 영구 무손실 백업을 보존해 {sum(x['original']-x['archive'] for x in install)/1e6:.1f} MB를 확보했다. 재부팅 뒤 설치 캐시 복원은 `python3 -IB audit/final-20261206/installer_storage.py hydrate`다.")
    recent=a.lines(D/'bytecode-recent.jsonl')
    if recent:
        add(f"Nemotron 수치 대조에서 재생성된 Python 설치 캐시 {sum(v['files'] for v in recent):,}개를 기존 저장소 도구로 무손실 보존해 {sum(v['allocated']-v['archived'] for v in recent)/1e6:.1f} MB를 확보했다. 복원은 `python3 -IB audit/final-20261206/bytecode_recent.py restore`다.")
    traces=a.lines(D/'trace-storage.jsonl')
    if traces:
        add(f"이번 실행의 PhaseCoder 진단 곡선 {sum(r['count'] for r in traces)}개는 원문 바이트 그대로 [zstd 저장소](phase-trace-storage)에 보존했다. 재부팅 뒤 원래 경로 복원은 `python3 -IB audit/final-20261206/phase_trace_storage.py hydrate`다. 개발 입력의 연속된 영 블록을 sparse extent로 바꿔 디스크 블록만 {a.get(D/'dev-zero-extents.json',{}).get('allocated_bytes_released',0):,}바이트 줄였다.")
    storage=list((D/'diarizen-storage').glob('*/*/*.json'))
    if storage:
        add(f"신규 DiariZen side의 중간 배열 {len(storage)}개는 [무손실 저장소](diarizen-storage)에 보존했다. 재부팅 후 `.artifacts/env/community/bin/python -IB audit/final-20261206/c1_storage.py hydrate`로 원래 경로에서 읽는다.")
    add('## 재개 지점')
    add('저장소 루트에서 python3 audit/final-20261206/resume.py JOB --minutes 30 으로 해당 worker를 재개한다. 30분은 별도 승인된 다음 창에 사용할 예시다. 보호기는 메모리·디스크·CUDA 점유를 재확인한다.')
    for arm,stages in data['spatex']['arms'].items():
        if stages:
            stage,v=list(stages.items())[-1]
            add(f"spx6 / {arm}. {v['checkpoint']}, {stage} Adam {v['adam_step']}, optimizer·scheduler·scaler·RNG 저장. {fmt(3600*v['stage_updates']/v['train_seconds'],1)} train update/h.")
    for arm,v in data['phase']['branches'].items():
        add(f"phase6 / {arm}. {v['checkpoint']}, Adam {v['adam_step']}, sampler {v['cursor']}, {fmt(3600*v['updates']/v['train_seconds'],1)} train update/h, 4,000까지 {4000-v['updates']:,}회.")
    for arm,v in data['diversity'].items():
        add(f"spx6 / {arm} 진단. {v['checkpoint']}, Adam {v['adam']}, 대조 종료까지 {max(0,(32 if 'bearing-swap' in arm else 128)-v['updates'])}회. 학습 {fmt(3600*v['updates']/v['train_seconds'] if v['train_seconds'] else None,1)} update/h.")
    for arm,stages in data['spatex']['arms'].items():
        if stages:
            stage,v=list(stages.items())[-1]
            add(f"spx6 / {arm}의 현재 {stage} 단계에서 등록된 최대 1,896회까지 {max(0,1896-v['stage_updates']):,}회가 남았다.")
    add('SPATEX fixed-4 논문 규모 0/125,000. PhaseCoder 1.5M은 기존 103,433회 축소 재학습 및 이번 제한된 분기와 별도로 700,000회 공식 경로가 미착수 상태다.')
    add(f"gemma6. {g['checkpoint'] or '새 checkpoint 미생성'}, Adam {g['updates']}, T1 남은 {max(0,2000-g['updates']):,}회, 전체 남은 {max(0,11000-g['updates']):,}회.")
    if deform['cursor']:
        c=deform['cursor'];add(f"pfix6. 최종 Adam {c['adam_step']:,}, 학습 중 {fmt(3600*c['updates']/c['train_seconds'],1)} update/h. 모델·Adam·3개 난수 상태 및 geometry 단계는 [cursor](phase/geometry-curriculum/cursor.json)에 보존했다.")
    for arm,v in data['phase']['gate4'].items():
        c=v['cursor'];worker="prot6" if arm.startswith("repeat-acoustic") else "pgate6"
        add(f"{worker} / {arm}. 단계 남은 {6000-c['updates']:,}회, 모델·Adam·sampler {v['checkpoint']}, {fmt(3600*c['updates']/c['training_seconds'] if c['training_seconds'] else None,1)} update/h.")
    for name,v in data['phase']['eight_training'].items():
        c=v['cursor']
        add(f"prot6 / {name}. Adam {c['adam']:,}. 샘플러·optimizer 포함 {v['checkpoint']}, 잔여 {2000-c['updates']}회. {fmt(3600*c['updates']/c['training_seconds'] if c['training_seconds'] else None,1)} update/h.")
    for arm,v in data['phase']['paired_geometry'].items():
        c=v['cursor']
        add(f"prot6 / {arm}. Adam {c['adam_step']:,}, 모델·optimizer {v['checkpoint']}, sampler·회전 RNG는 phase/rotation-pairs/{arm}/cursor.json, 남은 {4000-c['updates']:,}회. {fmt(3600*c['updates']/c['train_seconds'] if c['train_seconds'] else None,1)} train update/h.")
    add(f"gemma6 실제 학습 {fmt(3600*g['updates']/g['training_seconds'] if g['training_seconds'] else None,1)} update/h. [checkpoint](gemma/resume.pt)에 LoRA·projector·Adam·RNG·다음 샘플 및 사용한 학습 ID를 보존했다.")
    if lg:
        add(f"prot6 / transition-batch512. Adam {lg['adam']:,}, 모델·optimizer·두 샘플러 [state.npz](phase/transition-batch512/state.npz), 남은 {4000-lg['updates']}회. {fmt(3600*lg['updates']/lg['training_seconds'] if lg['training_seconds'] else None,1)} update/h.")
    pending_commands=[]
    if not (D/'spx-done.json').is_file():pending_commands.append(('SPATEX fixed-4 공통 개발 구간','spx6',60))
    if (any(not (D/'phase/batch512-optimizer'/k/'endpoint.json').is_file() for k in ('moments_zero','paper_lr')) or not (D/'phase/array-frame/endpoint.json').is_file() or not (D/'phase/transition-batch512/endpoint.json').is_file() or not (D/'phase/eight-training/split_pairs/development.json').is_file() or not (D/'phase/registered-gate4/repeat-acoustic-routed/decision.json').is_file() or not (D/'phase/rotation-pairs/done.json').is_file() or any(not (D/'phase/transition-controls'/name/'comparison.json').is_file() for name in ('slower-step','delay-elevation','azimuth-trunk','ramp-elevation-joint','ramp-elevation-routed','ramp-distance-joint','ramp-distance-routed'))) and not any(v['decision'] and v['decision']['passed'] for v in data['phase']['gate4'].values()):
        pending_commands.append(('PhaseCoder 1.5M 잔여 등록 실험','prot6',60))
    if g['updates']<11000:pending_commands.append(('Gemma T1-first','gemma6',180))
    for title,job,mins,done in [('DiCoW B 마지막 batch','tail6',15,(D/'dicow/comparison.json').is_file()),
                                ('SPATEX variable 교차 주입','stft6',20,len(list((D/'stft').glob('*.json')))==3 and (D/'stft-inverse.json').exists()),
                                ('Nemotron 0.32초','nemo6',25,(D/'nemo/comparison.json').is_file()),
                                ('Dixtral 읽기 전용 마운트 후','dix6',20,dix.exists() and dix.stat().st_mtime>=a.START),
                                ('DiariZen 잔여 회의','c1',180,len(meetings)==20),
                                ('Community-1 미분석 녹음','c2',30,(D/'community-exhausted.json').exists())]:
        if not done:pending_commands.append((title,job,mins))
    add('다음 승인 창에서 저장소 루트로부터 실행할 수 있는 미완료 작업별 명령이다.')
    add('\n'.join(['|남은 작업|재개 명령|','|---|---|',*[
        f"|{title}|`python3 -IB audit/final-20261206/resume.py {job} --minutes {mins}`|" for title,job,mins in pending_commands]]))
    k=data['conditions']
    add('## 전체 KPI')
    add(f"126조건 원장 기준 Strict PASS 35/126 → {k['strict']}/{k['total']}, 승인 범위 27/35 → {k['approved_strict']}/{k['approved']}.")
    phase_pass=any(v['decision'] and v['decision']['passed'] for v in data['phase']['gate4'].values())
    add(f"신규 정식 Gate 통과 {int(phase_pass)}건. 등록 논문 benchmark 신규 완료 0건. 대표 공개 inference 8/8, 필수 구성요소 구현 6/8 → 6/8, 승인 범위 Strict READY 4/8, 논문 전체 조건 Strict 0/8 → 0/8. 사후 등록 제외 전체 29/126, 승인 범위 21/35.")
    add('[외부 자산과 기존 38개 condition ID](../../evidence/ACCESS.md) · [사용자 조치가 필요한 항목](../../BLOCKED.md)')
    add('[세부 자원·평가 수치](accounting.json) · [GPU 작업과 종료](dispatch.jsonl) · [모델 프로세스](processes.jsonl) · [조건 원장](../completion-20261203/conditions.csv)')
    return '\n\n'.join(o)+'\n'

if __name__=='__main__':
    if time.time()<a.SAVE:raise RuntimeError('The final-save window has not opened.')
    data=a.gather()
    a.dumps(D/'accounting.json',data)
    report=render(data)
    tmp=D/'FINAL.pending'
    tmp.write_text(report)
    tmp.replace(D/'FINAL.md')
