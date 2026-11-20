"""Reproducible figures for the detailed Korean research report."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def readcsv(path):
    if not path.exists():return []
    def parse(x):
        if x=='':return None
        if x in ['True','False']:return x=='True'
        if x.startswith(('[','{')):
            try:return json.loads(x)
            except ValueError:pass
        try:return float(x)
        except ValueError:return x
    with path.open() as f:return [{k:parse(v) for k,v in r.items()} for r in csv.DictReader(f)]


def mean(rows,key,scale=1):
    values=[float(r[key]) for r in rows if r.get(key) is not None and np.isfinite(float(r[key]))]
    return float(np.mean(values))*scale if values else None


def build(root,prior):
    folder=root/'report/research_figures';folder.mkdir(parents=True,exist_ok=True)
    names=['result_highlights','libricss_official_summary','clean_identity','diarization','community1','sortformer',
        'target_extraction','spatial','realman_localization','text_correction','controlled_error_detection',
        'real_error_detection','audio_language','fusion','fusion_worst_speaker','fusion_pairwise_recovery','temporal_factorial',
        'notsofar_official_asr','wolf_identity','clean_counterfactual']
    data={name:readcsv(prior/'report'/(name+'.csv')) for name in names}
    dependencies=[prior/'report'/(n+'.csv') for n in names]+[root/'tse_amplitude_correction/completion.json',
        root/'audio_format_diagnostic/completion.json',root/'tracking/completion.json',root/'geometry_simulation/completion.json',
        root/'fixed_layout_features/completion.json',root/'physical_speech/completion.json',
        root/'empirical_output_gate/result.json',root/'04_wolf_audio/command.json',root/'guide_slices/completion.json',Path(__file__)]
    signature=hashlib.sha256(str([(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in dependencies if p.exists()]).encode()).hexdigest()
    receipt=folder/'figures.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['signature']==signature and all((folder/(f['id']+'.svg')).exists() for f in saved['figures']):return data,saved['figures']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
    plt.rcParams.update({'font.family':font,'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    figures=[];palette=['#247b9b','#e5a34a','#4e9275','#98649d','#b35a52','#68879a','#676b72','#a38752']
    def save(fig,id,title,caption,source):
        fig.tight_layout()
        for ext in ['svg','png','pdf']:fig.savefig(folder/(id+'.'+ext),bbox_inches='tight',dpi=180)
        plt.close(fig);figures.append(dict(id=id,title=title,caption=caption,source=source))
    def bar(ax,labels,values,ylabel,colors=None):
        ax.bar(np.arange(len(labels)),values,color=colors or palette[:len(labels)],width=.66)
        ax.set_xticks(np.arange(len(labels)),labels);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for i,v in enumerate(values):
            ax.annotate(f'{v:.2f}' if np.isfinite(v) else '산출 불가',(i,v if np.isfinite(v) else 0),xytext=(0,4),textcoords='offset points',ha='center',fontsize=9)
        ax.margins(y=.18)
    rows=data['result_highlights'];h=lambda e,c,m:next(float(r['value']) for r in rows if (r['experiment'],r['condition'],r['metric'])==(e,c,m))
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.1))
    methods=['raw_mono','css_mono','css_mc_mvdr'];labels=['원음 단일 채널','단일 채널 음성 분리','다중 채널 분리 + MVDR']
    bar(axes[0],labels,[h('LibriCSS test',m,'WER (%)') for m in methods],'공식 WER (%) ↓')
    conditions=['0S','0L','10','20','30','40']
    for method,label,color in zip(methods,labels,palette):
        values=[]
        for condition in conditions:
            rr=[r for r in data['libricss_official_summary'] if r['split']=='test' and r['method']==method and str(r['condition']).removesuffix('.0')==condition]
            values.append(100*sum(r['errors'] for r in rr)/sum(r['reference_words'] for r in rr) if rr else np.nan)
        axes[1].plot(conditions,values,'o-',label=label,color=color)
    axes[1].set(xlabel='공식 겹침 조건',ylabel='공식 WER (%) ↓');axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    save(fig,'01_libricss','LibriCSS: 단일 채널과 다중 채널 처리의 전사 오류',
        '공식 test 644개 구간 × 3방법. 오류 수를 전체 정답 단어 수로 나눈 가중 WER. 0S/0L은 겹침 없는 짧은/긴 간격 조건이다. 방법별 동일 구간을 평가했다.',
        'libricss_official_summary.csv, result_highlights.csv')
    fig,ax=plt.subplots(figsize=(9,4.2));durations=[.5,1,2,4,8]
    for k,color in zip([1,2,3],palette):
        values=[]
        for d in durations:
            rr=[r for r in data['clean_identity'] if r['N']==10 and r['K']==k and r['duration']==d and (k==1 or (r['SIR']==0 and r['imposed_overlap']==.4))]
            values.append(mean(rr,'eer',100))
        ax.plot(durations,values,'o-',label=f'동시 음원 K={k}',color=color)
    ax.set(xlabel='평가 음성 길이 (초)',ylabel='EER (%) ↓',xticks=durations);ax.legend();ax.grid(alpha=.2)
    save(fig,'02_identity','화자 임베딩: 짧은 음성과 겹침의 영향',
        '등록 후보 N=10. K=1은 간섭 없음, K=2/3은 SIR=0 dB·합성 간섭 지원 구간 40%. 각 점은 음색 유사도 5분위별 EER의 동일 가중 평균이며 각 분위에 5개 화자 조합을 사용했다. 전체 trial을 합쳐 재계산한 EER와는 다르다.',
        'clean_identity.csv')
    ec=[r for r in data['diarization'] if r['dataset']=='notsofar_test' and r['count']=='unknown']
    co=[r for r in data['community1'] if r['split']=='test' and r['count']=='unknown']
    sf=[r for r in data['sortformer'] if r['split']=='test']
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.2));groups=[ec,co,sf];labels=['ECAPA/AHC','Community-1','SortFormer (4슬롯)'];bottom=np.zeros(3)
    for key,label,color in [('miss','음성 누락',palette[0]),('false_alarm','비음성 오검출',palette[1]),('confusion','화자 혼동',palette[3])]:
        vals=[mean(g,key,100) for g in groups];axes[0].bar(labels,vals,bottom=bottom,label=label,color=color);bottom+=vals
    axes[0].set_ylabel('DER 구성 요소 (%) ↓');axes[0].legend(fontsize=8);axes[0].grid(axis='y',alpha=.2)
    for i,(g,label,color) in enumerate(zip(groups,labels,palette)):
        values=[mean([r for r in g if (r.get('n_speakers',r.get('n_reference_speakers'))<=4)==small],'der',100) for small in [True,False]]
        axes[1].bar(np.arange(2)+(i-1)*.24,values,.23,label=label,color=color)
    axes[1].set_xticks([0,1],['정답 화자 수 ≤4 (195녹음)','정답 화자 수 >4 (191녹음)']);axes[1].set_ylabel('DER (%) ↓');axes[1].legend(fontsize=8);axes[1].grid(axis='y',alpha=.2)
    save(fig,'03_diarization','실제 회의에서의 화자 분할 오류와 모델의 화자 수 한도',
        'NOTSOFAR test 386개 장치 녹음. 왼쪽은 장치 녹음별 DER 구성 요소의 평균. 오른쪽은 동일한 화자 수 집단 안에서 세 모델을 비교한다. ECAPA/Community-1은 화자 수 미제공, SortFormer는 고정 4개 출력 슬롯이다. 0 ms collar, 겹침 포함.',
        'diarization.csv, community1.csv, sortformer.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.1));methods=['speakerbeam','blind_css_enrollment_selection'];labels=['SpeakerBeam','음성 분리 + 등록음 선택']
    present=[[r for r in data['target_extraction'] if r['method']==m and r['target_present']] for m in methods]
    bar(axes[0],labels,[mean(r,'si_sdri') for r in present],'평균 SI-SDR 개선량 (dB) ↑')
    axes[1].boxplot([[r['output_input_power_db'] for r in rr] for rr in present],showfliers=False)
    axes[1].set_xticks([1,2],labels)
    axes[1].set_ylabel('원 출력 / 입력 전력비 (dB)');axes[1].grid(axis='y',alpha=.2)
    save(fig,'04_tse','대상 화자 추출: 파형 복원과 출력 진폭의 구분',
        '대상 화자가 존재하는 각 200조건. SI-SDRi는 배율에 불변인 파형 지표다. 오른쪽 원 출력 전력비는 모델의 보정되지 않은 진폭 차이를 보여주며 대상 검출 성능이 아니다. 이 차이 때문에 기존 raw-output ASR와 절대 에너지 판정은 재평가 대상으로 분리했다.',
        'target_extraction.csv; tse_amplitude_correction/protocol.json')
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.2))
    pairs=[('S0_reference_mic','1ch','원음'),('S3_sc_css','1ch','단일 채널 신경망'),('S4_mc_mask','7ch','다중 채널 마스크'),('S5_mc_mvdr','7ch','마스크 + MVDR'),('delay_sum','16ch','DS·정답 응답'),('oracle_mvdr','16ch','MVDR·정답 정보')]
    groups=[[r for r in data['spatial'] if r['method']==m and r['variant']==v] for m,v,l in pairs]
    bar(axes[0],[p[2] for p in pairs],[mean(g,'si_sdri') for g in groups],'정의 가능한 출력의 평균 SI-SDRi (dB) ↑')
    w=[100*np.mean([r['target_wer']['wer'] for r in g if r.get('target_wer',{}).get('wer') is not None]) for g in groups]
    bar(axes[1],[p[2] for p in pairs],w,'평균 대상 발화 WER (%) ↓')
    for ax in axes:ax.tick_params(axis='x',rotation=25)
    save(fig,'05_spatial','측정 전달응답으로 합성한 혼합의 공간 분리',
        '같은 혼합에서 방법을 비교했다. DS/MVDR의 측정 응답·정답 공분산 접근은 oracle 조건이다. 신경망 분리 출력은 평가 시 정답과 가장 가까운 스트림을 선택하므로 완전한 대상 화자 선택 시스템의 점수가 아니다. 무음 출력의 SI-SDR는 정의되지 않으며 평균의 제외 수를 원표에 유지한다.',
        'spatial.csv')
    variants=['16ch','8ch','4ch','2ch','duplicated_mono_16ch','magnitude_only','phase_perturbed','mismatched_transfer_mapping']
    labels=['16ch','8ch','4ch','2ch','단일 채널 복제','크기만 유지','위상 교란','전달응답 대응 오류']
    fig,ax=plt.subplots(figsize=(10.7,4.3))
    for m,label,color in [('delay_sum','Delay-and-sum',palette[0]),('oracle_mvdr','Oracle MVDR',palette[2])]:
        ax.plot(labels,[mean([r for r in data['spatial'] if r['method']==m and r['variant']==v],'si_sdri') for v in variants],'o-',label=label,color=color)
    ax.set_ylabel('정의 가능한 출력의 평균 SI-SDRi (dB) ↑');ax.tick_params(axis='x',rotation=20);ax.legend();ax.grid(alpha=.2)
    save(fig,'06_ablation','채널 수와 채널 간 관계를 바꾼 대조 실험',
        '분석적 16채널 빔포밍 실험. 실제 독립 센서 16개와 한 채널을 16번 복제한 입력을 구분한다. 위상·전달응답 대응 교란은 입력과 빔포밍에 사용하는 응답 사이의 관계를 바꾼다. 7채널 신경망과 16채널 분석 모델의 용량 차이는 통제되지 않았다.',
        'spatial.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.1));conditions=['official_9ch_framewise','official_9ch_causal_track','full_32ch_framewise','full_32ch_causal_track'];labels=['9ch 프레임별','9ch 시간 추적','32ch 프레임별','32ch 시간 추적']
    for ax,state in zip(axes,['static','moving']):
        values=[]
        for c in conditions:
            rr=[r for r in data['realman_localization'] if r['split']=='test' and r['state']==state and r['condition']==c]
            values.append(sum(r['mae']*r['frames'] for r in rr)/sum(r['frames'] for r in rr))
        bar(ax,labels,values,'프레임 가중 평균 방위각 오차 (°) ↓');ax.set_title('정지 음원' if state=='static' else '이동 음원');ax.tick_params(axis='x',rotation=15)
    save(fig,'07_realman','RealMAN 실제 녹음의 음원 방향 추정',
        '공개 좌표 정답을 사용한 test 두 방의 단일 음원 실측 녹음. 발화별 MAE를 평가 프레임 수로 가중했다. 전체 실험은 val/test 네 방 689녹음이다. 한 음원의 위치 추적 결과이며 다화자 화자 분할이나 현재 UMA-16의 보정 결과가 아니다.',
        'realman_localization.csv')
    contexts=['none','current','neighbors2','neighbors5','shuffled','unrelated','oracle'];labels=['문맥 없음','현재 발화','앞뒤 2발화','앞뒤 5발화','순서 교란','무관 문맥','정답 문맥']
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.2))
    for confidence,color in zip([False,True],palette):
        groups=[[r for r in data['text_correction'] if r['context']==c and r['confidence']==confidence] for c in contexts]
        delta=[100*np.mean([r['wder_after']-r['wder_before'] for r in g if r['wder_after'] is not None and r['wder_before'] is not None]) for g in groups]
        label='신뢰도 제공' if confidence else '신뢰도 미제공'
        axes[0].plot(labels,delta,'o-',color=color,label=label)
        axes[1].plot(labels,[mean(g,'damage_rate',100) for g in groups],'o-',color=color,label=label)
    for ax in axes:ax.tick_params(axis='x',rotation=25);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].axhline(0,color='#555',lw=.7);axes[0].set_ylabel('교정 후 − 전 WDER (퍼센트포인트) ↓');axes[1].set_ylabel('기존 정답 화자 할당의 손상률 (%) ↓')
    save(fig,'08_text_context','텍스트 문맥만으로 화자 할당을 교정한 결과',
        'NOTSOFAR 개발 회의 36개, 회의당 최대 12개 예측 발화, 7문맥 × 신뢰도 제공 여부. 전사와 시간을 고정하고 화자 ID만 수정했다. WDER는 정답과 매칭된 ASR 단어에 대한 지표이며 매칭되지 않은 단어의 오류를 포함하지 않는다.',
        'text_correction.csv, paired_condition_ci.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.1));contexts=['none','correct','shuffled','unrelated'];labels=['문맥 없음','관련 문맥','교란 문맥','무관 문맥']
    for ax,negative in zip(axes,[False,True]):
        values=[]
        for c in contexts:
            rr=[r for r in data['controlled_error_detection'] if r['context']==c and (r['error']=='no_error')==negative]
            if negative:
                valid=[r for r in rr if r['negative_control_false_positive'] is not None]
                values.append(100*sum(r['negative_control_false_positive'] is True for r in valid)/len(valid) if valid else np.nan)
            else:values.append(100*sum(r['localized_detection'] is True for r in rr)/len(rr) if rr else np.nan)
        bar(ax,labels,values,'오검출률 (%) ↓' if negative else '오류 위치 검출률 (%) ↑')
        ax.set_title('오류 없는 음성 전사의 대조군' if negative else '주입한 오류의 종류·위치 검출')
    save(fig,'09_error_detection','누락·화자 오류 탐지와 오류 없는 전사의 오검출',
        '5개 회의 선택 × 6종류 오류 + 오류 없는 대조군 × 4문맥, 총 140응답. 왼쪽은 종류·시간 IoU≥0.5를 만족한 수/전체 오류 주입 요청 수로, 무효 응답도 실패에 포함한다. 오른쪽은 유효한 오류 없는 응답 중 오검출 비율이다. 무효 응답 수는 본문 표에 별도로 제시한다. 검출은 실제 발화 내용의 복구를 의미하지 않는다.',
        'controlled_error_detection.csv')
    fig,ax=plt.subplots(figsize=(10.7,4.2));conditions=['T0_text_only','T1_raw_mono','T2_raw_plus_ASR','T3_beamformed_mono','T4_separated_tracks']
    labels=['ASR → 텍스트 LLM','원음 → ALM','원음 + ASR → ALM','공간 처리 → ALM','분리된 음성 → ALM']
    bar(ax,labels,[h('C3 ALM',c,'cpWER (%)') for c in conditions],'평균 cpWER (%) ↓')
    save(fig,'10_audio_language','오디오 언어 모델의 본 실험: 출력 형식 실패를 포함한 결과',
        'NOTSOFAR 개발 회의 12개 × 4개의 20초 구간. 원래 요구한 화자별 JSON 형식에 응답하지 않은 결과도 삭제하지 않고 점수에 포함했다. 메타데이터 생성·추가 단어 때문에 오류율은 100%를 넘을 수 있다. 이 그래프만으로 모델의 일반적인 음성 인식 능력을 판단할 수 없다.',
        'audio_language.csv; review/audio_schema_correction.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.2));conditions=['None','A','S','L','A+S','A+L','S+L','A+S+L']
    bar(axes[0],conditions,[h('D A/S/L',c,'cpWER (%)') for c in conditions],'평균 cpWER (%) ↓')
    for c,color in zip(conditions,palette):
        rr=[r for r in data['fusion'] if r['condition']==c]
        axes[1].scatter(mean(rr,'seconds'),mean(rr,'cpwer',100),color=color,s=55);axes[1].annotate(c,(mean(rr,'seconds'),mean(rr,'cpwer',100)),xytext=(4,5),textcoords='offset points',fontsize=8)
    axes[1].set(xlabel='20초 입력당 평균 처리 시간 (초)',ylabel='평균 cpWER (%) ↓');axes[1].grid(alpha=.2)
    save(fig,'11_fusion','A/S/L의 8개 조합: 인식 오류와 처리 비용',
        'A=음색 임베딩 기반 화자 정보, S=다중 채널 음성 분리, L=텍스트 문맥에 의한 교정. 동일 개발 회의 12개 × 4구간, 총 48개 입력을 8조건으로 평가했다. 모델 구성과 연산량이 다르므로 정보 종류의 순수한 인과 효과가 아니다. 시간은 공유 호스트의 측정값이다.',
        'fusion.csv, paired_condition_ci.csv')
    fig,ax=plt.subplots(figsize=(10.7,4.2));worst={r['condition']:r for r in data['fusion_worst_speaker']}
    bar(ax,conditions,[100*worst[c]['worst_performance_quintile_mean_wer'] for c in conditions],'오류가 큰 화자 상위 20%의 평균 WER (%) ↓')
    save(fig,'12_worst_speaker','전체 평균에 가려지는 화자별 오류',
        '회의별 화자 중 정답 발화량 50단어 이상인 화자–회의 쌍을 대상으로 했다. 각 조건에서 오류가 큰 상위 20%의 평균이다. 짧게 말한 화자를 무조건 최악 화자로 선택하는 왜곡을 줄이기 위한 기준이며 제외된 화자의 성능을 보장하지 않는다.',
        'fusion_worst_speaker.csv, fusion_speaker_wer.csv')
    fig,axes=plt.subplots(1,3,figsize=(11.6,3.8),sharey=True)
    for ax,n in zip(axes,[4,8,10]):
        for method,label,color in [('raw_unknown','원음 + 임베딩',palette[0]),('P_unknown','분리 + 임베딩',palette[2])]:
            values=[mean([r for r in data['temporal_factorial'] if r['N']==n and r['K']==k and r['condition']==method],'der',100) for k in [1,2,3]]
            ax.plot([1,2,3],values,'o-',label=label,color=color)
        ax.set(title=f'전체 화자 N={n}',xlabel='최대 재생 음원 수 K',xticks=[1,2,3]);ax.grid(alpha=.2)
    axes[0].set_ylabel('설계된 재생 시간 기준 DER (%) ↓');axes[-1].legend(fontsize=8)
    save(fig,'13_temporal','측정 전달응답 합성의 시간축 화자 수 비교',
        '285개 정지 합성 세션. N별 K=1은 5조건, K=2/3은 각각 45조건이며 독립 화자 조합은 5개다. 정답은 설계한 재생 시간 구간이므로 자연 발화의 내부 쉼과 잔향을 사람이 판정한 주석과 다르다. 방향 응답 수가 N보다 적으면 응답을 재사용했다. 새 추적 실험의 자동 VAD 참조와도 정의가 다르다.',
        'temporal_factorial.csv')
    amplitude_path=root/'tse_amplitude_correction/summary.json'
    if amplitude_path.exists():
        rows=json.loads(amplitude_path.read_text());fig,axes=plt.subplots(1,2,figsize=(11.6,4.1))
        labels=['SpeakerBeam','분리 + 등록음 선택'];indices=np.arange(2)
        for offset,key,label,color in [(-.18,'original_mean_target_wer','진폭 처리 전 (정정 대상)',palette[1]),(.18,'normalized_mean_target_wer','동일 진폭 처리 후',palette[0])]:
            axes[0].bar(indices+offset,[r[key]*100 for r in rows],.35,label=label,color=color)
        axes[0].set_xticks(indices,labels);axes[0].set_ylabel('평균 대상 WER (%) ↓');axes[0].legend(fontsize=8);axes[0].grid(axis='y',alpha=.2)
        for r,label,color in zip(rows,labels,palette):
            axes[1].plot([-40,-30,-20,-10],[100*r['absent_projected_energy_positive'][str(t)]/r['absent'] for t in [-40,-30,-20,-10]],'o-',label=label,color=color)
        axes[1].set(xlabel='혼합 투영 후 출력/입력 전력 기준 (dB)',ylabel='대상 부재 조건 중 기준 초과 비율 (%)');axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
        save(fig,'14_tse_corrected','대상 추출: 동일 진폭 처리 후 ASR와 부재 조건의 민감도',
            '원 추출 파형을 변경하지 않고 후속 ASR 입력에 같은 최대 진폭 처리를 적용했다. 각 방법의 대상 존재/부재 조건은 각각 200개다. 오른쪽은 정답 원음을 사용하지 않은 혼합 신호 투영 전력의 사후 민감도 분석이며 보정된 화자 부재 검출 성능이 아니다.',
            'tse_amplitude_correction/summary.json')
        corrected=[json.loads(p.read_text()) for p in (root/'tse_amplitude_correction').glob('*/result.json')]
        corrected=[r for r in corrected if r['target_present']]
        fig,axes=plt.subplots(1,2,figsize=(11.6,4.2))
        for i,(method,label) in enumerate([('speakerbeam','SpeakerBeam'),('blind_css_enrollment_selection','분리 + 등록음 선택')]):
            for k,style in [(2,'-'),(3,'--')]:
                values=[100*np.mean([r['metrics'][method]['normalized_target_wer']['wer'] for r in corrected if r['K']==k and r['SIR']==sir]) for sir in [-10,-5,0,5,10]]
                axes[0].plot([-10,-5,0,5,10],values,'o'+style,color=palette[i],label=f'{label}, K={k}')
            values=[100*np.mean([r['metrics'][method]['normalized_target_wer']['wer'] for r in corrected if r['enrollment_seconds']==seconds]) for seconds in [1,3,5,10]]
            axes[1].plot([1,3,5,10],values,'o-',color=palette[i],label=label)
        axes[0].set(xlabel='대상 대 간섭 SIR (dB)',ylabel='진폭 처리 후 평균 대상 WER (%) ↓',xticks=[-10,-5,0,5,10])
        axes[1].set(xlabel='등록 음성 길이 (초)',ylabel='진폭 처리 후 평균 대상 WER (%) ↓',xticks=[1,3,5,10])
        for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
        save(fig,'21_tse_factors','간섭 음량·음원 수·등록 길이에 따른 대상 추출의 전사 오류',
            '대상 존재 200조건: 5화자 조합 × 2음원 수 × 5 SIR × 4등록 길이. 왼쪽은 등록 길이와 조합, 오른쪽은 SIR·음원 수와 조합을 평균했다. 두 방법에 같은 최대 진폭 처리를 적용한 후 동일 ASR로 재평가했다. K=3은 SpeakerBeam 예제 모델의 2음원 학습 조건을 벗어난 시험이다.',
            'tse_amplitude_correction/*/result.json')
    tracking_path=root/'tracking/completion.json'
    if tracking_path.exists() and json.loads(tracking_path.read_text()).get('completed')==585:
        records=[json.loads(p.read_text()) for p in (root/'tracking').glob('*/result.json')]
        groups=[('angle_similarity','static','2음원 정지'),('angle_similarity','moving','2음원 이동'),('angle_similarity','crossing','2음원 교차'),('many_speaker_tracking','moving','다수 화자 이동'),('many_speaker_tracking','crossing','다수 화자 교차')]
        methods=[('raw_unknown','원음 + 임베딩'),('P_unknown','분리 후 음색 연결(P)'),('Q7_unknown','방향 후 음색 연결(Q7)'),('Q16_unknown','방향 후 음색 연결(Q16)')]
        fig,ax=plt.subplots(figsize=(11.6,4.5))
        for i,(method,label) in enumerate(methods):
            values=[100*np.mean([r['conditions'][method]['der'] for r in records if r['case']['family']==family and r['case']['motion']==motion]) for family,motion,_ in groups]
            ax.bar(np.arange(5)+(i-1.5)*.2,values,.19,label=label,color=palette[i])
        ax.set_xticks(np.arange(5),[g[2] for g in groups]);ax.set_ylabel('평균 DER (%) ↓');ax.legend(fontsize=8,ncol=2);ax.grid(axis='y',alpha=.2)
        save(fig,'15_tracking','생성된 이동·교차 조건에서 음색과 방향의 결합 방식 비교',
            '585개 합성 조건. 두 음원 정지 375, 이동 75, 교차 75, 다수 화자 이동/교차 각각 30조건. 화자 조합은 두 음원 25개, 다수 화자 5개다. 전역 화자 수를 제공하지 않은 조건만 표시했다. 명목 센서 좌표·1차 반사 합성이며 실제 UMA-16 이동 녹음이 아니다.',
            'tracking/metrics.csv, tracking/paired_ci.json')
    geometry_path=root/'geometry_simulation/completion.json'
    if geometry_path.exists() and json.loads(geometry_path.read_text()).get('completed')==600:
        records=[json.loads(p.read_text()) for p in (root/'geometry_simulation').glob('*/result.json')]
        fig,axes=plt.subplots(1,2,figsize=(11.6,4.1))
        for ax,motion in zip(axes,['static','moving']):
            for method,label,color in [('plane_wave_framewise','평면파·프레임별',palette[0]),('spherical_wave_framewise','구면파·프레임별',palette[1]),('plane_wave_causal','평면파·시간 추적',palette[2]),('spherical_wave_causal','구면파·시간 추적',palette[3])]:
                values=[np.mean([r['conditions'][method]['mae'] for r in records if r['case']['motion']==motion and r['case']['distance']==distance]) for distance in [.3,1.,2.]]
                ax.plot([.3,1.,2.],values,'o-',label=label,color=color)
            ax.set(title='정지 음원' if motion=='static' else '이동 음원',xlabel='생성 거리 (m)',ylabel='조건별 평균 방위각 MAE (°) ↓',xticks=[.3,1,2]);ax.legend(fontsize=8);ax.grid(alpha=.2)
        save(fig,'16_geometry','근거리·원거리 파동 가정과 시간 추적의 민감도',
            '600개 합성 조건: 5화자 × 2방 × 3거리 × 10각도 × 정지/이동. 조건별 평균 오차를 동일 가중했다. 거리 격자에 실제 생성 거리가 포함되며 연속 거리 추정 성능이나 현장 실측 오차가 아니다.',
            'geometry_simulation/metrics.csv')
    diagnostic_path=root/'audio_format_diagnostic/summary.json'
    if diagnostic_path.exists():
        rows=json.loads(diagnostic_path.read_text());fig,ax=plt.subplots(figsize=(10.7,4.2));datasets=['notsofar','wolf','clean_synthetic']
        for i,(condition,label) in enumerate([('primary_strict_turn_schema','본 화자별 전사 형식'),('official_plain','일반 전사 질문'),('single_text_json','단일 전사 필드 JSON')]):
            values=[100*next(r['mean_lexical_word_recall'] for r in rows if r['dataset']==d and r['condition']==condition) for d in datasets]
            ax.bar(np.arange(3)+(i-1)*.25,values,.24,label=label,color=palette[i])
        ax.set_xticks(np.arange(3),['NOTSOFAR (12)','WOLF·자동 참조 (14)','정답 원음 합성 (15)']);ax.set_ylabel('정답 어휘 재현율 평균 (%) ↑');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
        save(fig,'17_format','ALM의 출력 요청 형식을 바꾼 사후 비교',
            '동일한 기존 개발 음원 41개, 추가 응답 82개. 정답과 출력의 단어 다중집합 일치만 측정하며 단어 순서·화자·시간의 정확도는 평가하지 않는다. WOLF 참조는 미검증 자동 전사다. 본 C3 점수를 대체하거나 미사용 평가 자료의 성능으로 주장하지 않는다.',
            'audio_format_diagnostic/summary.json')
    wolf=readcsv(root/'report/wolf_audio_provisional.csv')
    if len(wolf)==392:
        conditions=['T0_text_only','T1_raw_mono','T2_raw_plus_ASR','T3_beamformed_mono','T4_separated_tracks','misleading_hint','oracle_transcript']
        labels=['ASR→텍스트','원음','원음+ASR','공간 처리','분리 3출력','잘못된 힌트','자동 참조 힌트']
        # Keep the unverified reference prominent in the figure itself.
        fig,ax=plt.subplots(figsize=(11.6,4.1));values=[mean([r for r in wolf if r['condition']==c],'cpwer',100) for c in conditions]
        if all(v is not None for v in values):
            bar(ax,labels,values,'자동 참조와의 평균 cpWER (%) ↓')
            ax.set_title('WOLF: 미검증 헤드셋 자동 전사와의 비교 — 공식 정확도 아님',fontsize=11,color='#9a4c30')
            save(fig,'18_wolf','WOLF 오디오 언어 모델의 잠정 점수 분포',
                '14녹음 × 4구간 = 56입력, 7조건. 헤드셋 자동 전사는 누설과 인식 오류를 포함할 수 있다. 낮은 점수가 사람 발화의 더 정확한 복원을 뜻한다고 단정할 수 없으며, 자동 참조 힌트는 사람 정답 제공 조건이 아니다.',
                'report/wolf_audio_provisional.csv')
        else:plt.close(fig)
    gatepath=root/'empirical_output_gate/result.json'
    if gatepath.exists():
        gate=json.loads(gatepath.read_text());fig,axes=plt.subplots(1,2,figsize=(11.6,4.1));indices=np.arange(10)
        for i,(kind,label) in enumerate([('sequential','순차 재생'),('simultaneous','10개 동시 재생')]):
            ratio=[min(r[kind]['normalized_multichannel_correlation'])/r[kind]['threshold'] for r in gate['rows']]
            residual=[abs(r[kind]['heldout_timing_residual_seconds'])*1000 for r in gate['rows']]
            axes[0].bar(indices+(i-.5)*.36,ratio,.35,label=label,color=palette[i])
            axes[1].bar(indices+(i-.5)*.36,residual,.35,label=label,color=palette[i])
        axes[0].axhline(1,color='#a33',ls='--',label='검출 기준');axes[1].axhline(4,color='#a33',ls='--',label='4 ms 기준')
        for ax in axes:ax.set_xticks(indices);ax.set_xlabel('USB 열거 번호 (도식 번호와 다름)');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
        axes[0].set_ylabel('반복 중 최소 상관 / 검출 기준값');axes[1].set_ylabel('별도 반복의 도착 시간 잔차 절대값 (ms)')
        save(fig,'19_playback','현장 식별 신호 재생의 검출 및 시간 안정성',
            '번호 0–9는 이번 USB 열거 순서이며 개략도의 번호나 측정 각도가 아니다. 검출 비율은 1 초과, 시간 잔차는 4 ms 미만이 필요하다. 검출되지 않은 신호의 시간 잔차는 선택된 상관 최대점의 불일치이며 실제 장치 시계의 정밀도 추정값으로 해석하지 않는다.',
            'empirical_output_gate/result.json')
    slicepath=root/'guide_slices/summary.json'
    if slicepath.exists() and json.loads(slicepath.read_text()).get('recording_conditions')==2575:
        summary=json.loads(slicepath.read_text())['time_slices'];fig,axes=plt.subplots(1,2,figsize=(11.6,4.2))
        durationbins=['(0,0.5]','(0.5,1]','(1,2]','(2,4]','(4,8]','(8,inf]']
        for i,(model,count,label) in enumerate([('ECAPA','unknown','ECAPA/AHC'),('Community1','unknown','Community-1'),('SortFormer','fixed_4_slots','SortFormer (4슬롯)')]):
            rr=[r for r in summary if r['split']=='test' and r['model']==model and r['count']==count]
            krows=sorted([r for r in rr if r['slice']=='instantaneous_active_speakers' and int(r['value'])>0],key=lambda r:int(r['value']))
            axes[0].plot([int(r['value']) for r in krows],[r['der']*100 for r in krows],'o-',color=palette[i],label=label)
            lookup={r['value']:r.get('attribution_recall') for r in rr if r['slice']=='reference_utterance_duration'}
            axes[1].plot(range(6),[100*lookup[x] if lookup.get(x) is not None else np.nan for x in durationbins],'o-',color=palette[i],label=label)
        axes[0].set(xlabel='실제 순간 활성 화자 수 K(t)',ylabel='정답 화자 시간 가중 DER (%) ↓')
        axes[1].set_xticks(range(6),['≤0.5','0.5–1','1–2','2–4','4–8','>8']);axes[1].set(xlabel='정답 발화 길이 (초)',ylabel='올바르게 할당된 정답 화자 시간 (%) ↑')
        for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
        save(fig,'20_diarization_slices','실제 회의의 순간 동시 발화와 발화 길이에 따른 오류',
            'NOTSOFAR test 386개 장치 녹음. 각 녹음 전체에서 결정한 화자 대응을 그대로 적용했다. 왼쪽은 각 K 구간의 오류 시간을 합산한 화자 시간 가중 DER, 오른쪽은 발화 길이별 정답 화자 시간 재현율이다. 오른쪽은 DER가 아니며 잘못 추가된 시간의 벌점은 포함하지 않는다. 서로 다른 지표를 직접 빼거나 같은 오류율로 해석하지 않는다.',
            'guide_slices/summary.json, guide_slices/time_slices.csv')
    # Preserve existing requested figure families as supplementary figures.
    receipt.write_text(json.dumps(dict(signature=signature,figures=figures),ensure_ascii=False,indent=2)+'\n')
    return data,figures
