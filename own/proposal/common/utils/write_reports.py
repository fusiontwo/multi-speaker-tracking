"""Render Korean study reports from the scored run. Invoke again after new journal rows arrive."""
import datetime,os,sys
from pathlib import Path
from report_content import studies
from report_updates import add_measured_findings
from study import *
def table(frame,cols=None,limit=None):
    frame=frame[cols] if cols else frame
    if limit:frame=frame.head(limit)
    def string(v):
        if pd.isna(v):return '—'
        if isinstance(v,(float,np.floating)):return f'{v:.2f}'
        return str(v).replace('|','／').replace('\n',' ')
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(map(string,row))+' |' for row in frame.itertuples(index=False,name=None))
def read(i,file):return pd.read_csv(out(i)/file)
def link(p,label=None):return f'[{label or p.name}]({p})'
def write(path,s):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.md.partial');tmp.write_text(s.strip()+'\n');tmp.replace(path)
def get(m,i,cond):
    return read(i,m).query(cond).iloc[0]
states=pd.read_csv(RUN/'experiment_status.csv',keep_default_na=False).set_index('experiment_id')
base=read(0,'independent_metrics.csv');short=read(8,'short_vs_long.csv');recovery=read(7,'recovery.csv')
timing=read(14,'notsofar_pareto.csv');fusion=read(11,'policy_metrics.csv');rel=read(10,'metrics.csv')
cross=read(8,'metrics.csv');dsp=read(12,'summary.csv');oracle=read(7,'oracle.csv')
physical=read(13,'summary.csv');cal=read(4,'adjusted_associations.csv')
now=datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
closed=(RUN/'closed.json').exists();stamp=('마감 결과' if closed else '진행 중 집계')+' · '+now+' · '+RID
ami=short[(short.dataset=='AMI')&(short.model=='Acoustic')].iloc[0]
def statrow(z,label):return f"{label} {z.delta_pp:.2f}%p [{z.low:.2f}, {z.high:.2f}]"
evidence=[
'세 코퍼스에서 0.75초 이하 발화의 ECAPA 오류율이 나머지보다 높았다. 회의 단위 95% CI를 포함한 차이는 NOTSOFAR 19.99%p [13.24, 26.81], '+statrow(ami,'AMI')+', ICSI 42.97%p [23.94, 61.12]다. 37개 회의의 동일한 긴 발화 175개에서도 0.25초로 자르면 음성 오류가 42.29% [35.68, 49.17]였다. 4초 crop의 오류는 0%였다. 같은 원 파형에서 WeSpeaker ResNet34의 짧은 발화 대 나머지 차이도 22.09%p [13.26, 30.93]였다.',
'S/V 공동 실패는 13개였고 두 LLM 중 하나 이상이 5개를 맞혔다. Qwen만 0개, Astra만 2개, 양쪽 모두 3개였다. S/V의 오류 독립 기대치는 5.34개, 회의 내 오류 수를 고정한 기대치는 7.46개였다. 관찰된 13개에 대한 Holm 보정 p는 0.019다. 언어 예측 쌍을 회의 내 섞었을 때 L 적중 기대치는 6.68개여서, 실제 5개가 우연 수준을 넘었다는 근거는 없다. 같은 단일 채널의 WeSpeaker가 13개 중 6개를 복구했고, 세 모델이 모두 틀린 7개에서 L이 맞힌 것은 1개였다.',
'공식 평가 616개에서 ECAPA 실패 예측 AUROC는 0.938 [0.916, 0.966], Spatial은 0.764 [0.628, 0.894]였다. 신뢰도 가중 S/V는 ECAPA의 오류 31개 중 13개를 복구하고 1개를 새로 틀려 19개가 됐다. 순개선은 1.95%p [0.71, 3.62]다. 균등 S/V는 18개를 틀렸다. 음성 인코더 두 개의 23오류에 Spatial을 더하면 15개였다(10개 복구·2개 신규, +1.30%p [0.28, 2.72], 7개 비교 Holm p=0.383).',
'평가 지표에 따라 언어 모호성 효과의 부호가 바뀌었다. Qwen의 모호 그룹 대 전체 DER 차이는 회의 전체의 화자 순열을 고정하면 +0.81%p [−2.76, 4.09], 그룹 안에서 순열을 다시 맞추면 −4.41%p [−8.39, −1.21]였다. 같은 발화에서 모호 그룹 대 나머지의 고정 ID SAE 차이는 +8.44%p [1.16, 14.69]였다.',
'자연 평가 616개에서 분산 4채널에서 7채널로 바꾸면 141개를 복구하고 36개를 새로 틀려 순개선 17.05%p [7.17, 28.14]였다. 0.25초 게이트가 같은 결정을 내린 상태에서 기존 4채널의 과거를 유지하고, 추가 3채널의 과거만 더하면 17개를 복구하고 2개 오류를 만들어 2.44%p [0.28, 5.06] 개선했다. 버퍼가 있어도 106개를 틀려 고정 6채널의 78개보다 많았다. 실물 UMA A2의 고정 좌석 402개 구간은 분산 2·16채널 모두 오류 0개였다.'
]
if (out(11)/'selective_astra/thirteen_context_contrasts.csv').is_file():
    diag=read(11,'selective_astra/thirteen_context_contrasts.csv').set_index('cohort')
    r=diag.loc['all S/V misses'];w=diag.loc['also WeSpeaker miss']
    evidence[1]+=f" 별도의 전체 과거 요청에서는 Astra가 13개 중 {int(r.full_correct)}개, WeSpeaker까지 틀린 7개 중 {int(w.full_correct)}개를 맞혔다. 10턴과 짝지은 정확검정 p={r.paired_exact_p:.2f}다."
if (out(3)/'astra_official_contrasts.csv').is_file():
    acx=read(3,'astra_official_contrasts.csv').query("condition=='full' and unit=='meeting'").iloc[0]
    evidence[3]+=f" 별도의 공식 평가 34발화에서 Astra는 직전 10턴을 주면 {int(acx.baseline_errors)}개, 전체 과거를 주면 {int(acx.errors)}개를 틀렸다. 순개선 {acx.gain:.2f}%p [{acx.low:.2f}, {acx.high:.2f}], 다섯 비교 Holm p={acx.holm_five:.3f}다."
gated=read(11,'selective_astra/metrics.csv') if (out(11)/'selective_astra/calls_complete.json').exists() else pd.DataFrame()
gate_note=''
if len(gated):
    ga=gated[(gated.cohort=='official')&(gated.gate=='disagree')].iloc[0]
    gc=gated[(gated.cohort.str.startswith('official excluding'))&(gated.gate=='disagree')].iloc[0]
    gate_note=f"실제 불일치 {int(ga.calls)}개에서 두 후보 Astra는 {int(ga.recovered)}개 복구·{int(ga.introduced)}개 신규 오류였다. 균등 S/V 대비 {ga.gain:+.2f}%p [{ga.low:.2f}, {ga.high:.2f}]. 문맥 탐색 34개를 제외한 {int(gc.n)}개에서도 {int(gc.recovered)}개 복구·{int(gc.introduced)}개 신규였다."
    evidence[1]+=' '+gate_note
transfer_file=out(12)/'risk_transfer_contrasts.csv'
transfer=pd.read_csv(transfer_file) if transfer_file.exists() else pd.DataFrame()
real_note=''
if len(transfer):
    tm=transfer.query("method=='diarizen' and unit=='meeting' and baseline=='Acoustic' and policy=='acoustic_margin'").iloc[0]
    tu=transfer.query("method=='diarizen' and unit=='meeting' and baseline=='uniform_sv' and policy=='acoustic_margin'").iloc[0]
    tr=transfer.query("method=='diarizen' and unit=='room' and baseline=='Acoustic' and policy=='acoustic_margin'").iloc[0]
    real_note=f"실제 DiariZen {int(tm.meetings)}회의 {int(tm.segments):,}구간에서 같은 음성 margin 게이트는 공간을 {int(tm.logical_spatial_calls):,}회 요청해 음성 단독 대비 DER을 {tm.der_gain:.2f}%p [{tm.low:.2f}, {tm.high:.2f}] 줄였다. 균등 S/V 대비 {tu.der_gain:+.2f}%p [{tu.low:.2f}, {tu.high:.2f}]였다."
    evidence[2]+=' '+real_note
short_exec=[
    f"원 주석 58,428개(237회) 중 등록·비중첩 조건을 통과한 902개(47회)를 대조했다. 공식 평가 split은 616개(34회)다. 다섯 원본 예측의 평가 키, 네 주 모델의 6개 오류 교집합, 기존 DER·cpWER를 독립 재계산했다.",
    "**짧은 발화.** 0.75초 이하의 ECAPA 오류율은 나머지보다 NOTSOFAR +19.99%p [13.24, 26.81], AMI +26.65%p [15.46, 37.57], ICSI +42.97%p [23.94, 61.12] 높았다. 같은 원음 175개의 0.25초·4초 crop 오류는 42.29%·0%였다.",
    "**언어 정보.** 기존 10턴에서 공간·음성이 함께 틀린 13개 중 Qwen만 0개, Astra만 2개, 양쪽 모두 3개를 맞혔다. 회의 내 무작위 기대는 합계 6.68개였다. 전체 과거 Astra의 적중은 7/13이었다(10턴 대비 p=0.50). "+(f"실제 S/V 불일치 {int(ga.calls)}회에 호출하면 {int(ga.recovered)}개를 고치고 {int(ga.introduced)}개를 새로 틀렸다." if len(gated) else ""),
    "**평가 방식.** Qwen의 언어 모호 그룹 대 전체 DER 변화는 회의 전체 화자 순열을 고정하면 +0.81%p [−2.76, 4.09], 그룹마다 순열을 다시 맞추면 −4.41%p [−8.39, −1.21]였다. 별도 공식 34개에서 Astra는 10턴 15오류, 전체 과거 6오류였다(다섯 비교 Holm p=0.059).",
    "**실패 예측과 복구.** 공식 평가에서 ECAPA·Spatial의 오류 예측 AUROC는 각각 0.938 [0.916, 0.966]·0.764 [0.628, 0.894]였다. 균등 S/V는 ECAPA 31오류를 18개로 줄였다. 기존에 제외됐던 28회 329개에서도 39복구·6신규였다(9개 방 CI +2.76~15.79%p). 두 평가 집합은 방과 화자 명단을 공유한다.",
    "**채널과 비용.** 공식 평가에서 추가 3채널의 초기 신호를 저장하면 동일 요청에서 17복구·2신규였다(+2.44%p [0.28, 5.06]). 버퍼 사용 후 오류 106개는 고정 6채널의 78개보다 많았다. 측정 범위는 소프트웨어 처리다.",
    "**연구 방향.** 음성 점수로 선별한 42번의 공간 호출은 8개를 순복구했다. 같은 회의별 호출 수를 무작위로 배정하면 기대는 2.00개였다(p=0.0049). 정답 구간에서 유리했던 1초 길이 규칙의 DER 이득은 실제 ASR 경계에서 재현되지 않았다(−0.04%p [−0.36, 0.25]). 다음 검증 대상은 실제 분할·이동 환경의 순복구와 지연이다."
]
if real_note:short_exec[-1]+=' '+real_note
write(REPORT/'EXECUTIVE_SUMMARY.md','# 화자 귀속 예비 실험\n\n'+stamp+'\n\n'+'\n\n'.join(short_exec)+'\n\n'+link(REPORT/'FULL_EXPERIMENT_REPORT.md','실험별 결과와 한계')+' · '+link(REPORT/'FIGURE_INDEX.md','그림 및 원자료'))
master=ROOT/'common/manifests'/RID;inv=read(1,'meeting_inventory.csv')
methods=json.loads((ROOT/'evaluation/linguistic_proxy/method.json').read_text())
write(REPORT/'DATASET_AND_PROTOCOL.md',f"""# 데이터와 평가 규약

{stamp}

## 모집단과 실제 표본

{table(inv.groupby(['split','version']).agg(annotated_meetings=('meeting_id','size'),present_arrays=('available_channels',lambda x:x.eq(7).sum()),evaluated_meetings=('evaluation',lambda x:x.gt(0).sum()),targets=('evaluation','sum')).reset_index())}

{table(read(1,'recording_coverage.csv'))}

공식 메타데이터 237개의 녹음 길이 합은 24.477시간이다. 로컬 원거리 WAV 헤더가 있는 142개의 합은 14.666시간이며 해당 142개 모두에서 공식 길이와 헤더가 일치했다. 나머지 95개의 길이는 공식 메타데이터 값이다. 전사 경계의 시작–끝 범위는 별도 열이다. 공식 메타데이터 출처 474개(회의·장치)를 대조했고 누락된 작은 JSON 총 328,338바이트는 고정 revision의 Git blob OID를 확인해 추가했다. 전체에서 65/237회, A에서는 19/47회가 #NaturalMeeting 태그를 갖는다. 나머지에는 걷기·백채널 등 지정 상황이 포함된다. 26개 익명 이름, 1,191개의 회의별 참가자 인스턴스, 902개 평가에서 발언한 138개 회의별 화자를 구분한다. 평가 회의 전체 roster는 201개 인스턴스다. 데이터 카드와 배열 구현을 확인했다. [NOTSOFAR 기록](https://huggingface.co/datasets/microsoft/NOTSOFAR/blob/ba8fd0f034ce185fe4d24f47e53b4b8194795f07/README.md) · [마이크 좌표](https://github.com/microsoft/NOTSOFAR1-Challenge/blob/6f58e08b008f7530ba4141f0aeb02447c70b6fd7/utils/mic_array_model.py)

## 원본에서 902개까지

{table(read(1,'flow.csv'))}

{table(read(1,'exclusions.csv'))}

분자·분모의 시간은 주석 발화 길이의 합이다. 중첩에서 화자-초는 벽시간보다 커질 수 있다. 원본 JSON 순번으로 발화 ID를 복원했다. 빈 문자열 및 백채널 태그 단독 전사를 제거하고, 유효 발화 중 하나라도 교차하는 구간은 같은 화자의 교차까지 포함해서 제외했다. 별도 최소 길이 필터는 없다. 모든 참가자에게 선행 예시 3개가 있어야 하며 마지막 등록이 끝난 뒤 시작한 발화만 남겼다. 등록 가능한 49개 회의에서 627개를 등록했고, 표적이 남은 47개 회의의 등록은 총 603개다.

평가 회의 내부의 낮은 발언빈도 사분위에서는 53명 중 36명(67.9%), 높은 사분위에서는 49명 중 40명(81.6%)에게 표적이 남았다. 전체 237회의 사분위 순위는 다르다. 화자 소외의 인과 효과를 이 단면 자료에서 추정할 수 없다. 에너지는 음성이 주석되지 않은 프레임을 배경으로 사용한 오프라인 SNR 추정치다. 선택 밖 발화의 등록 모호성은 등록 프로필이 정의된 경우에만 의미가 있다. v2 master에는 분리한 이진 proxy, 연속 엔트로피, 점수 정의 가능 여부와 공식 상황 태그를 저장한다. {link(out(1)/'speaker_selection_quartiles.csv','화자별 선택률')} · {link(out(1)/'distribution.csv','전체–선정 분포')}

| 규약 | 모집단과 입력 | 평가 해석 |
|---|---|---|
| A | 세 split의 기존 902개·47회의 정답 구간/전사, 화자당 선행 세 예시 | 제안서의 controlled 비교 |
| B | 공식 eval 전체 129개 회의에 같은 규칙을 재적용해 34개·616개 | A에 포함된 공식 평가 표본 |
| C | 같은 공식 split, 화자마다 앞선 깨끗한 예시 한 개, 62개·1,272개 | B와 같은 616개, 추가 656개를 별도 비교 |
| D | 47개 녹음에서 등록 끝부터 녹음 끝까지, 실제 겹침과 비음성 포함 | 검출·ASR·귀속의 end-to-end 시간 평가 |

## 입력 분리와 평가

{link(master/'master_evaluation_only_v2.csv','연속 점수·공식 메타데이터를 추가한 58,428행 master')}와 {link(master/'master_evaluation_only.csv','원 추출 재구성 master')}에는 GT·제외 사유가 있다. L 추론 파일에는 불투명 키, 전사와 선행 무라벨 문맥, S/V 추론 파일에는 불투명 녹음·발화 키와 시각을 담았다. 등록 단계에서만 후보 문자를 준다. 음파는 장치 공통 경로 resolver에서 읽는다. 실제 개인 이름·GT·취약 조건을 추론 입력으로 쓰지 않았다. E03의 truth-injected 후보와 E12의 oracle 전사·구간은 명시적인 진단 조건이다. {link(master,'추론 manifest와 평가 키')}

Qwen 30B와 Astra, Spatial, Acoustic 순서로 표시한다. Spatial은 mc_plaza_0의 중심 1개와 4.25 cm 반경 링 6개 및 등록 DOA를 사용한다. Acoustic은 채널 0과 정규화한 192차원 ECAPA 중심벡터를 사용한다. 텍스트 민감도는 {methods['encoders']['minilm'][0]}와 {methods['encoders']['mpnet'][0]}로 계산했다. 256토큰 내 인과 문맥에서 표적 토큰을 mean-pool 후 정규화한다. 등록 예시의 개별 cosine 두 개를 평균한다. {link(out(0)/'baseline_audit_report.md','원 모델별 경로와 옵션')}

고정 ID SAE는 오류 발화 수/평가 발화 수다. 잘못된 출력도 오류다. DER은 collar 0으로 시간 가중하며 A에서는 주어진 비중첩 구간, D에서는 전체 UEM과 중첩을 채점한다. 회의와 subset별 최적 매핑, 전체 회의 매핑을 유지하는 조건별 DER, 등록 ID 시간 오류를 각각 저장했다. cpWER은 화자별 연결 단어열의 최소 편집 비용 순열이다. A는 정답 전사 재배정, D는 실제 ASR 또는 표기된 oracle 조건이다. 95% CI는 회의를 함께 재표집한다(시드 20261203, 일반적으로 10,000회). AUROC/AP는 1,200회, UMA는 원발화 단위 표집이다. 재생 횟수는 독립 회의 수에 더하지 않는다.

AMI는 수동 주석 1.6.2와 Edinburgh 8채널 Array1의 순서·10 cm 반경을 사용한다. 완전 배열은 ES2004a와 ES2008a에서 확보했다. 다른 AMI 및 ICSI 원거리 단일 채널의 음성·언어 분모는 별도다. WOLF 6의 공식 수동 활동 주석은 8인·1분이며 단어 전사가 없다. 배포 문서의 시간 범위와 MLF 숫자가 80초 달라 독립 헤드셋 두 그룹에서 두 시계를 대조했다. 33개 수동 구간 중 무교차 10개를 확인했다. 수동 주석만으로 선행 3-shot 평가 표적은 0개다. 별도로 과거 헤드셋 추정 등록을 만든 WOLF 실험은 이 10개에 한정한다. [AMI 녹음실](https://groups.inf.ed.ac.uk/ami/corpus/meetingrooms.shtml) · [AMI 배포](https://groups.inf.ed.ac.uk/ami/download/) · [WOLF 배포](https://www.idiap.ch/en/dataset/wolf) · [WOLF 주석 원 논문](https://publications.idiap.ch/index.php/publications/show/1914)

## 재현

저장소 루트에서 `python common/utils/reproduce.py E07`로 원 예측에서 오류표를 재계산한다. 각 실험 README는 사용 환경, 선행 산출물과 실행 명령을 제공한다. 자료·체크포인트는 로컬 캐시를 참조한다. 밤샘 실행의 환경·해시, 자원 제약과 재부팅 후 검증 기록을 보존했다. {link(RUN/'environment','환경과 SHA-256')} · {link(RUN/'configs/plan.json','실험 규약')}
""")
fixed=[
'902개 모두에서 4개 주요 모델의 오류 수는 Qwen 595, Astra 360, Spatial 107, Acoustic 45였다. 기존 4B는 630개다. 여섯 교집합과 원 DER·cpWER가 모두 일치했다.',
'58,428개 원 구간 중 902개(1.54%)가 남았다. B와 같은 616개를 C의 1-shot 등록으로 바꾸면 음성 오류가 5.52%p [2.66, 8.63] 증가했다. 추가된 656개에서 C의 음성 오류율은 15.40%다.',
'같은 A902에서 ECAPA의 seed 평균 SAE는 1·2·3개와 가능한 전체에서 12.38·6.43·5.21·3.99%였다. 5·10개가 불가능한 A의 구조를 확인했다. 외부 고용량 패널에서 AMI 9개/1회, ICSI 60개/2회가 10개를 충족했다. ICSI 동일 60개에서 1·3·5·10개를 사용한 ECAPA SAE는 43.33·39.44·37.22·37.22%였다. 독립 회의가 두 개라 포화를 단정하기 어렵다.',
'기존 원 문맥 10개의 입력 해시를 대조했다. 실제 S/V 상위 두 후보의 정답 포함률은 공식 평가 98.05% [96.69, 99.13]. 아래 표에서 독립적으로 완료한 키, 실제 토큰 수 및 같은 키의 원 모델 차이를 볼 수 있다.',
'902개에서 두 인코더의 원 후보 집합이 모두 일치하고 547개가 이진 proxy 양성이다. 같은 가중치로 다시 인코딩한 최대 절대 cosine 차이는 0.00000090 미만이다. 길이 10단어 이상인 proxy 양성도 195개였다. Qwen의 entropy 회귀계수는 15.94%p [−7.75, 39.62], Astra는 12.26%p [−9.53, 34.05]다.',
'Spatial SAE는 ≤15° 사후 그룹의 107개에서 33.64%, 나머지 795개에서 8.93%로 차이 24.71%p [5.54, 40.10]다. 42개 회의 84개 음원에서 교환한 시뮬레이션은 고정 좌석 ID가 100% 틀리고 교환 전 0%였다. 실제 WalkAndTalk 지정 회의에서 이름이 명시된 참여자는 8/11개 오류(2회), 나머지는 0/20개(3회)였다. 지정 태그는 순간 위치 정답이 아니다.',
evidence[0],
evidence[1]+' S→V 잠재 복구는 94/107=87.85% [78.57, 93.33], V→S는 32/45=71.11% [54.29, 85.42]다.',
f'AMI 445개/15회의 ECAPA SAE는 31.24%, ICSI 343개/12회는 32.36%였다. AMI 공간은 55개/2회의 27.27%. 두 데이터셋의 자연 짧은 음성 차이는 각각 {ami.delta_pp:.2f}%p, 42.97%p였다.',
'A에서 3–4명은 660개/33회, 5–6명은 230개/13회, 7–8명은 12개/1회다. Qwen SAE는 앞 두 그룹에서 62.58%와 75.65%였다. ICSI 9–10명은 2회의 49개가 있다.',
'세 특징만 사용한 ECAPA 위험 모델의 코퍼스 전이 AUROC는 AMI 0.758 [0.701, 0.815], ICSI 0.813 [0.749, 0.871]였다. ICSI 원 파형 범위 오류 1개는 위험 점수가 정의되지 않는다. 공식 평가에서 입력 텍스트 기반 오류 AUROC는 Qwen 0.430, Astra 0.471, Spatial 0.764, Acoustic 0.938이었다. 오류 양성률 및 AUPRC는 아래 표에 있다. 개발 FPR을 고정한 임계값의 실제 평가 FPR도 저장했다.',
evidence[2]+' '+evidence[3]+' A에서 제외됐던 28개 회의 329개에서 검증 고정 균등 결합은 39개를 복구하고 6개를 새로 틀렸다. 순개선 10.03%p [3.56, 15.40]이다.',
'WebRTC 공통 분할 47회의 공간·음성 DER은 각각 47.80%, 46.30%였다. 표는 확보된 회의 수와 시간 분모를 방법마다 함께 표시한다. 같은 회의에서 실제 ASR 전사를 배정해 cpWER도 계산했다.',
evidence[4]+' 7개 재녹음의 2,814개 테스트 구간-회차에서 단일 채널 ECAPA 564오류, DAS 후 587, MVDR 후 534였다.',
'자연 분산 4/6/7채널은 각각 CPU 2.71/5.16/6.79 ms와 SAE 30.68/12.66/13.64%. 평균 5.73채널의 추가 처리 정책은 6.40 ms와 16.88%로 고정 분산 6채널보다 느리고 오류도 많았다. 같은 CPU 예산의 무작위 fallback 300회 대비 이 정책의 SAE 감소는 4.52%p [−0.82, 10.28]였다. UMA A2 분산 2·16채널은 0.48·21.37 ms였다.'
]
add_measured_findings(fixed,read,out,pd)
samples=[
'902개, 47회, 5개 모델, 2,252.515 화자-초','원 전사 58,428개·237회. A 902, B 616, C 1,272','NOTSOFAR 902개, 47회. 외부 10개 참조 가능 고정 표적 69개',
'원 통제 집합 902개와 모델·조건별 완료 키. Astra는 사전 표집 47개 표적×6조건','902개·47회, 인간용 150개','902개 통제 발화, 직접경로 3,528개·측정 RIR 합성 576개 및 별도 LOCATA·AMI','902개, 통제 crop 175개×6길이×3위치',
'902개, 47회, 4개 모델, 13개 공동 실패','AMI 445개/15회, ICSI 343개/12회, 완전 배열 AMI 55개/2회','A 902개, 외부 788개. 코퍼스별 실제 roster와 평가 가능 모달리티 구분',
'훈련 139개/9회, 개발 147개/4회, 평가 616개/34회','개발 147개/4회, 평가 616개/34회',
'원 녹음 47회, 3회의 언어 패널. 현재 완료한 전체 스트림만 채점','A902 및 1개 ICSI 콘텐츠, 16채널, 8재생. 527개×7회 결정 중 test 402개×7회',
'자연 평가 616개/개발 147개. UMA A2 test 402개/개발 125개']
metric=['SAE, DER, fixed-ID 시간, cpWER','회의·화자·시간 coverage, 선택률, 짝지은 SAE','SAE, coverage, seed 변이','SAE, DER, 입력토큰, 후보 포함률, 원본 대비 차이','SAE·DER·Spearman·AUROC·AUPRC','SAE, 2가지 DER 매핑, 각도 오차','SAE, DER, 원음 대비 paired SAE','교집합/합집합, Jaccard, 방향 복구, oracle SAE·시간','SAE, DER, cpWER, 집합 겹침, coverage','SAE, DER, cpWER, chance 및 Jaccard','AUROC, AUPRC, prevalence, Brier, ECE, risk–coverage, recall/FPR','SAE, DER, 회복/도입/순개선, 호출수','Miss, FA, confusion, DER, 검출 coverage·recall, cpWER','SAE, 시간 오류, 회복·도입·순효과, 실제 접근한 채널 수','SAE, DER, 처리 채널/호출수, CPU·wall·I/O, RTF, RSS']
def selected_table(i):
    if i==0:return base[base.group.eq('All')][['model','n','errors','SAE','DER','fixed_ID_time','cpWER']]
    if i==1:return read(1,'protocol_C_vs_B.csv')
    if i==2:return read(2,'sv_summary.csv')
    if i==3:return read(3,'condition_metrics.csv').query("split=='official_eval'")[['model','condition','n','meetings','sae','fixed_id_time_error','archived_meeting_map_time_error','delta_pp','avg_tokens','invalid']]
    if i==4:return read(4,'associations.csv').query("measure=='entropy'")[['model','n','spearman','auroc','auprc','prevalence']]
    if i==5:return read(5,'angle_bins.csv').query("model=='Spatial'")[['condition','n','meetings','sae','sae_low','sae_high','der','der_fullmap']]
    if i==6:return read(6,'intervention_summary.csv').query("kind=='crop'")[['level','model','n','meetings','sae','low','high','change_pp']]
    if i==7:return read(7,'pairwise.csv')[['a','b','intersection','union','jaccard','expected','stratified_expected','holm_p']]
    if i==8:return cross.query("condition=='All' and cohort=='available'")[['dataset','model','n','meetings','invalid','sae','low','high','der','cpwer']]
    if i==9:return read(9,'coverage.csv').head(6)
    if i==10:return rel.query("split=='eval'")[['model','n','auroc','auroc_low','auroc_high','auprc','prevalence','brier','ece','fpr','recall']]
    if i==11:return fusion[['policy','errors','sae','recovered','new_errors','net_pp','net_low','net_high','language_calls']]
    if i==12:return dsp[['method','model','n_meetings','reference_seconds','der_seconds_pct','miss_pct','false_alarm_pct','confusion_pct','asr_cpwer','cpwer_meetings']]
    if i==13:return physical[physical.strategy.isin(['central_ch1','DAS','MVDR','distributed'])][['k','strategy','unique_windows','replays','errors','sae','fixed_id_time']]
    return timing[timing.policy.isin(['2 distributed','4 distributed','6 distributed','7 distributed','Adaptive 5.5','Adaptive 6'])][['policy','n','errors','sae','der','channels','invocations','cpu_ms','io_ms','rtf']]
extra=[
['provenance.json','speaker_recall.csv','fixed_identity_confusions.csv','meeting_bootstrap.csv','per_meeting.csv','challenging_vs_remaining.csv','baseline_audit_report.md'],
['official_time_coverage.csv','raw_vs_selected_ambiguity.csv','speaker_coverage.csv','speaker_selection_quartiles.csv','meeting_inventory.csv','protocol_C_vs_B.csv'],
['coverage.csv','matched_coverage.csv','language_predictions.csv','external/coverage.csv','external/metrics.csv'],
['astra_official_contrasts.csv','astra_context_fusion.csv','context_model_interaction.csv','original_command_agreement.csv','original_command_predictions.csv','fresh_paired_context_metrics.csv','baseline_rerun_agreement.csv','runtime_environment_agreement.csv','runtime_factor_contrasts.csv','validation_selected_prompts.csv','common_targets.csv','candidate_coverage.csv','context_strata.csv','predictions.csv'],
['adjusted_associations.csv','four_speaker_vote_concentration.csv','encoder_repeat.json','human_packet.csv'],
['ami_posture_within_speaker.csv','locata_tracked_summary.csv','measured_rir_summary.csv','official_scenario_results.csv','thresholds.csv','simulation_summary.csv'],['encoder_replication.csv','encoder_predictions.csv','embedding_stability.csv','natural_snr_proxy.csv','enrollment_similarity.csv','duration_bins.csv'],
['sv_casebook.md','sv_cases.json','sv_recovery.json','two_llm_guessing_null.json','joint_language_alignment_null.csv','oracle_transcript_assignment.csv','recovery.csv','oracle.csv','chance_baselines.csv'],
['short_vs_long.csv','coverage.csv','overlap.csv','scored_cross.csv','ami_role_and_movement_metrics.csv','short_speaker_cluster_sensitivity.csv','wolf_manual/clock.json','wolf_manual/metrics.csv'],['wolf_twelve/coverage.csv','wolf_twelve/metrics.csv','roster_profile_diagnostics.csv','external_duration_and_roster.csv','external_enrollment_coverage.csv','cross_dataset_strata.csv','pair_overlap.csv'],
['transport_metrics.csv','half_embedding_reliability.csv','language_token_reliability.csv','language_consistency_metrics.csv','risk_coverage.csv','calibration.csv','split_audit.json','fitted_models.json'],['external_policy_metrics.csv','native_fusion_metrics.csv','incremental_language.csv','policy_predictions.csv','policy_config.json'],
['md_eval_check.csv','detection_coverage.csv','speaker_recall.csv','language_stream_coverage.csv','language_complete_streams.csv'],
['physical_channel_quality.csv','physical_channel_quality_protocol.json','observed_spatial_information.csv','physical_enhancement_recovery.csv','natural_mask_oracle_and_snr.csv','repeatability.csv','summary.csv','capture_config.json'],['causal_policy_metrics.csv','causal_policy_contrasts.csv','causal_policy_config.json','matched_budget_controls.csv','measurements.csv','pareto.csv','modality_call_cost.csv','decision_benchmark.json','notsofar_benchmark.json']]
extra[2].extend(['astra_dose/local_metrics.csv','astra_dose/local_scored.csv','external/high_dose_4b_metrics.csv','external/high_dose_4b_rows.csv','astra_dose/matched_modality_dose_interaction.csv'])
extra[7].extend(['joint_language_implementation_nulls.csv','joint_language_implementation_pairs.csv'])
extra[9].extend(['ten_speaker_probe/target_wer_summary.csv','ten_speaker_probe/oracle_target_contrasts.csv'])
extra[8].extend(['array_panel_coverage.csv','array_panel_single.csv','array_panel_overlap.csv','array_panel_oracle.csv','array_language_size_contrast.csv'])
extra[12].extend(['risk_transfer_contrasts.csv','native_vs_single_output.csv','md_eval_check.csv'])
extra[14].extend(['duration_matched_invocations.json','endpoint_matched_random.json','equal_budget_fixed_mixtures.csv'])
parts=['# 전체 실험 결과',stamp,'CI는 95%다. 표에서 —는 해당 측정이 없거나 분모가 0임을 뜻한다. 날짜별 상태와 분모는 '+link(RUN/'experiment_status.csv')+' 및 '+link(RUN/'master_summary.json')+'에 기록한다.']
for i,(question,hyp,setup,var,fixed_vars,comp,uncert,fail,alt,lim,impl,file) in enumerate(studies):
    eid=f'E{i:02}';folder=out(i).parents[1];status=states.loc[eid,'status']
    parts.extend([f'## {eid} · {question}',f'**{status}** · '+link(folder/'README.md','재현 명령'),
                  table(pd.DataFrame([('연구 질문',question),('가설',hyp),('설계',setup),('독립 변수',var),('통제 변수',fixed_vars),('데이터·표본',samples[i]),('기준선',comp),('평가 지표',metric[i])],columns=['항목','내용'])),
                  '**정량 결과.** '+fixed[i],table(selected_table(i)),
                  '**통계적 불확실성.** '+uncert,'**관찰.** '+impl,'**실패 사례.** '+fail,'**다른 설명.** '+alt,'**한계.** '+lim,
                  '**후속 검증.** '+{'E00':'동일 매핑으로 조건 간 시간을 비교한다.','E01':'C와 B의 공통 키와 추가 키를 따로 분석한다.','E02':'높은 등록량에서도 같은 평가 신원을 유지한다.','E03':'완료한 여섯 조건의 교집합으로 차이를 판단한다.','E04':'모델 출력을 보지 않은 독립 평가자 판단과 비교한다.','E05':'이동 화자의 신원과 위치를 독립 측정한다.','E06':'잡음·중첩과 짧은 길이를 독립 조절한다.','E07':'S/V가 틀리고 L만 맞는 조건을 안정적으로 검출할 특징을 찾는다.','E08':'완전 배열·전사·등록이 있는 추가 코퍼스에서 반복한다.','E09':'회의 길이와 후보 수를 독립적으로 변화시킨다.','E10':'보지 않은 코퍼스에서 calibration과 오류 recall을 재검증한다.','E11':'균등 결합 기준을 넘어서는 순개선을 측정한다.','E12':'공통 분할·전체 UEM에서 검출과 귀속을 함께 채점한다.','E13':'고정 좌석 정보를 제거한 자연 이동 실험을 설계한다.','E14':'고정 K와 실제 계산 예산을 맞춰 gate 비용까지 측정한다.'}[eid],
                  '원자료 · '+' · '.join(link(out(i)/f) for f in [file,*extra[i]] if (out(i)/f).is_file())])
    need={0:'기존 manifests·모델별 predictions, figures 및 평가 코드',1:'E00 원본 및 로컬 NOTSOFAR 전사/오디오',2:'E01, 음성·공간 원본, E03 blind_requests, 외부 패널은 E08 prepare',3:'원 언어 등록·정답 없는 문맥 및 S/V 후보 점수',4:'기존 동결 텍스트 인코더, E01 manifest, 원 902개 예측',5:'E00/E01, 채널 0 및 배열 geometry',6:'E00/E01, 로컬 7채널 파형, ECAPA와 WeSpeaker ResNet34 체크포인트',7:'모델 4종 원본 예측 및 입력 manifest',8:'로컬 AMI/ICSI·주석, C용 E01 coverage, 원 모델 캐시',9:'E01, E04, E08 집계',10:'E00/E04, 원 모델 점수/파형',11:'E10 위험확률·후보 점수, E03 후보제한 새 예측',12:'E01, S/V 원 등록, ASR·DiariZen·WebRTC 캐시',13:'UMA-16 원 WavPack/동기화 기록, 실제 마이크 좌표, E00',14:'E11 호출 표, E13 마스크/실물 녹음'}[i]
    readme=f'# {eid} · {question}\n\n{setup}\n\n선행 입력은 {need}이다. 작업 루트는 `{ROOT}`이고, 이 실행의 seed는 20261203이다.\n\n## 실행\n\n```bash\npython common/utils/reproduce.py {eid} --list\npython common/utils/reproduce.py {eid}\n```\n\n기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py {eid} --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.\n\n## 결과\n\n{link(out(i),RID)} · {link(out(i)/file,"주 결과표")} · {link(REPORT/"FULL_EXPERIMENT_REPORT.md","설정·통계·한계")}\n\n{lim}'
    write(folder/'README.md',readme)
write(REPORT/'FULL_EXPERIMENT_REPORT.md','\n\n'.join(parts))
reg=[
('원 제안서 902개 baseline·오류 교집합 재현','5개 원예측, 6개 쌍과 지표 전수 일치','통제 평가에서만 검증','높음','VERIFIED'),
('짧은 발화에서 음성 귀속 취약',f'자연 3개 코퍼스 차이 +19.99, +{ami.delta_pp:.2f}, +42.97%p, 동일 발화 crop 42.29%','0.25초 자연 발화는 1개뿐','높음','VERIFIED'),
('이진 언어 모호성이 높은 곳에서 L의 DER 증가','고정-ID SAE와 연속 entropy는 약한 양의 연관','부분집합 DER은 Qwen 48.01→43.59%, Astra 27.36→24.27%','높음·A 범위','NOT_SUPPORTED'),
('자세·좌석 변화가 공간 신원 귀속에 영향을 준다','AMI 같은 2인 보드 앞 9/13 오류, 앉은 0/14; 측정 RIR 좌석 교환 재현','AMI 1회, 실측 RIR 합성은 1개 실험실','중간','PARTIALLY_SUPPORTED'),
('실제 가까운 화자가 공간 실패 유발','등록 추정 각도 ≤15°에서 Spatial SAE 33.64% 대 8.93%','실제 인물 위치·이동 측정이 없고 동일 추정기에서 조건을 정의','중간','PARTIALLY_SUPPORTED'),
('S/V와 언어가 서로 복구할 수 있다','S→V 94/107, V→S 32/45, S+V 공동 실패에서 언어 5/13','공동 오류가 회의 보정 기대보다 많고 언어 우연 적중 가능','높음·기존 출력','VERIFIED'),
('언어를 추가하면 실제 S/V가 일관되게 개선','균등 Astra의 순개선 1/616','95% CI −1.41~1.81%p, Qwen은 6개 순손실, 개발 가중치 0','중간','INCONCLUSIVE'),
('S/V 실패를 입력에서 예측 가능','공식 평가 AUROC 0.764/0.938','언어 텍스트 특징 0.430/0.471, 외부 데이터에서는 세 특징 모델만 평가','중간~높음','PARTIALLY_SUPPORTED'),
('가변 가중치가 균등 S/V보다 우수','음성 단독 대비 12개 순회복','균등 18오류, 가변 19오류, 직접 차이 CI가 0 포함','중간','NOT_SUPPORTED'),
('추가 채널은 자연 회의에서 일부 오류 회복','분산 4→7채널 141회복·36도입','분산 6채널은 7채널보다 6개 덜 틀림','높음·이 배열','VERIFIED'),
('적응적 마이크 정책이 정확도–비용 frontier를 개선','5.73채널 정책은 4채널보다 오류 감소','고정 분산 6채널이 더 정확하고 빠름, UMA 고정 좌석 ceiling','중간','NOT_SUPPORTED'),
('데이터셋 간 L/S/V 전체 상호보완성이 일반화','AMI 2개 완전 배열의 실제 S/V 비교','ICSI 단일 채널, WOLF의 호환 전사 부재','낮음','INCONCLUSIVE'),
('독립 인간도 같은 발화를 모호하다고 평가','150개 맹검 패킷과 채점기 완료','평가 응답 미수집','판단 유보','BLOCKED'),
('조건별 화자 재매핑이 모호 그룹 DER에 영향','Qwen 그룹 대 전체 DER 변화는 전체 순열 고정 +0.81%p, 그룹 재매핑 −4.41%p, 두 차이 −5.23%p [−8.72, −2.64]','다른 화자·자료로의 원인 일반화와 별개인 동일 예측의 채점 방식 비교','높음·902개 원 예측','VERIFIED'),
('음성·공간 결합이 기존에 제외된 녹음에서도 음성 단독을 개선','새 28개 회의 329발화에서 39개 복구·6개 신규 오류, 방 단위 95% CI +2.76~15.79%p','개발 회의와는 방·별칭이 다르지만 이전 공식 평가 34회와 같은 방·명단 조합이다','중간·9개 방','PARTIALLY_SUPPORTED')]
if (out(3)/'astra_panel_complete.json').exists():
    reg.append(['Astra가 충분한 과거 문맥을 활용한다','공식 34발화, 10턴 15오류에서 전체 과거 6오류, 10복구·1신규','회의당 한 발화·9개 방, 5개 조건 Holm p=0.059. 같은 34개에서 S/V 오류는 이미 0개','중간·모델 및 표본 한정','PARTIALLY_SUPPORTED'])
if len(gated):
    reg.append(['실제 S/V 불일치에서 전체 과거 Astra가 균등 결합보다 정확하다',gate_note,'호출별 중앙값 26.6초, 102호출 중 정답 후보 포함 99개. 비용까지 포함한 일반적인 이득도 확인되지 않았다.','중간·이번 동결 정책','NOT_SUPPORTED'])
if (out(14)/'duration_matched_invocations.json').exists():
    reg.append(['같은 추가 호출 예산에서 음성 점수로 유용한 공간 처리를 고를 수 있다','616개 중 42번만 공간을 더 실행해 12복구·4신규. 회의별 같은 호출 수 무작위 기대는 약 2개 순복구, 관측 8개, p=0.0049','SAE 차이의 회의 95% CI 0.00~2.80%p. 균등 결합은 18오류, 선택 정책은 23오류였다. 구간 종료 후 CPU 처리다.','중간·34개 회의','PARTIALLY_SUPPORTED'])
if real_note:
    reg.append(['ECAPA 점수로 실제 검출 구간에서도 공간 처리가 유익한 시점을 가릴 수 있다',real_note,
                f'방 {int(tr.clusters)}개 단위 세 비교 Holm p={tr.holm_three:.3f}. 균등 S/V와의 차이 및 실제 하드웨어 비용의 우위는 미확정.','중간·동일 구간의 공식 회의','PARTIALLY_SUPPORTED'])
write(REPORT/'OBSERVATION_REGISTRY.md','# 관찰 등록부\n\n'+stamp+'\n\n'+table(pd.DataFrame(reg,columns=['Observation','Supporting Evidence','Contradictory Evidence','Confidence','Status'])))
write(REPORT/'RESEARCH_DIRECTION.md',f"""# 시스템 연구 방향

{stamp}

**발화별 실패 위험과 재처리 비용을 함께 쓰는 화자 귀속**을 우선 검증할 근거가 있다. ECAPA는 자연스럽게 짧아진 발화와 동일 발화의 짧은 crop 모두에서 약해졌다. 음성 점수로 실패를 식별할 수 있었고 S/V 결합은 616개 중 12개 순회복했다. 균등 S/V는 가변 가중보다 한 개 덜 틀려, 적응 가중 자체의 이점은 아직 입증되지 않았다. {link(out(11)/'policy_metrics.csv')}

| 후보 방향 | 근거와 다음 판별 실험 |
|---|---|
| Reliability-aware attribution | 공식 평가에서 음성 margin으로 선택한 공간 추가 호출 42회는 8개를 순복구했다. 같은 회의별 호출 수를 무작위 배정하면 기대 순복구는 2.00개였다. 새 회의·장치에서 예측된 실패확률, 복구와 새 오류를 함께 검증한다. 균등 S/V 및 같은 단일 마이크의 두 음성 인코더를 대조군으로 두고, 실제 분할 위에서 비용을 맞춘다. |
| Context-aware selection | 음성 길이와 S/V 점수에 근거가 있다. 한 단어 백채널, 긴 발화의 낮은 cosine margin, 화자 교대 조건을 나누고 종료 전 사용 가능한 특징을 별도 평가한다. |
| Selective LLM assistance | 기존 균등 S/V에 10턴 Astra를 항상 더하면 순복구는 1개였다. {gate_note} 호출당 서비스 대기와 로컬 추론 시간을 별도로 평가한다. |
| Speaker-aware microphone selection | 같은 채널 수도 배치에 따라 성능이 역전됐다. 스윕으로 정답 좌석을 제공한 실물 재생은 ceiling이므로 향후에는 독립적인 위치 센서/이동 추적과 교차 검증한다. |
| Uncertainty-triggered enhancement | 실물 단일 음성 564오류에서 DAS 587, MVDR 534. 각 방식이 고친 오류와 새 오류를 추적하고 방향 추정 오차가 있는 조건을 만든다. |
| Compute-budgeted spatial processing | 자연 분산 4→7이 105개 순회복했지만 현재 적응 정책은 고정 6채널에 열세다. 개발 예산과 실제 사용 예산을 맞춘다. 추가 3채널의 과거 기록은 같은 394번의 요청에서 15개를 순복구했지만 고정 6채널 오류는 더 낮았다. |

{real_note}

**UMA-16 후속 실험.** 동일 스피커·같은 음원을 재생한 반복을 한 원 회의로 묶는다. 좌석 교환과 새로운 자연 회의를 독립 평가 단위로 설계하고, 2·4·6·16채널 고정 배치와 저비용 pilot→추가처리 정책을 비교한다. 16 kHz·float32에서 2초간 16채널 재처리를 위한 버퍼는 2,048,000바이트다. 실제 하드웨어 활성화 전에 지난 음성을 복원하려면 해당 채널이 이미 수집되어 있어야 한다. 현재 관찰은 소프트웨어 처리 비용에 한정된다. USB·전력 및 선행연구 대비 novelty의 판단에는 별도 실측·문헌 비교가 필요하다. {link(out(14)/'benchmark.json')}
""")
caps=json.loads((FIG/'captions.json').read_text())
rq={'M1':'RQ1·RQ3','M2':'RQ1','M3':'RQ3','M4':'RQ1·RQ2','M5':'RQ4·RQ6','M6':'RQ5·RQ6','S1':'RQ2','S2':'RQ1·RQ2','S3':'RQ2','S4':'RQ4','S5':'RQ1','S6':'RQ4·RQ6'}
usage={'M1':'Proposal figure','M2':'Supplementary / Internal analysis','M3':'Main paper figure','M4':'Main paper figure','M5':'Main paper figure','M6':'Main paper figure','S1':'Supplementary / Internal analysis','S2':'Supplementary / Internal analysis','S3':'Supplementary / Internal analysis','S4':'Supplementary / Internal analysis','S5':'Supplementary / Internal analysis','S6':'Supplementary / Internal analysis'}
index=[];descriptions=[];codefolder=FIG/'code';codefolder.mkdir(exist_ok=True)
for slug,v in sorted(caps.items()):
    shortid=slug.split('_')[0];folder=FIG/('main' if shortid.startswith('M') and shortid!='M2' else 'supplementary')
    wrapper=codefolder/('plot_'+shortid+'.py')
    wrapper.write_text('"""Rebuild this figure from the frozen scored experiment tables."""\nfrom pathlib import Path\nimport os,subprocess\nroot=Path(__file__).resolve().parents[4]\nenv=os.environ|{"OPENBLAS_NUM_THREADS":"1","PYTHONPATH":str(root)+":"+str(root/"common/evaluation")+":"+str(root/"evaluation")}\nsubprocess.run([str(root/"evaluation/.venv/bin/python"),str(root/"common/visualization/figures.py"),"--figure","'+shortid+'"],cwd=root,env=env,check=True)\n')
    index.append([shortid,rq[shortid],v['observation'],{'M3':'902개 전수/공동 오류 13개','M4':'세 코퍼스+동일 발화 통제','M5':'공식 평가 34회/616개','M6':'자연 회의 34개/실물 1개 원 콘텐츠'}.get(shortid,'한정된 표본·경계 조건은 캡션에 표시'),usage[shortid], '교수님 공유' if shortid in ['M3','M4','M5','M6'] else ''])
    descriptions.append('## '+shortid+' · '+slug.split('_',1)[1].replace('_',' ')+'\n\n'+v['korean']+'\n\n'+v['english']+'\n\n**관찰.** '+v['observation']+'\n\n**범위.** '+v['limitations']+'\n\n'+' · '.join([*[link(folder/(slug+'.'+ext),ext.upper()) for ext in ['pdf','svg','png']],link(wrapper,'생성 코드'),*[link(s) for s in sorted((FIG/'source_data').glob(slug+'_*.csv'))]]))
write(REPORT/'FIGURE_INDEX.md','# Figure 색인\n\n'+stamp+'\n\n'+table(pd.DataFrame(index,columns=['Figure','Research question','Key observation','Evidence strength','Recommended usage','공유']))+'\n\n'+'\n\n'.join(descriptions))
