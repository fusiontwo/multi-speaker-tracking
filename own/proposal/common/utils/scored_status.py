"""Reconcile study-level status with measured cohorts and explicit unresolved scopes."""
import datetime,json,os,sqlite3,sys
from pathlib import Path
from study import *
from common.utils.run import update
states=pd.read_csv(RUN/'experiment_status.csv',keep_default_na=False).set_index('experiment_id')
v=json.loads((RUN/'verification.json').read_text())['experiments']
q=json.loads((RUN/'master_summary.json').read_text())['inference_progress']
done=(RUN/'closed.json').exists()
def status(i,state,expected,processed,failed=0,reason='',action='',scope='',figure=''):
    eid=f'E{i:02}';prior=states.loc[eid]
    now=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    end=prior.end_time if prior.status==state and prior.end_time else now
    if done and state=='PARTIAL':end=json.loads((RUN/'closed.json').read_text()).get('stopped_at',now)
    if state=='PARTIAL' and not done:end=''
    if state=='RUNNING':end=''
    paths=list((FIG/'main').glob(figure+'*.pdf'))+list((FIG/'supplementary').glob(figure+'*.pdf')) if figure else []
    if scope:scope+=' · '
    update(eid,status=state,end_time=end,expected_samples=expected,processed_samples=processed,failed_samples=failed,
           verification_status=scope+v[eid]['check'],blocker=reason,next_action=action,
           figure_path=str(paths[0].relative_to(ROOT)) if paths else prior.figure_path)
status(0,'VERIFIED',902,902,scope='원 결과와 독립 재계산 완료',figure='M1')
ready=(out(1)/'coverage_text_ready.json').is_file()
status(1,'VERIFIED' if ready else 'PARTIAL',58428,58428,scope='원 주석 레코드와 A/B/C manifest 전체 검증',action='' if ready else '등록 이후 제외된 발화의 두 텍스트 인코더 점수 대조')
dose_folder=out(2)/'astra_dose'
dose_n=len(list((dose_folder/'responses').glob('*.json')))
high=out(2)/'external/high_dose_4b_rows.csv'
high_n=int(pd.read_csv(high).returned.sum()) if high.exists() else 0
status(2,'PARTIAL',902,902,scope=f'A S/V 공통 902개. 별도 47표적에서 Astra 1개 등록 {dose_n}/94호출, 로컬 Qwen 4B 대조는 별도 141개 설계. 외부 사전 표집 Qwen {high_n}/72',
       reason='고정 902개에서 5·10개 및 20초 등록은 coverage 0. 전체 과거의 긴 입력은 별도 실제 처리 분모를 사용.',
       action='독립 회의와 다량 등록 공통 표적 확장',figure='S1')
new=pd.read_csv(out(3)/'predictions.csv')
status(3,'PARTIAL' if done else 'RUNNING',9922,int((new.model=='Qwen').sum()),int(new.loc[new.model=='Qwen','status'].ne('ok').sum()),scope='기대·처리는 Qwen30B 발화×조건. 4B 및 Astra 분모 별도',reason='처리 상한 내 완료한 정확한 조건별 쌍만 보고',action='고정 키의 문맥 및 후보 제한 비교',figure='S2')
status(4,'PARTIAL',902,902,reason='PENDING_HUMAN_EVALUATION · 맹검 150개 응답 미수집',action='독립 응답 수집과 사전 채점',figure='M2')
status(5,'PARTIAL',3528,3528,reason='실제 NOTSOFAR 화자 위치·이동·RT60 정답 부재',action='광학 LOCATA·AMI 자세·실측 RIR 외에 자연 NOTSOFAR 이동 좌표 확보',figure='M2')
complete=len(list((out(6)/'stability').glob('*.csv')))==47 and (out(6)/'embedding_stability.csv').is_file() and (out(6)/'encoder_replication.csv').is_file()
status(6,'VERIFIED' if complete else 'PARTIAL',902,902,scope='원음·합성 잡음/중첩·세 위치 crop 완료',action='' if complete else '동일 발화 crop 임베딩 안정성과 두 번째 음성 인코더 결과 대조',figure='M4')
status(7,'VERIFIED',902,902,scope='공동 실패 전수 사례 분석·무작위화·oracle 지표 완료',figure='M3')
arr=out(8)/'array_panel_coverage.csv'
array_notes=''
if arr.exists():
    a=pd.read_csv(arr);a=a[a.dataset.eq('AMI full array')]
    array_notes='실제 8채널 AMI에서 '+', '.join(f'{r.language_checkpoint} {int(r.processed)}/{int(r.expected)}' for r in a.itertuples())
external=pd.read_csv(out(8)/'scored_cross.csv');status(8,'PARTIAL',len(external),len(external),int((external.status!='ok').sum()),scope=array_notes,reason='WOLF 호환 전사와 ICSI 배열 geometry 부재. 언어 완료분 별도',action='완전 배열·부분 입력 코호트별 비교',figure='M4')
status(9,'PARTIAL',902,902,reason='A의 9명 이상 부재. WOLF 12인 동일 그룹은 헤드셋 추정 참조로만 평가',action='다수 화자 독립 회의 확충')
status(10,'VERIFIED',616,616,scope='공식 holdout; 세 특징 모델을 새 28회·AMI·ICSI에도 전이',action='추가 로컬 토큰 확률 coverage 별도 보고',figure='M5')
selective=out(11)/'selective_astra'
complete=(selective/'calls_complete.json').exists() and (selective/'metrics.csv').exists() and len(pd.read_csv(selective/'metrics.csv').query("cohort=='official' and n==616"))==2
status(11,'VERIFIED' if complete else 'PARTIAL',616,616,scope='개발에서 고정한 정책을 새 28회·AMI에도 전이',reason='' if complete else '실제 후보 제한 언어 정책은 모든 필수 호출이 끝난 코호트만 채점',action='' if complete else '공간·음성 불일치 102개에 적용하는 실제 두 후보 정책 검증',figure='M5')
counts={k:len(list((out(12)/(k+'_predictions')).glob('*.json'))) for k in ['oracle_activity','webrtc','asr','diarizen']}
status(12,'PARTIAL',188,sum(counts.values()),scope='처리 단위는 47회×4개 공통 분할',reason='언어 평가는 완결된 녹음·방법 스트림만 포함',action='공통 분할별 시간 오류와 실제 ASR cpWER 확인')
status(13,'VERIFIED',3689,3689,scope='실물 7회×527창 및 별도 자연 902개; 원 콘텐츠 1회',figure='M6')
status(14,'VERIFIED' if (out(14)/'causal_policy_metrics.csv').is_file() else 'PARTIAL',616,616,scope='자연 평가 616 및 별도 UMA A2 402개, CPU/I/O/호출비용',figure='M6')
