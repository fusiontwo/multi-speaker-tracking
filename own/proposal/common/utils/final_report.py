"""Generate a standalone Korean handoff in the requested seven-part order."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
from write_reports import *
states=pd.read_csv(RUN/'experiment_status.csv',keep_default_na=False);counts=states.status.value_counts()
text=['# 밤샘 연구 결과',stamp,'## 1. 전체 진행 상황',
      f"등록 {len(states)}개, 실행 {(states.status!='NOT_STARTED').sum()}개, 완료 {counts.get('COMPLETED',0)+counts.get('VERIFIED',0)}개, 이 중 검증 완료 {counts.get('VERIFIED',0)}개, 부분 완료 {counts.get('PARTIAL',0)}개, 차단 {counts.get('BLOCKED',0)}개, 실패 {counts.get('FAILED',0)}개. 진행 중인 실험은 별도 행에 표시했다.",
      table(states[['experiment_id','status','expected_samples','processed_samples','failed_samples']]),'분모는 발화·조건·녹음 등 실험별 단위다. '+link(RUN/'experiment_status.csv','단위별 검증 내용과 장애'),
      '## 2. 가장 중요한 신규 인사이트',*[(str(i)+'. '+s) for i,s in enumerate(evidence,1)],
      '28개 추가 회의의 329개에서 동결한 균등 S/V는 음성 단독 대비 39개를 복구하고 6개를 새로 틀렸다(10.03%p, 95% CI 3.56~15.40). 동일 화자 명단과 방이 기존 평가에도 등장했다. 방 단위 재표집 CI는 2.76~15.79%p였다. 두 평가 집합 모두 개발 13회와는 방·화자 별칭이 겹치지 않았다.',
      '## 3. 기존 연구 가설 평가',table(pd.DataFrame([[r[0],'INCONCLUSIVE' if r[4]=='BLOCKED' else r[4],r[2]] for r in reg],columns=['가설','판정','반대 증거·범위'])),
      '## 4. 교수님 전달용 Figure']
for short in ['M3','M4','M5','M6']:
    slug=next(s for s in caps if s.startswith(short+'_'));v=caps[slug]
    text.append('**'+short+'** '+v['observation']+' '+v['limitations']+' '+' · '.join(link(FIG/'main'/(slug+'.'+ext),ext.upper()) for ext in ['pdf','svg','png']))
text+=['## 5. 연구 방향','음성·공간 점수로 실패를 감지하되, 실제 게이트를 같은 계산 비용의 균등 S/V 및 고정 마스크와 비교한다. 현재 가변 가중과 마이크 fallback이 강한 고정 기준보다 우수하다는 근거는 부족하다. '+link(REPORT/'RESEARCH_DIRECTION.md'),
       '## 6. 남은 문제',table(states[states.status.isin(['PARTIAL','FAILED','BLOCKED','RUNNING'])][['experiment_id','blocker','next_action']]),
       '인간 평가 응답은 0개다. WOLF 전체 L/S/V, 독립 실측 이동 좌표, 하드웨어 전력·USB 실측, 11명 이상에서 수동 정답을 갖춘 독립 그룹 전이는 미검증이다. 00:24 재부팅 뒤 체크포인트에서 재개했다. 이전 부팅 기록에서 패닉의 원인을 확정할 수 없었다.',
       '## 7. 전체 결과물',table(pd.DataFrame([
           ['실험 코드와 독립 재현 명령',link(ROOT/'experiments')+' · '+link(ROOT/'common/utils/reproduce.py')],
           ['평가 전용 / 추론 전용 manifest',link(ROOT/'common/manifests'/RID)],
           ['902개 원 prediction', ' · '.join(link(SOURCES[m]/'predictions.csv',m) for m in MODELS+['Qwen4B'])],
           ['새 예측·정량 결과',link(ROOT/'experiments')+' · '+link(out(3)/'predictions.csv','문맥 실측')+' · '+link(out(11)/'policy_predictions.csv','정책 예측')],
           ['Figure·그림별 소스 표·코드',link(FIG)+' · '+link(FIG/'source_data')+' · '+link(FIG/'code')],
           ['분석 보고서',link(REPORT)],['실행 로그·환경·상태',link(RUN/'logs')+' · '+link(RUN/'environment')+' · '+link(RUN/'master_summary.json')],
           ['검증·재현',link(RUN/'verification.json')+' · '+link(RUN/'reproduce.sh')+' · '+link(RUN/'resume.sh','재부팅 복구')]],columns=['종류','경로']))]
coverage=read(8,'array_panel_coverage.csv') if (out(8)/'array_panel_coverage.csv').exists() else pd.DataFrame()
details=[]
if len(coverage):
    a=coverage[coverage.dataset.eq('AMI full array')]
    details.append('실측 배열 AMI 두 회의의 같은 55개에 대한 언어 판정 완료분은 '+', '.join(f'{r.language_checkpoint} {int(r.processed)}/55' for r in a.itertuples())+'다.')
if (out(3)/'original_command_agreement.csv').exists():
    r=read(3,'original_command_agreement.csv').query("split=='all'").iloc[0]
    details.append(f"원본 실행 옵션·순서로 재추론한 Qwen 30B {int(r.n)}/902개에서 보관 예측과 {int(r.n-r.changed)}개가 일치했다. 재시작 경계를 포함한 측정이며 발화 순서는 원자료를 따랐다.")
    predictions=read(3,'original_command_predictions.csv')
    changed=predictions[predictions.changed]
    if len(changed):
        different=','.join(str(i+1) for i in changed.idx)
        new_errors=int((changed.new_error & ~changed.archive_error).sum())
        recovered=int((~changed.new_error & changed.archive_error).sum())
        details.append(f"원자료 순번(1부터) {different}에서 ID가 달랐다. 신규 오류 {new_errors}개, 복구 {recovered}개로 SAE 차이는 {r.delta_pp:+.2f}%p [{r.low:.2f}, {r.high:.2f}]다. 모든 입력 해시와 토큰 길이는 같았다. 별도 12개 표적에서 직전 prompt 캐시 유무만 바꾸면 2개가 달라졌다. 재시작 뒤 캐시 이력이 차이를 일으켰을 가능성은 있으나 개별 원인은 확정할 수 없다.")
if (out(2)/'external/high_dose_4b_rows.csv').exists():
    q=read(2,'external/high_dose_4b_rows.csv')
    details.append(f"별도 고용량 표본의 Qwen 4B는 {int(q.returned.sum())}/72개가 저장됐다. 긴 전체 과거 요청에서 360초 시간 초과를 확인했다. 1~10개 등록 발화 조건을 별도로 완료하고 전체 과거 조건의 재실행 한도를 1,200초로 설정했다.")
if (out(2)/'astra_dose/metrics.csv').exists():
    a=read(2,'astra_dose/metrics.csv');a=a[(a.split=='eval_set') & (a.model=='Astra')]
    if len(a):
        d=a.iloc[0];details.append(f"Astra 등록 1→3개는 공식 공통 {int(d.targets)}개에서 순개선 {d.gain_pp:+.2f}%p [{d.low:.2f}, {d.high:.2f}]였다.")
text.insert(text.index('## 7. 전체 결과물'),' '.join(details))
receipt=RUN/'environment/final_input_verification.json'
if receipt.exists():
    checked=json.loads(receipt.read_text())['inventories']
    text.append('마감 후 원본 파일 '+format(checked[0]['verified_paths'],',')+'개와 모델 캐시 목록 '+str(checked[1]['verified_paths'])+'개의 SHA-256이 모두 일치했다. '+link(receipt,'입력 무결성 검증 기록'))
write(REPORT/'FINAL_RESULTS.md','\n\n'.join(text))
