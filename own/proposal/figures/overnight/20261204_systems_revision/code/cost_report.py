"""Common full-recording cost and paired fresh two-stage measurements, kept distinct from attribution-only timing."""
from shared import *
import re
import pandas as pd,numpy as np
from statistics_revision import fold
def run():
    path=RES/'frontend_cost';design=readj(path/'design.json');census=readj(src(14)/'endpoint_config.json')['official_eval_meetings']
    rows=[];front=[]
    for p in sorted(path.glob('MTG*.json')):
        r=readj(p);mid=r['meeting_id'];sc=pd.read_csv(RES/'track_cost'/(mid+'.csv'));classic=pd.read_csv(RES/'timing_census'/(mid+'.csv'))
        front.append({k:v for k,v in r.items() if k!='raw'})
        for name,g in sc.groupby('method'):
            rows.append(dict(meeting_id=mid,method=name,n=len(g),voice=int(g.voice.sum()),space=int(g.space.sum()),uem_s=r['uem_s'],frontend_cpu_s=r['cpu_s'],frontend_wall_s=r['wall_s'],identity_cpu_s=g.cpu_ms.sum()/1000,identity_wall_s=g.wall_ms.sum()/1000,identical_tracks=r['identical_activity_up_to_track_renaming']))
        for name,g in classic.groupby('method'):
            rows.append(dict(meeting_id=mid,method='census_'+name,n=len(g),voice=len(g),space=int(g.called.sum()),uem_s=r['uem_s'],frontend_cpu_s=r['cpu_s'],frontend_wall_s=r['wall_s'],identity_cpu_s=g.cpu_ms.sum()/1000,identity_wall_s=g.wall_ms.sum()/1000,identical_tracks=r['identical_activity_up_to_track_renaming']))
    z=pd.DataFrame(rows);pd.DataFrame(front).to_csv(RES/'frontend_receipts.csv',index=False);z['cpu_s']=z.frontend_cpu_s+z.identity_cpu_s;z['wall_stage_sum_s']=z.frontend_wall_s+z.identity_wall_s
    z.to_csv(DATA/'pipeline_stage_meetings.csv',index=False);out=[]
    for pop,keys in [('3 duration strata pilot',design['meetings']),('all 34 official meetings',census)]:
        g=z[z.meeting_id.isin(keys)];assert g.meeting_id.nunique()==len(keys),(pop,g.meeting_id.nunique())
        for m,t in g.groupby('method'):
            base_name='census_uniform' if m.startswith('census_') else 'single_gate';base=g[g.method==base_name].set_index('meeting_id').reindex(t.meeting_id);r=dict(population=pop,method=m,comparator=base_name,meetings=len(t),n=t.n.sum(),uem_s=t.uem_s.sum(),matched_native=int(t.identical_tracks.sum()),frontend_cpu_s=t.frontend_cpu_s.sum(),identity_cpu_s=t.identity_cpu_s.sum(),combined_cpu_s=t.cpu_s.sum(),stage_sum_wall_s=t.wall_stage_sum_s.sum())
            for key,num,den,scale in [('whole_cpu_pct_saved',base.cpu_s.to_numpy()-t.cpu_s,t.cpu_s*0+base.cpu_s.to_numpy(),100),('cpu_rtf',t.cpu_s,t.uem_s,1),('inference_share',t.identity_cpu_s,t.cpu_s,100)]:
                r[key],r[key+'_lo'],r[key+'_hi']=fold(t,num,den,scale=scale)
            out.append(r)
    rates=pd.DataFrame(out);rates.to_csv(RES/'pipeline_cost_scope.csv',index=False)
    direct=[]
    for f in sorted((RES/'pipeline_wall').glob('MTG*.json')):
        r=readj(f);direct.append({k:v for k,v in r.items() if k!='labels'})
    d=pd.DataFrame(direct);assert len(d)==6 and d.meeting_id.nunique()==3
    d.to_csv(RES/'direct_pipeline_timing.csv',index=False)
    f=rates[rates.population.eq('all 34 official meetings')].set_index('method')
    b=f.loc['single_gate'];a=f.loc['dev_stopping'];a2=f.loc['census_gate']
    downstream=pd.read_csv(RES/'timing_contrasts.csv').query("sample=='timing_census' and comparator=='uniform'").iloc[0]
    binding=pd.read_csv(RES/'track_cost_rates.csv').query("method=='dev_stopping'").iloc[0]
    def refresh(report,tag,sentence):
        file=HERE/report
        start=f'<!-- {tag} -->';end=f'<!-- /{tag} -->'
        text,n=re.subn(re.escape(start)+'.*?'+re.escape(end),lambda _:start+sentence+end,file.read_text(),flags=re.S)
        assert n==1,(file,tag)
        file.write_text(text)
    scope=f'{a2.whole_cpu_pct_saved:.3f}% [{a2.whole_cpu_pct_saved_lo:.3f}, {a2.whole_cpu_pct_saved_hi:.3f}]'
    track_scope=f'{a.whole_cpu_pct_saved:.2f}% [{a.whole_cpu_pct_saved_lo:.2f}, {a.whole_cpu_pct_saved_hi:.2f}]'
    refresh('README.md','published-cost',f'전수 파형 재실행에서 항상 결합 대비 귀속 CPU 절감은 {downstream.cpu_ms_pct_saved:.2f}%, 검출기까지 포함한 전체 CPU 절감은 {scope}였다.')
    refresh('MOTIVATION_AND_DESIGN.md','published-cost',f'34개 회의의 원음에서 공통 검출기를 다시 실행해 같은 회의의 귀속 비용에 더하면, 항상 결합 대비 전체 CPU 절감은 {scope}였다.')
    refresh('MOTIVATION_AND_DESIGN.md','binding-cost',f'동일한 34회의 공통 검출 비용을 포함하면 기존 게이트 대비 다중 트랙 중단 정책의 전체 CPU 절감은 {track_scope}였다.')
    d1=d.groupby('method')[['cpu_s','wall_s','uem_s']].sum();total=d1.loc['single_gate'];small=d1.loc['dev_stopping']
    change=100*(small.wall_s/total.wall_s-1)
    refresh('MOTIVATION_AND_DESIGN.md','binding-wall',f'길이별로 선택한 3회에서 검출부터 신원 수신까지 직접 잰 벽시계는 기존 게이트 {total.wall_s:.2f}초, 중단 정책 {small.wall_s:.2f}초였다(변화 {change:+.2f}%). 이 표본에서 실시간 지연 개선은 입증되지 않았다.')
    lines=['# 비용 측정의 경계','',
    f'실제 공식 평가 {len(census)}회 전체에서 DiariZen을 캐시 없이 원음으로 재실행했다. 총 {b.uem_s:,.2f}초의 등록 이후 평가 구간에 대해 기존 익명 트랙과 시간·신원 분할이 일치한 녹음은 {int(b.matched_native)}/{len(census)}개다. 모델 로딩을 제외하고, 파일 접근·재인코딩·신경망 분할·임베딩·클러스터링에 총 {b.frontend_cpu_s:,.2f} CPU초가 들었다. 출력 신원 적합 단계를 동일 회의별로 합산했다. 전단 실측은 2 CPU 스레드, 귀속은 1 스레드다. CPU초는 모든 작업 스레드의 합이며 실시간 대기 시간과 다르다.','',
    f'단일 슬롯에서 Voice margin이 낮을 때만 SRP를 호출하면 항상 S+V보다 **귀속만 측정한 CPU는 {downstream.cpu_ms_pct_saved:.2f}%** 감소했다. 같은 실제 공통 검출기까지 더한 전체 CPU 절감률은 **{a2.whole_cpu_pct_saved:.3f}% [{a2.whole_cpu_pct_saved_lo:.3f}, {a2.whole_cpu_pct_saved_hi:.3f}]**다. 구간별 실제 inference 횟수, 실측 다운스트림 시간, 전체 비율을 다른 단위로 보고했다.','',
    f'기존 단일 게이트와 개발에서 고른 다중 트랙 중단 정책을 비교하면 귀속 CPU는 {b.identity_cpu_s:.2f}→{a.identity_cpu_s:.2f}초, 공통 전단을 포함한 CPU는 {b.combined_cpu_s:,.2f}→{a.combined_cpu_s:,.2f}초다. **귀속 단계 {binding.cpu_ms_saved_pct:.2f}% 절감은 전체 CPU 기준 {a.whole_cpu_pct_saved:.2f}% [{a.whole_cpu_pct_saved_lo:.2f}, {a.whole_cpu_pct_saved_hi:.2f}]**가 된다. 회의별 참값을 전단·후단 비용 비율의 같은 재표집에서 계산했다. 입력 장치·등록 준비·모델 초기화·네트워크·마이크 전력은 측정 경계 밖이다.','',
    '## 실제 시작부터 종료까지 잰 3개 회의','',
    f'등록 이후 길이의 세 분위에서 해시로 한 회의씩 선택했다. 각 방법별로 검출기와 실제 Voice 귀속기를 순차 실행했다. 검출기 재사용 캐시를 끄고 준비된 두 프로세스 사이의 실제 트랙 전달과 결과 수신도 벽시계에 포함했다. 전체 {d.uem_s.sum()/2:.2f}초 분량에서 단일 게이트와 중단 정책의 벽시계는 각각 {total.wall_s:.2f}초와 {small.wall_s:.2f}초, CPU는 {total.cpu_s:.2f}초와 {small.cpu_s:.2f}초였다. 보존 예측과 정확히 일치한 실행은 {int(d.identical_ids.sum())}/6번이다. 직접 잰 총 벽시간의 상대 변화는 {change:+.2f}%였다. 각 경로가 공통 신경망 전단을 새로 실행하므로, 공통 전단을 동일 값으로 고정하는 단계별 CPU 비교와 실행별 변동의 영향이 다르다. 독립 회의가 3개이고 경로당 한 번씩 측정했다.','',
    '| 대상 | 측정 방식 | 포함 범위 |','|---|---|---|',
    '| 3,324개 전수, 경로당 1회 | 원음 → Voice / 게이트 / 균등 결합 | 파일 읽기, 모델, 점수 계산, 호출 판단 |',
    '| 층화 322개 × 3회 × 3경로 | 같은 조건의 확률표본 재측정 | 해시 선택, 호출층·회의 역확률 가중, 무작위 실행 순서 |',
    '| 151개 × 3회 × 16경로 | 초기/확장 마이크 처리 | 지정 subset만 읽기, pilot, SRP, 등록 후보 비교 |',
    '| 공식 34회 | 동일 원음의 전단 재실행, 회의별 전·후단 CPU 합 | DiariZen 및 귀속. 순차 벽시계의 직접 관측과 분리 |',
    '| 3개 전체 녹음 × 2경로 | 검출부터 신원 수신까지 한 타이머 | 준비된 프로세스 간 전송 및 실제 호출 포함 |','',
    'CPU 비교는 해당 구현·머신의 결과다. 임베딩·배열 처리의 하드웨어 가속 비율, 입력 버퍼의 위치, 스트리밍 대기 시간은 결론을 바꿀 수 있다. 기존 마이크를 실제로 끄는 실험과 하드웨어 전력 계측은 수행하지 않았다.','',
    '[전체 회의 경로 분해](source_data/pipeline_stage_meetings.csv) · [CPU 합산·RTF](results/pipeline_cost_scope.csv) · [직접 잰 벽시간](results/direct_pipeline_timing.csv) · [전단 실측 원자료](results/frontend_cost) · [직접 파이프라인 원출력](results/pipeline_wall)']
    (HERE/'COST_SCOPE.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
