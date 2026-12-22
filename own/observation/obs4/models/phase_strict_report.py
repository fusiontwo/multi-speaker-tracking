"""Tables and paired synthetic scene-level CIs for an independent post hoc audit."""
from pathlib import Path
import csv,json
import numpy as np

RAW=Path("results/raw")
ordered=['tuned','acoustic','attention','full','efficient','m5_13','m5_13_force','m6_13','best_fixed_same_gate','same_groupB','same_mode','same_random']
def bootstrap():
    with open(RAW/'phase_strict_confirm.csv') as f:
        rows=list(csv.DictReader(f))
    w=np.random.default_rng(305).multinomial(256,[1/256]*256,4000)
    def sums(k):
        d=[r for r in rows if r['model']==k]
        assert len(d)==256
        return {a:w@np.array([int(r[a]) for r in d]) for a in d[0] if a not in ('name','model')}
    def m(k):
        d=sums(k)
        return dict(recall=100*d['second_tp']/d['eligible'],hurt=100*d['harm']/d['clean'],
                    gain=100*d['delta_err']/d['ref'],utility=(d['delta_err']-.25*d['harm']-.12*d['fp'])/d['frames'])
    out={}
    a=m('m5_13')
    for k in ['best_fixed_same_gate','same_groupB','same_mode','acoustic']:
        v=m(k)
        out[k]={p:np.percentile(a[p]-v[p],[2.5,97.5]).tolist() for p in a}
    (RAW/"phase_strict_confidence.json").write_text(json.dumps(out,indent=2)+'\n')
    return out

def table(name):
    d=json.loads((RAW/f'phase_strict_{name}.json').read_text())
    t=d['m5_13']
    print(f"\n## {name}\n")
    print(f"평가 프레임 {t['frames']:,}개 중 엄격한 두 번째 ID 후보는 {t['eligible']:,}개다. 두 ID를 모두 매핑 가능한 후보는 {t['mappable']:,}개다. 단독 화자를 정확히 맞힌 프레임은 {t['single']:,}개다. 모든 정답 집합 일치 {t['clean']:,}개 중 유성 {t['clean_active']:,}개와 무음 {t['clean_silent']:,}개를 구분했다.\n")
    print('|모델|실행|재현율|실행 중 재현율|정밀도|단독 포함 정밀도|전체 손상|유성 손상|무음 손상|고정 DER 감소 (%p)|실현 효용|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k in ordered:
        row=d[k]
        cols=['second_service','second_recall','second_if_served','second_precision','paired_pressure_precision','damage_rate','voice_damage','silence_damage','fixed_der_gain']
        print('|',k,'|',' | '.join(f"{100*row[c]:.2f}" if row[c] is not None else "N/A" for c in cols),'|',f"{row['actual_utility']:.6f}",'|')
    print(f"\nM5 seed 13은 후보 중 {t['served']:,}개 프레임에서 실행되었다. 두 번째 ID 정답 추가는 {t['second_tp']:,}건, 이 구간의 거짓 추가는 {t['second_fp']:,}건이다. 올바른 단독 화자 프레임에서 거짓 추가 {t['single_fp']:,}건이 더 발생했다. 원래 집합이 맞았던 프레임 중 손상 {t['harm']:,}건에는 유성 {t['harm_active']:,}건과 무음 {t['harm_silent']:,}건이 포함된다.")
if __name__=='__main__':
    for ds in ('N01','N11','confirm'):
        table(ds)
    intervals=bootstrap()
    print('\n## confirm의 짝지은 95% 구간\n')
    print('M5 seed 13에서 각 행의 대조 값을 뺀 차이다. 첫 세 지표는 %p이고 마지막은 효용이다. 동일한 256장면을 4,000회 장면 단위로 복원 추출한 percentile 구간이다. 장면 간 화자 재사용과 합성 방식의 의존성은 이 방법으로 제거되지 않는다.\n')
    print('|대조|두 번째 ID 재현율|정답 집합 손상률|고정 DER 감소|실현 효용|\n|---|---:|---:|---:|---:|')
    for k,row in intervals.items():
        print('|',k,'|',' | '.join(f'[{a:.5f}, {b:.5f}]' for a,b in row.values()),'|')

def verify():
    count=0
    for ds in ('N01','N11','confirm'):
        with open(f'results/aggregated/{ds}_paired.csv') as f:
            r={(i['recording'],i['model']):i for i in csv.DictReader(f)}
        with open(RAW/f'phase_strict_{ds}.csv') as f:
            for x in csv.DictReader(f):
                y=r[(x['name'],x['model'])]
                for k,l in [('ref','ref'),('clean','exact'),('harm','spoiled'),('rec','recover'),('fp','fp')]:
                    assert int(x[k])==int(y[l]),(k,x[k],y[l])
                    count+=1
    print(f'Independent integer checks passed: {count:,}.')

if __name__=='__main__':
    verify()
