"""File-only supplementary analysis; no audio device access or model inference."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from .common import dump,sha
from .metrics import verification,paired_cluster_ci


def read(path):return json.loads(path.read_text())


def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(args):
    root=Path(args.run).resolve();prior=Path(args.prior).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    corrected=[read(p) for p in sorted((root/'tse_amplitude_correction').glob('*/result.json'))]
    if len(corrected)!=400 or len({r['id'] for r in corrected})!=400:raise ValueError('Incomplete corrected A3 grid')
    methods=['speakerbeam','blind_css_enrollment_selection'];groups=[];paired=[]
    present=[r for r in corrected if r['target_present']]
    subsets=[('all','all',present)]
    for field in ['K','SIR','enrollment_seconds']:
        subsets += [(field,str(value),[r for r in present if r[field]==value]) for value in sorted({r[field] for r in present})]
    for field,value,subset in subsets:
        for method in methods:
            m=[r['metrics'][method] for r in subset]
            scores=[v['normalized_target_wer'] for v in m]
            groups.append(dict(factor=field,value=value,method=method,n=len(m),
                mean_wer=float(np.mean([v['wer'] for v in scores])),
                pooled_wer=sum(v['errors'] for v in scores)/sum(v['n_words'] for v in scores),
                mean_sisdri=float(np.mean([v['original_metrics']['si_sdri'] for v in m])),
                mean_stoi=float(np.mean([v['original_metrics']['quality']['stoi'] for v in m])),
                mean_pesq=float(np.mean([v['original_metrics']['quality']['pesq'] for v in m]))))
        deltas=[dict(cluster=r['repeat'],delta=r['metrics'][methods[0]]['normalized_target_wer']['wer']-r['metrics'][methods[1]]['normalized_target_wer']['wer']) for r in subset]
        paired.append(dict(factor=field,value=value,n=len(subset),**paired_cluster_ci(deltas,'delta','cluster')))
    absence=[];thresholds=[]
    for method in methods:
        scores=[r['metrics'][method]['projected_output_input_power_db'] for r in corrected]
        labels=[int(r['target_present']) for r in corrected]
        absence.append(dict(method=method,present=sum(labels),absent=len(labels)-sum(labels),
            auroc=float(roc_auc_score(labels,scores)),**verification(scores,labels),
            score='Mixture-projected output/input power, dB; higher predicts target present',
            limitation='Exploratory same-development-sample discrimination, no calibrated deployment threshold'))
        for threshold in [-40,-30,-20,-10]:
            ps=[s for s,l in zip(scores,labels) if l];ns=[s for s,l in zip(scores,labels) if not l]
            thresholds.append(dict(method=method,threshold_db=threshold,present_total=len(ps),absent_total=len(ns),
                present_positive=sum(s>threshold for s in ps),absent_positive=sum(s>threshold for s in ns),
                present_positive_rate=float(np.mean(np.array(ps)>threshold)),absent_positive_rate=float(np.mean(np.array(ns)>threshold))))
    unknown=[]
    for source in ['clean_identity','wolf_identity']:
        for r in read(prior/source/'summary.json')['unknown_detection']:
            unknown.append(dict(source=source,**r,reference_status='Clean disjoint utterances, same identities across conditions' if source=='clean_identity' else 'Unverified headset identity/purity; possible crosstalk'))
    csvwrite(out/'tse_corrected_subgroups.csv',groups);dump(out/'tse_paired_subgroups.json',paired)
    csvwrite(out/'tse_absence_discrimination.csv',absence);csvwrite(out/'tse_absence_thresholds.csv',thresholds)
    csvwrite(out/'unknown_speaker_detection.csv',unknown)
    dump(out/'protocol.json',dict(file_only=True,new_playback=False,new_recording=False,new_model_inference=False,
        analysis='All saved corrected A3 cases and existing A1 unknown-identity scores, without selecting favorable cases',
        wer='Report both equal-condition mean and pooled word errors/reference words; plotted means are equal-condition means',
        uncertainty='Paired source-combination bootstrap, 2000 fixed-seed draws; five clusters; subgroup exploration without multiplicity adjustment',
        absence='Scale-invariant mixture-projection power; AUROC and empirical EER describe this sample, not an independently calibrated target-absence detector',
        quality='STOI/PESQ/SI-SDRi reuse original waveform metrics; only WER uses corrected ASR interface',
        inputs={str(p):sha(p) for p in [root/'tse_amplitude_correction/protocol.json',root/'tse_amplitude_correction/summary.json',prior/'clean_identity/summary.json',prior/'wolf_identity/summary.json']}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})
    figures=[]
    def save(fig,name,title,caption):
        fig.tight_layout()
        for ext in ['svg','png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=170,bbox_inches='tight')
        plt.close(fig);figures.append(dict(id=name,title=title,caption=caption,source=str(out)))
    names={'speakerbeam':'SpeakerBeam','blind_css_enrollment_selection':'등록 음성으로 선택한 분리 출력'}
    fig,axes=plt.subplots(1,3,figsize=(13,3.5))
    for ax,field,label in zip(axes,['K','SIR','enrollment_seconds'],['혼합 화자 수 K','디지털 SIR (dB)','등록 음성 길이 (초)']):
        for method in methods:
            rr=[r for r in groups if r['factor']==field and r['method']==method]
            ax.plot([float(r['value']) for r in rr],[r['mean_wer']*100 for r in rr],marker='o',label=names[method])
        ax.set(xlabel=label,ylabel='평균 대상 WER (%)');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    save(fig,'tse_corrected_subgroups','진폭 처리 보정 후 조건별 대상 음성 인식 오류','동일한 저장 파형에 동일한 peak 정규화를 적용한 ASR 결과. 다른 실험 변수를 평균했다. 모든 조건은 같은 5개 음원 조합을 재사용하므로 독립 표본 수가 아니다.')
    rr=[r for r in paired if r['factor']!='all'];fig,ax=plt.subplots(figsize=(10,4.8))
    vals=np.array([r['mean']*100 for r in rr]);bounds=np.array([r['ci95'] for r in rr])*100
    labels=[{'K':'화자 수','SIR':'SIR','enrollment_seconds':'등록 길이'}[r['factor']]+' '+r['value'] for r in rr]
    ax.errorbar(vals,np.arange(len(rr)),xerr=np.stack([vals-bounds[:,0],bounds[:,1]-vals]),fmt='o',capsize=3)
    ax.set(yticks=np.arange(len(rr)),yticklabels=labels,xlabel='SpeakerBeam − 분리 출력 선택의 평균 WER 차이 (%p)')
    ax.axvline(0,color='gray',linestyle='--');ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    save(fig,'tse_corrected_intervals','조건별 방법 차이와 불확실성','음원 조합 5개를 재표집한 95% 부트스트랩 구간. 양수는 SpeakerBeam의 오류가 더 많다는 뜻이다. 개발 자료에 대한 사후 탐색 비교이며 다중 비교 보정을 하지 않았다.')
    fig,axes=plt.subplots(1,2,figsize=(11,3.8))
    for ax,method in zip(axes,methods):
        for present,label in [(True,'대상 화자 존재'),(False,'대상 화자 부재')]:
            vals=[r['metrics'][method]['projected_output_input_power_db'] for r in corrected if r['target_present']==present]
            ax.hist(vals,bins=np.linspace(-50,0,26),histtype='step',linewidth=2,label=label)
        stats=next(r for r in absence if r['method']==method)
        ax.set(title=f'{names[method]} · AUROC {stats["auroc"]:.3f}',xlabel='혼합 신호에 대한 출력 투영 전력비 (dB)',ylabel='조건 수');ax.legend(fontsize=8)
    save(fig,'tse_absence_scores','대상 화자 유무에 따른 출력 전력 점수','출력의 배율에 불변인 혼합 신호 투영값. 대상 화자 부재에서도 출력 에너지가 나타날 수 있다. AUROC는 이 표본의 기술 통계이며 실제 운용에서 정한 임곗값의 성능이 아니다. 전력비가 −50 dB 미만인 경우 원표에는 보존된다.')
    fig,axes=plt.subplots(1,2,figsize=(11,3.8))
    for ax,source,title in zip(axes,['clean_identity','wolf_identity'],['LibriSpeech clean','WOLF 헤드셋 · 주석 미검증']):
        for n in [2,4,6,8,10]:
            rr=[r for r in unknown if r['source']==source and r['N']==n]
            ax.plot([r['duration'] for r in rr],[100*r['eer'] if r['eer'] is not None else np.nan for r in rr],marker='o',label=f'N={n}')
        ax.set(title=title,xlabel='질의 음성 길이 (초)',ylabel='알려진/미등록 화자 구분 EER (%)');ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2)
    save(fig,'unknown_speaker_detection','등록되지 않은 화자의 검출','등록 후보들과의 최대 코사인 유사도로 알려진 화자와 미등록 화자를 구분했다. K=1 조건이며 겹침 중 미등록 화자 검출 결과가 아니다. EER 임곗값은 동일 표본에서 요약한 값으로, 독립 평가에서 보정된 운용 임곗값이 아니다.')
    dump(out/'figures.json',figures)
    dump(out/'completion.json',dict(status='completed',A3_trials=len(corrected),A3_condition_rows=len(groups),A3_paired_subgroups=len(paired),A3_absence_methods=len(absence),A1_unknown_conditions=len(unknown),figures=len(figures),new_model_inference=False,new_audio_device_access=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--prior',required=True);p.add_argument('--output',required=True);run(p.parse_args())
