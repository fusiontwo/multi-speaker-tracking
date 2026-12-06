"""Fail closed on drift in identity, coverage, matched comparisons, figure formats and report links."""
from shared import *
import csv,subprocess,re,datetime
import numpy as np,pandas as pd
from PIL import Image
from xml.etree import ElementTree as ET
from study import aligned
def run():
    checks={}
    def check(name,flag):
        assert bool(flag),name
        checks[name]=True
    def close(a,b):return np.allclose(a,b,atol=1e-7,rtol=1e-7)
    d=aligned();check('A aligned on unique identity and time keys',len(d)==902 and not d.duplicated(KEY).any());check('Four original error counts',(d[['Qwen','Astra','Spatial','Acoustic']].ne(d.speaker,axis=0).sum().to_numpy()==[595,360,107,45]).all())
    b=d[d.split=='eval_set'];check('B is official and a subset of A',len(b)==616 and b.meeting_id.nunique()==34)
    en=pd.read_csv(ROOT/'manifests/enrollment.csv');check('Enrollment IDs disjoint',not set(map(tuple,en[KEY].values))&set(map(tuple,d[KEY].values)))
    check('All registrations end before the target starts',np.all(d.start_time>=d.meeting_id.map(en.groupby('meeting_id').end_time.max())))
    steps=pd.read_csv(RES/'original_audit_steps.csv');old=pd.read_csv(RES/'original_figure_audit.csv');rend=pd.read_csv(RES/'original_visual_replay.csv')
    check('31 historical scorers completed',len(steps)==31 and not steps.returncode.any())
    check('38 archived source tables accounted for',len(old)==38 and set(old.loc[~old.numeric_and_text_equal,'figure'])<= {'M6'} and sum(~old.emitted_by_current_script)==1)
    check('12 original plots visually reproduced',len(rend)==12 and rend.complete_file_formats.all() and not rend.changed_pixels.any())
    j=pd.read_csv(DATA/'condition_joint.csv');a=j[j.population=='B official'];check('B angular/duration cells partition actual population',len(a)==20 and a.n.sum()==616 and close(a.loc[a.n>0,['v_only','s_only','both','neither']].sum(axis=1),100))
    c=pd.read_csv(DATA/'channel_trials.csv',dtype={'core':str,'expanded':str});check('74 mask/delay/history conditions on the same keys',len(c)==74*616 and not c.duplicated(KEY+['core','expanded','delay','history']).any())
    fixed=c[c.policy=='fixed'].set_index(KEY+['core']).pred
    g=c[(c.policy=='dynamic')&(c.delay==c.history)&c.request]
    # A nested 6-channel mask need not be the global fixed-6 optimum. Check against all individually measured masks.
    masks=pd.read_csv(DATA/'all_masks_eval.csv.gz',dtype={'mask':str}).set_index(KEY+['mask']).pred
    ii=pd.MultiIndex.from_frame(g[KEY+['expanded']].rename(columns={'expanded':'mask'}));check('Full-history decisions equal independent full expanded mask',np.array_equal(masks.reindex(ii).to_numpy(),g.pred.to_numpy()))
    check('64 exhaustive held-out masks and 64 development masks',len(masks)==64*616 and len(pd.read_csv(DATA/'channel_dev_exhaustive.csv'))==64*147)
    r=pd.read_csv(RES/'policy_rates.csv');p=r.query("protocol=='detected'");check('Single-slot gate preserves DER miss/FA for all budgets',p.n.eq(3324).all() and close(p.miss,p.miss.iloc[0]) and close(p.fa,p.fa.iloc[0]))
    for _,t in p[p.budget!='baseline'].groupby('budget'):
        for m,base,rand in [('oracle','uncertainty','random'),('oracle_pre_value','pre_value_post_veto','random_pre_value')]:
            if m not in set(t.method):continue
            t1=t.set_index('method');check('Oracle budget/order '+m+' '+str(t.budget.iloc[0]),t1.loc[m,'der']<=t1.loc[base,'der']+1e-7 and t1.loc[m,'calls']==t1.loc[base,'calls']==t1.loc[rand,'calls'])
    check('DER independently agrees with NIST',pd.read_csv(RES/'external_der_check.csv').difference.abs().max()<.03)
    transport=pd.read_csv(RES/'transport_output_capacity.csv');transport_check=pd.read_csv(RES/'transport_nist_check.csv')
    check('Native and one-ID oracle independently NIST-scored on 56 external meetings',transport[transport.model=='Community-1'].meetings.sum()==56 and transport[transport.model=='DiariZen v2'].meetings.sum()==36 and transport[transport.scope!='primary'].meetings.sum()==40 and len(transport_check)==56 and transport_check.difference_s.abs().max()<.05)
    for row in pd.read_csv(RES/'transport_input_hashes.csv').itertuples():
        check('Cross-corpus input hash '+row.corpus+' '+row.model+' '+Path(row.path).name,hashlib.sha256(Path(row.path).read_bytes()).hexdigest()==row.sha256)
    cap=pd.read_csv(DATA/'capacity_floor.csv')
    check('Capacity decomposes per meeting',close(cap.one_label_per_segment_floor,cap[['overlap_cardinality_miss','detector_uncovered_speech','fixed_fa','oracle_interval_conf']].sum(axis=1)))
    proj=pd.read_csv(RES/'projection_rates.csv');check('Matched output intervention preserves 303 observations',len(proj)==3 and proj.voice.eq(303).all())
    for name,k in [('timing',2898),('timing_census',9972),('track_cost',16620)]:
        n=sum(len(pd.read_csv(p)) for p in (RES/name).glob('*.csv'));check(name+' waveform replay complete',n==k)
    rir=pd.concat([pd.read_csv(p) for p in (RES/'rir_joint').glob('*.csv')]);check('Crossed RIR source count',len(rir)==8736 and rir.recording.nunique()==16 and rir.pair.nunique()==8)
    lang=pd.read_csv(RES/'language_input_audit.csv');check('Every hosted job has a matching raw response',lang[lang.domain.str.startswith('Astra')].n.sum()==len(readj(RES/'astra_controls/design.json')))
    check('Local 15-condition and AMI 3-condition panels',lang[lang.domain=='NOTSOFAR B'].n.sum()==510 and lang[lang.domain=='AMI'].n.sum()==213)
    front=pd.read_csv(RES/'frontend_receipts.csv');check('Full detector census matches archived activity',len(front)==34 and front.identical_activity_up_to_track_renaming.all())
    reference_cpu=0
    for p in sorted((RES/'frontend_cost').glob('MTG*.json')):
        raw=readj(p);archived=readj(src(12)/'diarizen_native'/p.name)
        def track_groups(intervals):
            groups={}
            for interval in intervals:
                groups.setdefault(interval['speaker'],[]).append((round(interval['a'],6),round(interval['b'],6)))
            return sorted(sorted(group) for group in groups.values())
        check('Replayed anonymous track partition '+p.stem,track_groups(raw['raw'])==track_groups(archived))
        reference_cpu+=raw['cpu_s']
    costs=pd.concat([pd.read_csv(p) for p in (RES/'timing_census').glob('MTG*.csv')])
    base=costs[costs.method=='uniform'].cpu_ms.sum()/1000
    gated=costs[costs.method=='gate']
    scope=pd.read_csv(RES/'pipeline_cost_scope.csv').query("population=='all 34 official meetings' and method=='census_gate'").iloc[0]
    check('F4 raw-to-CPU reduction has the full detector denominator',
          gated.called.sum()==807 and close(scope.frontend_cpu_s,reference_cpu) and
          close(scope.whole_cpu_pct_saved,100*(base-gated.cpu_ms.sum()/1000)/(reference_cpu+base)))
    pipe=pd.read_csv(RES/'direct_pipeline_timing.csv');check('Two directly timed end-to-end policies on 3 recordings',len(pipe)==6 and pipe.identical_ids.all())
    for p in sorted((RES/'pipeline_wall').glob('MTG*.json')):
        direct=readj(p);reference=pd.read_csv(RES/'track_cost'/(direct['meeting_id']+'.csv'),keep_default_na=False)
        check('Uncached pipeline labels '+p.stem,direct['labels']==reference.loc[reference.method==direct['method'],'prediction'].tolist())
    fontrows=[]
    render=HERE/'logs/render';render.mkdir(exist_ok=True)
    for f in sorted((HERE/'figures').glob('F*.pdf')):
        tt=subprocess.check_output(['pdffonts',str(f)],text=True)
        check(f.stem+' embedded Times',bool(re.search(r'TimesNewRoman[^\n]+yes\s+yes',tt)))
        svg=ET.parse(f.with_suffix('.svg'));check(f.stem+' editable vector text',len(svg.findall('.//{http://www.w3.org/2000/svg}text'))>0)
        with Image.open(f.with_suffix('.png')) as pic:
            dpi=pic.info['dpi'];check(f.stem+' PNG at least 300 dpi',min(dpi)>=300)
            fontrows.append(dict(figure=f.stem,pixels='x'.join(map(str,pic.size)),dpi=dpi[0],embedded='Times New Roman, CID TrueType',editable_svg=True))
        subprocess.run(['pdftoppm','-scale-to','1000','-png','-singlefile',str(f),str(render/f.stem)],check=True)
    check('Seven empirical figures',len(fontrows)==7);pd.DataFrame(fontrows).to_csv(RES/'figure_formats.csv',index=False)
    sheet=Image.new('RGB',(1460,1120),'#dddddd')
    for i,p in enumerate(sorted(render.glob('F*.png'))):
        with Image.open(p) as img:
            img.thumbnail((728,277))
            sheet.paste(img,((i%2)*730,(i//2)*280))
    sheet.save(render/'contact.png')
    receipt=RES/'VERIFICATION.json'
    for name in ['README.md','MOTIVATION_AND_DESIGN.md','AUDIT.md','METHODS.md','FIGURES.md','LANGUAGE.md','COST_SCOPE.md']:
        path=HERE/name;text=path.read_text()
        broken=[link for link in re.findall(r'\]\(([^)]+)\)',text) if not link.startswith(('https://','http://','#')) and (HERE/link)!=receipt and not (HERE/link).exists()]
        assert not broken,(name,broken)
        check(name+' local links',True)
    writej(receipt,dict(checked_at=datetime.datetime.now().astimezone().isoformat(),checks=checks,independent_units='paired meetings; rooms/rosters sensitivity; RIR dry pairs; hardware timing conditional on host'))
if __name__=='__main__':run()
