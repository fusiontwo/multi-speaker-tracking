"""Held source annotation scoring for one physical recording and its controls."""
import hashlib,itertools,json,re,sys,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.optimize import linear_sum_assignment
import meeteval
from meeteval.wer.wer.siso import siso_word_error_rate
from txt_norm import get_text_norm
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from corpus import score
base=here.parents[3]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
norm=get_text_norm('whisper_nsf')
sid='uma16-16s'
def segment(spk,words,start=0,end=16):
    return dict(session_id=sid,speaker=spk,words=words,start_time=start,end_time=end)
def normalize_words(words):
    text=' '.join(words)
    # NXT tokenizes clitics as separate XML elements.
    return norm(re.sub(r"\s+(?=['’]|n['’]t\b)","",text))
def annotation(z,folder,start,end,which):
    result=[]; notes=[]; raw=[]
    id_key='{http://nite.sourceforge.net/}id'
    for letter in 'ABCDEFGHI':
        stem=f'Bmr031.{letter}'
        words=list(ET.fromstring(z.read(f'{folder}/Words/{stem}.words.xml')))
        idx={w.get(id_key):i for i,w in enumerate(words)}
        segs=ET.fromstring(z.read(f'{folder}/Segments/{stem}.segs.xml'))
        seen=set()
        for s in segs:
            a,b=float(s.get('starttime')),float(s.get('endtime'))
            if b<=start or a>=end:continue
            selected=[]
            seq=[]
            for child in s:
                ids=re.findall(r'id\(([^)]+)\)',child.get('href',''))
                if ids:seq.extend(words[idx[ids[0]]:idx[ids[-1]]+1])
            for i,w in enumerate(seq):
                # APOSS and TRUNCW carry lexical content in addition to W.
                if w.tag!='w' or not re.search(r'[A-Za-z0-9]',w.text or ''):continue
                assert w.get(id_key) not in seen
                seen.add(w.get(id_key))
                x=w.get('starttime');y=w.get('endtime')
                # Every unanchored side is bounded by the nearest known adjacent
                # word boundary or this segment's edge. Preserve the XML order.
                left=float(x) if x else next((float(p.get('endtime') or p.get('starttime')) for p in reversed(seq[:i])
                                             if p.get('endtime') or p.get('starttime')),a)
                right=float(y) if y else next((float(p.get('starttime') or p.get('endtime')) for p in seq[i+1:]
                                              if p.get('starttime') or p.get('endtime')),b)
                assert left<=right+1e-8,(stem,left,right)
                keep={'midpoint': start<=(left+right)/2<end,
                      'contained':start<=left and right<=end and left<end,
                      'intersects':left<end and (right>start or right==left==start)}[which]
                if keep:
                    selected.append(w.text)
                    raw.append((s.get('participant'),w.get(id_key),w.text,left,right))
                    if not x or not y:notes.append([w.get(id_key),left,right])
            if selected:result.append(segment(s.get('participant'),normalize_words(selected),max(a,start)-start,min(b,end)-start))
    return result,notes,raw
def sscore(ref,h):
    rows=[segment(k,norm(re.sub(r'<\|[\d.]+\|>',' ',v))) for k,v in h.items()]
    return score(ref,rows or [segment('empty','')])
def der(reference,hypothesis,duration=16):
    # Sweep exact RTTM/annotation boundaries. Global one-to-one maximizes correct speaker-time.
    refs=sorted({s for a,b,s in reference}); hyps=sorted({s for a,b,s in hypothesis})
    co=np.zeros((len(refs),len(hyps)))
    d=dict(reference=0.,miss=0.,false_alarm=0.,confusion=0.,overlap=0.)
    boundaries=sorted({0,duration}|{max(0,min(duration,x)) for rs in (reference,hypothesis) for a,b,s in rs for x in (a,b)})
    potential=0.
    for a,b in zip(boundaries,boundaries[1:]):
        t=(a+b)/2
        r={s for x,y,s in reference if x<=t<y}; h={s for x,y,s in hypothesis if x<=t<y};dt=b-a
        d['reference']+=dt*len(r);d['miss']+=dt*max(0,len(r)-len(h));d['false_alarm']+=dt*max(0,len(h)-len(r))
        d['overlap']+=dt*(len(r)>1);potential+=dt*min(len(r),len(h))
        for sr,sh in itertools.product(r,h):co[refs.index(sr),hyps.index(sh)]+=dt
    ii,jj=linear_sum_assignment(-co)
    d['confusion']=max(0,potential-co[ii,jj].sum())
    d['der_percent']=100*sum(d[k] for k in ('miss','false_alarm','confusion'))/d['reference']
    return d
def main():
    p=read(base/'audit/uma16-dixtral-followup/result.json')
    prod=read(base/'audit/uma16-inference-20261203/metrics.json')
    ep=Path(prod['episode'])
    program=read(ep.parents[2]/'programs/Bmr031/program.json')
    assert program['source']['icsi']=='Bmr031' and program['window_s'][0]==180
    assert read(ep/'episode.json')['program_sha256']==program['sha256']
    assert read(ep/'qc.json')['content_start_frame']==p['source_content_start_frame']==229830
    assert sha(base/p['crop'])==p['crop_sha256'] and sha(here/'uma16-16s.wav')==p['mono_sha256']
    anno=base.parents[1]/'ICSI/annotations'
    archive_receipts={path:d for d,path in (line.split(maxsplit=1) for line in (anno.parent/'SHA256SUMS').read_text().splitlines())}
    for name in ('ICSI_core_NXT.zip','ICSI_plus_NXT.zip'):
        assert sha(anno/name)==archive_receipts['annotations/'+name]
    refsets={};notes={};named={}
    with zipfile.ZipFile(anno/'ICSI_core_NXT.zip') as z:
        for key,x,y,how in [('midpoint',180,196,'midpoint'),('contained',180,196,'contained'),
                            ('intersects',180,196,'intersects'),('wrong_time',196,212,'midpoint')]:
            refsets[key],notes[key],named[key]=annotation(z,'ICSI',x,y,how)
    lexical=refsets['midpoint']
    # These full words in the source MRT have APOSS split into a separate NXT node.
    assert any('it is not quite half' in row['words'] for row in lexical)
    assert any('there is a little' in row['words'] for row in lexical)
    with zipfile.ZipFile(anno/'ICSI_plus_NXT.zip') as z:
        parallel=annotation(z,'ICSIplus',180,196,'midpoint')[2]
        assert parallel==named['midpoint']
    est=base/'audit/uma16-dixtral-followup/transcript.json'
    cli=read(base/'audit/uma16-inference-20261203/dixtral-cli.json')
    assert sha(base/cli['output'])==cli['output_sha256'] and read(base/cli['output'])==read(est)
    dc=read(base/'audit/uma16-inference-20261203/dicow.json')
    assert sha(Path(dc['output']))==dc['sha256'][dc['output']]
    predictions={k:read(path)['per_speaker'] for k,path in
                 [('dixtral_estimated',est),('dixtral_oracle',here/'oracle.json'),('dicow_estimated',Path(dc['output']))]}
    scores={k:{s:sscore(ref,h) for s,ref in refsets.items()} for k,h in predictions.items()}
    by_target={}
    reference=refsets['midpoint']
    for name,pred in predictions.items():
        hyp=[segment(k,norm(re.sub(r'<\|[\d.]+\|>',' ',v))) for k,v in pred.items()]
        result,=meeteval.wer.cpwer(meeteval.io.SegLST(reference),meeteval.io.SegLST(hyp)).values()
        target=[]
        for r,h in result.assignment:
            left=' '.join(x['words'] for x in sorted(reference,key=lambda x:x['start_time']) if x['speaker']==r)
            right=' '.join(x['words'] for x in hyp if x['speaker']==h)
            rr=siso_word_error_rate(left,right)
            target.append(dict(reference_speaker=r,hypothesis_speaker=h,reference=left,hypothesis=right,
                               **{k:getattr(rr,k) for k in ('errors','length','insertions','deletions','substitutions')}))
        assert sum(x['errors'] for x in target)==result.errors
        by_target[name]=target
    empty=sscore(refsets['midpoint'],{})
    assert empty['deletions']==empty['length'] and empty['substitutions']==empty['insertions']==0
    for k,h in predictions.items():
        assert sscore(refsets['midpoint'],{f'anon{i}':v for i,v in enumerate(reversed(list(h.values())))})==scores[k]['midpoint']
    annotated=[(max(a,0),min(b,16),s['id'],lex) for s in program['participants'] for a,b,lex in s['segments_s'] if max(a,0)<min(b,16)]
    diar={}
    for model in ('community','diarizen','diarizen-v2','lseend','nemotron'):
        path=Path(prod['artifact_directory'])/(model+'.rttm')
        assert sha(path)==prod['results'][model]['output_sha256']
        h=[]
        for line in path.read_text().splitlines():
            f=line.split();assert f[1]==sid
            h.append((float(f[3]),float(f[3])+float(f[4]),f[7]))
        diar[model]={}
        for label,lexical in [('all_events',False),('lexical_turns',True)]:
            r=[v[:3] for v in annotated if v[3] or not lexical]
            assert der(r,r)['der_percent']<1e-8
            diar[model][label]=der(r,h)
    independent=read(here/'independent-der.json')['results']
    for model,conditions in diar.items():
        for k,ours in conditions.items():
            theirs=independent[model][k]
            for a,b in [('reference','total'),('miss','missed detection'),('false_alarm','false alarm'),('confusion','confusion')]:
                assert abs(ours[a]-theirs[b])<1e-6,(model,k,a,ours[a],theirs[b])
    out=dict(independent_pyannote_all_der_components_match=True,source_window=[180,196],capture_start_sample=229830,source_program=program['sha256'],
             word_archive_sha256=sha(anno/'ICSI_core_NXT.zip'),plus_archive_sha256=sha(anno/'ICSI_plus_NXT.zip'),
             NXT_core_plus_selected_words_and_timings_equal=True,reference=refsets['midpoint'],
             endpoint_bounds_for_selected_words=notes,raw_word_ids_midpoint=named['midpoint'],
             scores=scores,midpoint_per_speaker=by_target,empty_hypothesis=empty,permutation_controls_pass=True,
             hypothesis_sha256={k:sha(path) for k,path in [('dixtral_estimated',est),('dixtral_oracle',here/'oracle.json'),('dicow_estimated',Path(dc['output']))]},
             diarization_seconds=diar)
    (here/'scores.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v['midpoint'] for k,v in scores.items()})
if __name__=='__main__':main()
