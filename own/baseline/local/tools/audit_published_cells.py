"""Read publisher PDF rows, release-card rows and the signed figure data into the registered metric cells."""
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess

from publish_protocol_audit import base, ev, root, read, source_cell, write

number=r'-?\d+(?:\.\d+)?'


@lru_cache(None)
def pdf(model,mode='layout'):
    file=root/'docs'/(model+'.pdf')
    expected=next(r['sha256'] for r in read(ev/'paper-files.json') if r['file']==file.name)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==expected
    return subprocess.check_output(['pdftotext','-'+mode,file,'-'],text=True)


@lru_cache(None)
def card(m):
    path=root/'models'/m/'README.md'
    raw=path.read_bytes()
    lock=read(base/'locks/hub.json')[m]['files']['README.md']
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==lock['blob']
    return raw.decode()


def unique(text,expr):
    matches=re.findall(expr,text,re.M)
    assert len(matches)==1,(expr,len(matches))
    return matches[0]


def nums(s):
    return [float(v) for v in re.findall(number,s)]


def lookup(r):
    model,ds,c,k=r['model'],r['dataset'],r['condition'],r['metric']
    if model=='community':
        name=ds.split()[0]
        if name=='DIHARD': name='DIHARD 3'
        if name=='AMI':
            name='AMI'
            ds_match=r'.*?\('+c.upper()+r'\)'
        else:
            ds_match=''
        s=unique(card(model),r'^\| \['+re.escape(name)+r'\][^\n|]*'+ds_match+r'\s*\|[^|]+\|\s*('+number+r')\s*\|')
        return float(s)
    if model=='diarizen':
        names=['AMI SDM','AISHELL-4 test','AliMeeting test','NOTSOFAR-1 SC','MSDWild few.val','DIHARD3 full','RAMC test','VoxConverse v0.3 test']
        table=pdf(model).split('TABLE VIII\n',1)[1].split('State-of-the-art by submission',1)[0].split('WavLM Large',1)[1]
        pattern=r'^\s*'+(r'w/ 4spk overlap powerset\s+' if '4-speaker' in c else '')+r'80%\s+16s\s+16s\s+([\d. \t]+)$'
        return nums(unique(table,pattern))[names.index(ds)]
    if model=='dicow':
        table=pdf(model).split('Table 1. tcpWER',1)[1].split('Table 2.',1)[0]
        prefix=r'\+ augmentations \[DiCoW v3\.3\]' if c.startswith('oracle') else r'DiCoW v3\.3'
        names=['NOTSOFAR-1 Small-SDM','AMI SDM','AMI IHM-mix','LibriSpeechMix 1 speaker','LibriSpeechMix 2 speakers',
               'LibriSpeechMix 3 speakers','Libri2Mix both','Libri2Mix clean','Libri3Mix both','Libri3Mix clean']
        return nums(unique(table,r'^[ \t]*'+prefix+r'[ \t]+([\d. \t]+)$'))[names.index(ds)]
    if model=='nemotron':
        table=re.split(r'^#{1,6} ',card(model).split('#### '+ds+'\n',1)[1],maxsplit=1,flags=re.M)[0]
        header=next(s for s in table.splitlines() if s.startswith('| Model'))
        line=unique(table,r'^\| `Nemotron-3-Diarization`[ ]*\| '+re.escape(c)+r'\s+\|(.+)$')
        values=[float(v.strip().strip('*')) for v in line.strip('| ').split('|')]
        headings=header.strip('| ').split('|')[2:]
        assert len(headings)==len(values)
        if k in ('DER_percent','SCA_percent','speaker_count_MAE'):
            v=values[{'DER_percent':-3,'SCA_percent':-2,'speaker_count_MAE':-1}[k]]
            if k=='DER_percent' and c!='0.64 s':
                proof=read(ev/'inputs/nemo-paper-table1.json')
                assert proof['paper_targets'][c.split()[0]][ds]==v
            return v
        group=k.removeprefix('DER_').removesuffix('_spk_percent').replace('_','–')
        idx,=[i for i,h in enumerate(headings) if re.search(r'\('+group+r' spk\)',h.replace('-','–'))]
        return values[idx]
    if model=='lseend':
        rows=[nums(s) for s in re.findall(r'^LS-EEND \(prop\.\) 1 ([\d. ]+)$',pdf(model,'raw'),re.M)]
        assert [len(x) for x in rows]==[8,6,3,3,3,3,2,2]
        if ds.startswith('Sim'): return rows[0][int(ds[3])-1]
        if ds.startswith('AMI'): return rows[6+int('oracle SAD' in c)][0 if ds.endswith('dev') else 1]
        if ds.startswith('CALLHOME'):
            return rows[1][-1 if k=='DER_percent' else int(k.split('_')[1])-2]
        return rows[(2 if ds.startswith('DIHARD II ') else 4)+int('oracle SAD' in c)][
            ['DER_at_most_4_spk_percent','DER_at_least_5_spk_percent','DER_percent'].index(k)]
    if model=='moss':
        table=pdf(model).split('Dataset        Metric',1)[1].split('Note: GPT-4o',1)[0]
        groups=re.findall(r'CER \(↓\)[^\n]*?('+number+r')\s*\n\s*(\S+)\s+cpCER \(↓\)[^\n]*?('+number+r')\s*\n\s*Δcp \(↓\)[^\n]*?('+number+r')\s*$',table,re.M)
        values,=[(float(a),float(b),float(d)) for a,n,b,d in groups if n.lower()==ds.lower()]
        return values[['CER_percent','cpCER_percent','delta_cp_pp'].index(k)]
    if model=='phasecoder':
        if 'task 3' in c:
            return float(unique(pdf(model),r'(?m)^reasoning tasks\.\s+('+number+r')°, showing slightly degraded'))
        prefix='1.5M Small' if '1.5M' in c else '6M Medium'
        line=unique(pdf(model),r'^[ \t]*PhaseCoder-'+re.escape(prefix)+r' \(ours\)\s+[\d.]+M\s+([^\n]+)')
        return nums(line)[2*['RSL2019 dev','RSL2019 test','LOCATA dev+eval'].index(ds)+int(k=='Acc10_percent')]
    if model=='dixtral':
        if ds.startswith('NSF-QA'):
            line=unique(pdf(model),r'Dixtral \(finetuned\)\s+([\d. \t]+)$')
            return nums(line)[['content_accuracy','emotion_accuracy','gender_accuracy','ROUGE-L'].index(k)]
        line=unique(pdf(model),r'^[ \t]*QA\+Summ ft[ \t]+([\d. \t]+)$')
        return nums(line)[['NOTSOFAR-1 Small-SDM','AMI SDM','LibriSpeechMix 1 speaker','LibriSpeechMix 2 speakers',
                            'LibriSpeechMix 3 speakers','Mixer 6 CH4'].index(ds)]
    if model=='arraydps':
        text=pdf(model,'raw')
        policy=c.split(',')[1].split()[0]
        expression=re.escape(policy)+(r'[∗*]?' if policy.endswith('Max') else '')
        rows=re.findall(r'^\d+[a-z] '+expression+r'(?=[ \n])([\s\S]+?)(?=^\d+[a-z] )',text,re.M)
        assert len(rows)==6,(policy,len(rows))
        row=rows[[1,2,4,5,6,7].index(int(c.split(',')[0].split()[-1]))]
        metric=k.removesuffix('_within_mix_std')
        i=['SDR_dB','SI_SDR_dB','PESQ','eSTOI'].index(metric)
        if policy=='ArrayDPS-A':
            pairs=re.findall('('+number+r')\s*±\s*('+number+')',row)
            assert len(pairs)==4
            return float(pairs[i][int(k.endswith('_within_mix_std'))])
        assert len(nums(row))==4
        return nums(row)[i]
    assert model=='spatex'
    table=source_cell(r)[0]
    if table=='Figure 2':
        doc=read(ev/'inputs/spatex-figure2-targets.json')
        a=int(c.split()[-2]) if c.endswith(' deg') else 0
        key='DOA_drift_deg' if k=='DOA_drift_deg' else 'SI_SNRi_dB'
        v=doc['magnitudes']['fixed-4' if 'fixed-array training' in c else 'variable-array'][str(a)]
        return v[key]
    if table=='Table 3':
        label='fixed-4' if 'fixed-array training' in c else 'variable-array'
        line=unique(pdf(model),r'^[ \t]*SPATEX \('+label+r'\)\s+4.57[ \t]+([\d.]+[ \t]+[\d.]+[ \t]+[\d.]+)')
        return nums(line)[['reference_scale_invariant_signal_noise_ratio_i','delta_IPD_mean','delta_ITD_gccphat_mean'].index(k)]
    if table=='Table 2':
        vals=nums(unique(pdf(model),r'^[ \t]*SPATEX\s+4.57\s+([\d. \t]+)$'))
        return vals[['2–8 matched','2–8 unmatched','9–10 matched','9–10 unmatched'].index(c)]
    matched,unmatched=re.findall(r'^\s*Shared \(SPATEX\)\s+✓\s+✓\s+([\d. \t]+)$',pdf(model),re.M)
    return nums(matched if c=='2–8 matched' else unmatched)[['reference_scale_invariant_signal_noise_ratio_i','reference_signal_noise_ratio_i',
        'pesq_nb','stoi','delta_IPD_mean','delta_ITD_gccphat_mean','delta_ILD_mean','DOA_drift_deg','Pres_at_5_percent'].index(k)]


def main():
    results=[]
    for r in csv.DictReader((ev/'results.csv').open()):
        try:
            value=lookup(r)
        except Exception as err:
            raise RuntimeError((r['model'],r['dataset'],r['condition'],r['metric'])) from err
        results.append(dict(model=r['model'],dataset=r['dataset'],condition=r['condition'],metric=r['metric'],
                            source_cell=source_cell(r),publisher_value=value,registered=float(r['published']),
                            matches=abs(value-float(r['published']))<1e-10))
    print(Counter(r['model'] for r in results),[r for r in results if not r['matches']],flush=True)
    write(ev/'inputs/published-cell-audit.json',json.dumps(dict(metric_cells=results),indent=2,ensure_ascii=False)+'\n')
    assert len(results)==394 and all(r['matches'] for r in results)


if __name__=='__main__':
    main()
