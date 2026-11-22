"""Compare speech activity on five authors' outputs for the same published TEIDAN excerpt."""
from itertools import combinations
import json
from pathlib import Path
import re
import time

from bs4 import BeautifulSoup
from faster_whisper.utils import get_assets_path
from faster_whisper.vad import get_speech_timestamps,VadOptions
import numpy as np
import pandas as pd
import soundfile as sf

from evaluation.io import digest
from evaluation.intervals import activity_segments,duration,intersect,merge
from experiments.patse_asr_control import DEMO,SOURCES,verified_download
from experiments.figures import plt,save as save_figure
from scripts.serial_experiments import save

ROOT=Path('results/metrics/patse_author_activity')
AUDIO=Path('data_external/patse_teidan_demo')
METHODS={'PATSE':'PATSE','CSS(TIGER)':'CSS + oracle ID','Sortformer':'Sortformer + GSS','FastMNMF':'FastMNMF','DSB':'DSB + gate'}


def main():
    ROOT.mkdir(exist_ok=True);AUDIO.mkdir(exist_ok=True)
    tree=json.loads((SOURCES/'patse_demo_tree.json').read_text())['data']
    if tree['sha']!=DEMO or tree['truncated']:raise ValueError('Unverified source revision')
    files={row['path']:row['sha'] for row in tree['tree'] if row['type']=='blob'}
    def fetch(name):
        local=AUDIO/name
        if not local.is_file():
            blob=verified_download('https://raw.githubusercontent.com/exp-demos/PATSE-audio-demo/'+DEMO+'/'+name,files[name])
            work=local.with_suffix('.part');work.write_bytes(blob);work.replace(local)
        import hashlib
        data=local.read_bytes()
        if hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=files[name]:raise ValueError('Changed author blob')
        return local
    html=fetch('index.html')
    cfg=json.loads(Path('configs/patse_asr.json').read_text());vad=VadOptions(**cfg['silero'])
    old=Path('results/metrics/patse_original_asr');prior=json.loads((old/'protocol.json').read_text())
    if digest(Path(get_assets_path())/'silero_vad_v6.onnx')!=prior['vad_sha256']:raise ValueError('Different VAD weights')
    native={d['author_filename']:d for l in (old/'teidan_author_streams.jsonl').open() if (d:=json.loads(l))}
    tags=[];streams={};durations=[];lengths={};source_hash={}
    for node in BeautifulSoup(html.read_bytes(),'html.parser').select('audio > source'):
        card=node.find_parent(class_='card');title=card.h3.get_text(strip=True)
        name=node['src']
        match=next((v for k,v in METHODS.items() if k in title),None)
        file=fetch(name);source_hash[name]=digest(file)
        meta=sf.info(file);lengths[name]=dict(frames=meta.frames,sample_rate=meta.samplerate,channels=meta.channels)
        if match is None:continue
        if meta.samplerate!=16000 or meta.channels!=1:raise ValueError('Expected a single native 16 kHz extraction output')
        label=node.parent.find_previous_sibling('p').get_text(strip=True)
        slot=re.search(r'_([ABC])_398_27',name).group(1)
        samples=sf.read(file,dtype='float32')[0];start=time.perf_counter()
        spans=get_speech_timestamps(samples,vad,sampling_rate=16000);elapsed=time.perf_counter()-start
        turns=[(a['start']/16000,a['end']/16000) for a in spans]
        if match=='PATSE':
            orig=native[name]
            if orig['input_sha256']!=source_hash[name] or [(s['start'],s['end']) for s in orig['segments']]!=turns:
                raise ValueError('Existing PATSE native VAD segmentation differs')
        row=dict(method=match,display_label=label,file_slot=slot,file=name,input_sha256=source_hash[name],
                 sample_count=len(samples),native_rate=16000,vad_seconds=elapsed,intervals=turns)
        tags.append(row);streams.setdefault(match,{})[slot]=turns;durations.append(len(samples)/16000)
    if len(tags)!=15 or len(source_hash)!=16 or any(set(v)!=set('ABC') for v in streams.values()):raise ValueError('Incomplete author demo')
    # Each output contains the same named excerpt. Keep only its common native sample extent.
    common=min(durations);uem=[[0,common]];shares=[];pairing=[]
    for method,slots in streams.items():
        bins=np.zeros(4)
        for a,b,active in activity_segments(slots,uem):bins[len(active)]+=b-a
        if not np.isclose(bins.sum(),common):raise ValueError('Incomplete common clock')
        shares.append(dict(method=method,common_seconds=common,**{'active_'+str(i)+'_s':value for i,value in enumerate(bins)}))
    for left,right in combinations(streams,2):
        for slot in 'ABC':
            a=intersect(streams[left][slot],uem);b=intersect(streams[right][slot],uem)
            shared=duration(intersect(a,b));union=duration(merge(a+b))
            pairing.append(dict(left=left,right=right,file_slot=slot,intersection_s=shared,union_s=union,activity_iou=shared/union if union else None))
    table=pd.DataFrame(shares);fig,ax=plt.subplots(figsize=(5.85,2.6),layout='constrained')
    colors=['#d3d8d6','#547a83','#af6040','#634858'];left=np.zeros(len(table))
    for i in range(4):
        width=100*table['active_'+str(i)+'_s'].to_numpy()/common
        ax.barh(np.arange(len(table)),width,left=left,color=colors[i],height=.55,label=str(i));left+=width
    ax.set(yticks=range(len(table)),yticklabels=table.method,xlim=(0,100),xlabel='Common excerpt duration (%)')
    ax.invert_yaxis();fig.legend(loc='outside lower center',title='Output streams with detected speech',ncol=4,frameon=False,fontsize=7)
    name='patse_author_activity';save_figure(fig,name,'A common Silero VAD was applied to the three released speaker streams for each method on the same TEIDAN English conversation excerpt. The bars show the share of the common output duration with zero to three active streams. Publisher display names and file slots are preserved individually. These data describe between-output disagreement on one selected excerpt. Independent activity and word references are unavailable.',table)
    save(ROOT/'streams.json',dict(rows=tags,original_lengths=lengths));pd.DataFrame(pairing).to_csv(ROOT/'speaker_pairs.csv',index=False)
    save(ROOT/'summary.json',dict(source_revision=DEMO,source_sha256=source_hash,streams=len(tags),common_seconds=common,
         validated_patse_streams=len(native),stats=shares,figure=name,vad_sha256=prior['vad_sha256'],reference_ASR_receipts_verified=3,driver_sha256=digest(__file__),protocol_sha256=digest(old/'protocol.json'),
         input_labels='Use filename speaker slots for cross-method agreement. The author page displays speaker A on filename C and speaker C on filename A.',
         hashes={f:digest(ROOT/f) for f in ['streams.json','speaker_pairs.csv']},figure_data_sha256=digest(Path('results/tables')/(name+'.csv')),
         scope='One author-selected excerpt. No independent identity, turn or transcript truth; disagreement and coactivity cannot score miss or separation quality.'))


if __name__=='__main__':main()
