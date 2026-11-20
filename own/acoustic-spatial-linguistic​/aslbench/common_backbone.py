"""One learned pair-affinity network, eight fixed A/S/L feature removals.

All conditions share ASR words, boundaries, encoders, MLP parameters and the
calibration-selected clustering threshold. This supplements the original
multi-pipeline D experiment; it is not a content-recovery system.
"""
import argparse
import gc
import itertools
import json
import time
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from scipy.cluster.hierarchy import linkage,fcluster,cut_tree
from scipy.spatial.distance import squareform
from .common import ROOT,SR,dump,load_manifest,load_audio,safe_id,sha,progress
from .models import AcousticModels
from .spatial import extract
from .language_experiment import lexical_matches
from .diar_experiment import cp_scores
from .metrics import diarization,wer,paired_cluster_ci


MASKS={'+'.join(letter for letter,flag in zip('ASL',mask) if flag) or 'None':np.array(mask,np.float32) for mask in itertools.product([0,1],repeat=3)}


def normalize_rows(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def spatial_vector(x):
    if len(x)<512:x=np.pad(x,((0,512-len(x)),(0,0)))
    features=extract(x);z=features['stft'];freq=features['freq'];vectors=[]
    for low,high in zip([200,400,700,1100,1700,2500,3500,4800],[400,700,1100,1700,2500,3500,4800,6500]):
        v=z[:,(freq>=low)&(freq<high)];cross=np.sum(v[:,:,:1]*v[:,:,1:].conj(),axis=(0,1))
        energy=np.sum(abs(v)**2,axis=(0,1));coherence=cross/np.sqrt(np.maximum(energy[0]*energy[1:],1e-20))
        ild=np.clip(10*np.log10((energy[0]+1e-20)/(energy[1:]+1e-20)),-40,40)/40
        vectors.extend([coherence.real,coherence.imag,ild])
    return normalize_rows(np.concatenate(vectors)[None].astype(np.float32))[0]


def units_for_window(hyp,start,end):
    words=[dict(w,start=w['start']-start,end=w['end']-start,speaker='anonymous') for w in hyp['asr']['words'] if w['start']>=start and w['end']<=end]
    # ASR boundaries, never baseline diarization IDs or reference boundaries.
    groups=[];assigned=set()
    for seg in hyp['asr']['segments']:
        indices=[i for i,w in enumerate(words) if i not in assigned and seg['start']<=start+(w['start']+w['end'])/2<=seg['end']]
        if indices:groups.append(indices);assigned.update(indices)
    groups.extend([[i] for i in range(len(words)) if i not in assigned]);groups.sort(key=lambda g:words[g[0]]['start'])
    units=[]
    for group in groups:
        current=[]
        for i in group:
            if current and words[i]['end']-words[current[0]]['start']>12:
                units.append(current);current=[]
            current.append(i)
        if current:units.append(current)
    return words,[dict(start=min(words[i]['start'] for i in indices),end=max(words[i]['end'] for i in indices),
        text=' '.join(words[i]['word'] for i in indices),word_indices=indices) for indices in units]


def prepare(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True);prior=Path(args.prior).resolve()
    selection=json.loads((Path(args.extension)/'protocol.json').read_text())['selection']
    dev=sorted(r['meeting'] for r in selection['dev']);order=np.random.default_rng(20261116).permutation(len(dev));training=[dev[i] for i in order[:24]];calibration=[dev[i] for i in order[24:]]
    dump(out/'protocol.json',dict(training_meetings=training,calibration_meetings=calibration,test_meetings=[r['meeting'] for r in selection['test']],
        windows_per_meeting=4,selection='Four equally spaced <=20-second windows, one sorted multichannel device per meeting; include every window with reference words',
        A='ECAPA embedding cosine between fixed ASR units',S='Cosine between band-averaged normalized cross-channel coherence and ILD vectors, 7 observed channels, no geometry assumption',
        L='Cosine between frozen Qwen2.5-3B hidden representations of each ASR unit with +/-2 ASR-unit text context; no speaker IDs or reference text in encoder input',
        common_features=['normalized temporal separation','duration ratio'],
        predictor='Single 8 -> 32 -> 16 -> 1 ReLU MLP; 3 modality similarities, 3 access bits, 2 common features; all eight masks trained jointly; identical weights at evaluation',
        training='60 epochs, Adam lr .001, minibatch 512, seed 20261116; development train meetings only; clip-normalized pair weights followed by global binary-class reweighting',
        labels='Training only: one-to-one lexical reference matches, unit coverage >=0.5 and dominant matched-word speaker fraction >=0.8; ambiguous units excluded only from training pairs',
        calibration='One shared threshold selected on the remaining 12 development meetings by mean word-interval DER across all eight masks; threshold grid .2,.3,.4,.5,.6,.7,.8',
        evaluation='All predicted ASR units kept, raw text/times identical in all conditions; unknown count plus reference-count oracle separately; cpWER/tcpWER and word-interval DER',
        limits='Single-speaker label per ASR unit cannot represent within-unit overlap; transcript recovery is held fixed, not attempted; common backbone control does not equal universal causal effect of modality'))
    models=AcousticModels(asr=False,embedding=True);paths=[]
    for split in ['dev','test']:
        records={r['id']:r for r in load_manifest('notsofar',split)}
        for chosen in selection[split]:
            row=records[chosen['id']];folder=prior/('notsofar_'+split)/safe_id(row['id']);hyp=json.loads((folder/'hypotheses.json').read_text());duration=row['num_samples']/SR
            for index,start in enumerate(np.linspace(0,max(0,duration-20),4)):
                end=min(start+20,duration);reference=[]
                for segment in row['segments']:
                    ww=[w for w in segment.get('words',[]) if w['start']>=start and w['end']<=end]
                    if ww:reference.append(dict(speaker=segment['speaker'],text=' '.join(w['symbol'] for w in ww),start=ww[0]['start']-start,end=ww[-1]['end']-start,words=[dict(w,start=w['start']-start,end=w['end']-start) for w in ww]))
                if not reference:continue
                path=out/'features'/split/(safe_id(row['id'])+f'_{index}');path.mkdir(parents=True,exist_ok=True);paths.append(path)
                if (path/'acoustic_spatial.npz').exists():continue
                words,units=units_for_window(hyp,start,end);matches=lexical_matches(reference,words);audio=load_audio(row,start,end);aa=[];ss=[]
                for unit in units:
                    a=max(0,round(unit['start']*SR));b=min(len(audio),max(a+1,round(unit['end']*SR)))
                    aa.append(models.embed(audio[a:min(b,a+4*SR),0]));ss.append(spatial_vector(audio[a:b]))
                    selected=[matches[i] for i in unit['word_indices'] if i in matches]
                    label=max(set(selected),key=selected.count) if selected else None
                    unit['training_label']=label if len(selected)>=.5*len(unit['word_indices']) and selected.count(label)>=.8*len(selected) else None
                dump(path/'case.json',dict(id=path.name,split=split,meeting=chosen['meeting'],source_id=row['id'],start=float(start),end=float(end),ref=reference,words=words,units=units))
                np.savez_compressed(path/'acoustic_spatial.npz',A=np.asarray(aa,np.float32).reshape(len(units),192),S=np.asarray(ss,np.float32).reshape(len(units),144))
            progress('common_backbone_features',meeting=chosen['meeting'],split=split)
    del models;gc.collect();torch.cuda.empty_cache()
    from transformers import AutoTokenizer,AutoModel
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/text',local_files_only=True);tokenizer.padding_side='left';tokenizer.truncation_side='left'
    model=AutoModel.from_pretrained(ROOT/'models/text',local_files_only=True,torch_dtype=torch.float16,device_map='cuda',attn_implementation='sdpa').eval()
    for path in paths:
        if (path/'language.npz').exists():continue
        case=json.loads((path/'case.json').read_text());units=case['units'];vectors=[]
        for offset in range(0,len(units),8):
            batch=units[offset:offset+8];texts=[];lengths=[]
            for i,unit in enumerate(batch,offset):
                context='\n'.join(u['text'] for j,u in enumerate(units[max(0,i-2):i+3],max(0,i-2)) if j!=i)
                texts.append('Nearby transcript:\n'+context+'\nCurrent utterance:\n'+unit['text'])
                lengths.append(max(1,len(tokenizer(unit['text'],add_special_tokens=False)['input_ids'])))
            tokens=tokenizer(texts,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
            with torch.inference_mode():hidden=model(**tokens).last_hidden_state
            for i,n in enumerate(lengths):vectors.append(hidden[i,-min(n,int(tokens.attention_mask[i].sum())):].float().mean(0).cpu().numpy())
        features=np.stack(vectors) if vectors else np.zeros((0,model.config.hidden_size),np.float32)
        np.savez_compressed(path/'language.npz',L=normalize_rows(features));progress('common_text_features',case=path.name)
    dump(out/'features_complete.json',dict(status='completed',cases=len(paths),expected_files=len(paths)*3))


def pair_data(path):
    case=json.loads((path/'case.json').read_text());units=case['units'];a=np.load(path/'acoustic_spatial.npz');l=np.load(path/'language.npz')['L']
    vectors=[normalize_rows(a['A']),normalize_rows(a['S']),normalize_rows(l)];pairs=list(itertools.combinations(range(len(units)),2));features=[];labels=[]
    for i,j in pairs:
        left,right=units[i],units[j];gap=max(0,right['start']-left['end'])/20;dur1=max(left['end']-left['start'],.01);dur2=max(right['end']-right['start'],.01)
        features.append([float(v[i]@v[j]) for v in vectors]+[min(gap,1.),min(dur1,dur2)/max(dur1,dur2)])
        labels.append(-1 if left['training_label'] is None or right['training_label'] is None else int(left['training_label']==right['training_label']))
    return case,np.asarray(features,np.float32).reshape(-1,5),np.asarray(labels),pairs


def predictor():return torch.nn.Sequential(torch.nn.Linear(8,32),torch.nn.ReLU(),torch.nn.Linear(32,16),torch.nn.ReLU(),torch.nn.Linear(16,1))


def masked_input(x,mask):return np.concatenate([x[:,:3]*mask,np.broadcast_to(mask,(len(x),3)),x[:,3:]],axis=1).astype(np.float32)


def cluster_units(case,probabilities,pairs,threshold,known=False):
    n=len(case['units']);labels=np.zeros(n,int)
    if n>1:
        matrix=np.zeros((n,n))
        for (i,j),p in zip(pairs,probabilities):matrix[i,j]=matrix[j,i]=1-p
        tree=linkage(squareform(np.clip(matrix,0,1),checks=False),method='average')
        labels=cut_tree(tree,n_clusters=min(n,len({s['speaker'] for s in case['ref']}))).ravel() if known else fcluster(tree,1-threshold,criterion='distance')
    words=[dict(w) for w in case['words']]
    for unit,label in zip(case['units'],labels):
        for i in unit['word_indices']:words[i]['speaker']='spk_'+str(label)
    return words


def run_model(args):
    out=Path(args.output).resolve();protocol=json.loads((out/'protocol.json').read_text());torch.set_num_threads(2);torch.manual_seed(20261116)
    dataset={split:[pair_data(p.parent) for p in sorted((out/'features'/split).glob('*/case.json'))] for split in ['dev','test']}
    training=[d for d in dataset['dev'] if d[0]['meeting'] in protocol['training_meetings']];calibration=[d for d in dataset['dev'] if d[0]['meeting'] in protocol['calibration_meetings']]
    if {d[0]['meeting'] for d in training}&{d[0]['meeting'] for d in calibration}:raise ValueError('Training/calibration leakage')
    xx=[];yy=[];weights=[]
    for case,x,y,pairs in training:
        good=y>=0
        if not good.any():continue
        xx.append(x[good]);yy.append(y[good]);weights.append(np.full(good.sum(),1/good.sum(),np.float32))
    x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(weights)
    if len(set(y))!=2:raise ValueError('Training pairs must contain both classes')
    model=predictor();optimizer=torch.optim.Adam(model.parameters(),lr=.001);rng=np.random.default_rng(20261116)
    batch_x=np.concatenate([masked_input(x,m) for m in MASKS.values()]);batch_y=np.tile(y,len(MASKS));batch_w=np.tile(w,len(MASKS));batch_w*=np.where(batch_y==1,.5/np.mean(y==1),.5/np.mean(y==0));batch_w/=batch_w.mean()
    inputs=torch.from_numpy(batch_x);targets=torch.tensor(batch_y,dtype=torch.float32);weight=torch.tensor(batch_w,dtype=torch.float32);losses=[]
    model.train()
    for epoch in range(60):
        order=rng.permutation(len(inputs));total=0.
        for start in range(0,len(order),512):
            indices=order[start:start+512];optimizer.zero_grad();prediction=model(inputs[indices]).squeeze(1)
            loss=(torch.nn.functional.binary_cross_entropy_with_logits(prediction,targets[indices],reduction='none')*weight[indices]).mean();loss.backward();optimizer.step();total+=float(loss.detach())*len(indices)
        losses.append(total/len(inputs))
    model.eval();torch.save(model.state_dict(),out/'shared_model.pt');dump(out/'training.json',dict(epochs=60,pairs=len(y),positive_pairs=int(y.sum()),losses=losses,parameters=sum(p.numel() for p in model.parameters()),training_meetings=protocol['training_meetings']))
    def predict(x,mask):
        with torch.no_grad():return torch.sigmoid(model(torch.from_numpy(masked_input(x,mask)))).numpy().ravel()
    calibrated=[(case,pairs,{name:predict(x,mask) for name,mask in MASKS.items()}) for case,x,y,pairs in calibration]
    curve=[]
    for threshold in [.2,.3,.4,.5,.6,.7,.8]:
        groups={}
        for case,pairs,probabilities in calibrated:
            for name,probability in probabilities.items():
                words=cluster_units(case,probability,pairs,threshold);value=diarization(case['ref'],words,case['end']-case['start'])['der']
                groups.setdefault(case['meeting'],[]).append(value)
        curve.append(dict(threshold=threshold,meeting_mean_der=float(np.mean([np.mean(v) for v in groups.values()]))))
    chosen=min(curve,key=lambda r:(r['meeting_mean_der'],-r['threshold']))['threshold']
    dump(out/'frozen_decision.json',dict(threshold=chosen,curve=curve,model_sha256=sha(out/'shared_model.pt'),test_metrics_used_for_selection=False,rule='One threshold for all eight masks; only development calibration meetings used'))
    count=0
    for case,x,y,pairs in dataset['test']:
        conditions={};reference=dict(id=case['id'],segments=case['ref']);text=' '.join(w['word'] for w in case['words'])
        for name,mask in MASKS.items():
            probability=predict(x,mask)
            for known in [False,True]:
                words=cluster_units(case,probability,pairs,chosen,known)
                if ' '.join(w['word'] for w in words)!=text:raise ValueError('Feature ablation changed transcript')
                conditions[name+('_known' if known else '_unknown')]=dict(**cp_scores(reference,words),word_interval_diarization=diarization(case['ref'],words,case['end']-case['start']),predicted_words=words)
        dump(out/'evaluation'/case['id']/'result.json',dict(case=case['id'],meeting=case['meeting'],conditions=conditions,word_units=len(case['units']),threshold=chosen,transcript_and_boundaries_fixed=True));count+=len(conditions)
        progress('common_backbone_test',case=case['id'],conditions=count)
    dump(out/'completion.json',dict(status='completed',test_cases=len(dataset['test']),conditions=count,expected=len(dataset['test'])*16,shared_model_sha256=sha(out/'shared_model.pt'),model_parameters=sum(p.numel() for p in model.parameters()),calibration_threshold=chosen,reference_used_only_for_training_calibration_and_scoring=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['features','model']);p.add_argument('--prior');p.add_argument('--extension');p.add_argument('--output',required=True);a=p.parse_args();prepare(a) if a.mode=='features' else run_model(a)
