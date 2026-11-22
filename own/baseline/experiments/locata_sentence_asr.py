"""Lexical recovery and damage on whole sentences independently linked to original VCTK audio."""
import json
import os
from pathlib import Path
import tempfile
import time

from jiwer import process_words
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from baselines.patse.transcribe import TargetTranscriber,tokens
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.locata_verify_sentences import ROOT,CFG
from experiments.figures import plt,save
import pandas as pd


def main():
    records=read_jsonl(ROOT/'verified_sentences.jsonl')
    if not records:
        print('No waveform-verified complete sentence. WER is undefined.');return
    config=json.loads(CFG.read_text())
    if digest(CFG)!=json.loads((ROOT/'verified_summary.json').read_text())['protocol_sha256']:
        raise ValueError('Verification rules changed')
    targets={(r['session'],r['speaker']):r for r in read_jsonl('results/metrics/locata_arraydps/targets.jsonl')}
    sessions={r['session']:Path(r['recordings'][0]['audio_paths'][0]).parent for r in
        read_jsonl('results/metrics/locata_arraydps/sessions.jsonl')}
    transcriber=TargetTranscriber(os.environ['PATSE_WHISPER_DIR'])
    rows=[]
    with tempfile.TemporaryDirectory() as cache:
        for item in records:
            name,speaker=item['session'],item['speaker']
            r=targets[(name,speaker)]
            delay=r['delay_samples']/48000
            folder=sessions[name]
            actions={'raw':folder/'audio_array_benchmark2.wav','playback':folder/f'audio_source_{speaker}.wav',
                     'arraydps':Path('results/metrics/locata_arraydps')/name/f"trial0_reference_s{r['assigned_output']}.wav",
                     'patse':Path('results/metrics/locata_patse_paired_room')/name/(speaker+'.wav')}
            for key,path in actions.items():
                with sf.SoundFile(path) as f:
                    sr=f.samplerate
                    offset=0 if key=='playback' else delay
                    lo=max(0,int(round(sr*(item['start_s']+offset-.15))))
                    hi=min(len(f),int(round(sr*(item['end_s']+offset+.15))))
                    if hi<=lo:raise ValueError('Invalid registered interval')
                    f.seek(lo);x=f.read(hi-lo,dtype='float32',always_2d=True)[:,0]
                start=time.perf_counter()
                g=np.gcd(sr,16000)
                y=resample_poly(x,16000//g,sr//g)
                wav=Path(cache)/'asr.wav';sf.write(wav,y,16000,subtype='FLOAT')
                prep=time.perf_counter()-start
                hyp=transcriber.recognize(wav)
                ref=tokens(item['reference'])
                measures=process_words(' '.join(ref),' '.join(hyp['hypothesis']))
                errors=measures.substitutions+measures.insertions+measures.deletions
                rows.append(dict(session=name,split=r['split'],speaker=speaker,vctk_id=item['vctk_id'],
                    action=key,start_sample=lo,end_sample=hi,input_rate=sr,reference=ref,words=len(ref),
                    file_sha256=digest(path),verified_cosine=item['full_cosine'],substitutions=measures.substitutions,
                    insertions=measures.insertions,deletions=measures.deletions,errors=errors,exact=errors==0,
                    preparation_seconds=prep,**hyp))
    write_jsonl(ROOT/'scored_sentence_actions.jsonl',rows)
    d=pd.DataFrame(rows)
    summary=[]
    for split,g in d.groupby('split'):
        key=['session','speaker','vctk_id']
        matrix=g.pivot(index=key,columns='action',values='exact')
        err=g.pivot(index=key,columns='action',values='errors')
        if matrix.isna().any().any() or err.isna().any().any():raise ValueError('Incomplete paired matrix')
        for action,q in g.groupby('action'):
            summary.append(dict(split=split,action=action,n=len(q),sessions=q.session.nunique(),
                unique_text_sources=q.vctk_id.nunique(),words=int(q.words.sum()),errors=int(q.errors.sum()),
                WER=q.errors.sum()/q.words.sum(),exact=int(matrix[action].sum()),
                initially_wrong=int((~matrix.raw).sum()),recovered=int((~matrix.raw&matrix[action]).sum()),
                damaged=int((matrix.raw&~matrix[action]).sum()),more_word_errors=int((err[action]>err.raw).sum()),
                fewer_word_errors=int((err[action]<err.raw).sum()),added_insertions=int(q.insertions.sum())))
        matrix.to_csv(f'results/recovery_oracle/locata_verified_{split}_lexical.csv')
    q=d[d.split=='eval']
    if len(q):
        compare=q.pivot(index=['session','speaker','vctk_id'],columns='action',values='exact')
        oracle=dict(initial_errors=int((~compare.raw).sum()),union=int((~compare.raw&(compare.arraydps|compare.patse)).sum()),
                    best_fixed=int(max((~compare.raw&compare.arraydps).sum(),(~compare.raw&compare.patse).sum())))
    else:oracle=None
    result=dict(conditions=summary,oracle_eval=oracle,ASR_weight_sha256=transcriber.weight_sha256,
        sentences_sha256=digest(ROOT/'verified_sentences.jsonl'),rules_sha256=digest(CFG),scoring_code_sha256=digest(__file__),
        score_scope=config['conditioning'],controls='Dry recognition only proposed identities. Labels come from independent acoustic verification and original VCTK text. Positive WER on noisy ASR or blind mixtures cannot be assigned to speaker ID alone.')
    (ROOT/'scored_sentences.json').write_text(json.dumps(result,indent=2)+'\n')
    pd.DataFrame(summary).to_csv('results/tables/locata_verified_word_errors.csv',index=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
