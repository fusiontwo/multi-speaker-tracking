"""Transcribe identical real LOCATA source intervals with one frozen VAD/ASR backend."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from baselines.patse.transcribe import CONFIG,TargetTranscriber
from evaluation.io import digest,read_jsonl,write_jsonl

OUT=Path('results/metrics/locata_acoustic_asr')
SRC=Path('results/metrics/locata_arraydps')
PATSE=Path('results/metrics/locata_patse_paired_room')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    transcriber=TargetTranscriber(os.environ['PATSE_WHISPER_DIR'])
    targets=read_jsonl(SRC/'targets.jsonl')
    sessions={r['session']:r for r in read_jsonl(SRC/'sessions.jsonl')}
    cfg=dict(ASR_config_sha256=digest(CONFIG),weight_sha256=transcriber.weight_sha256,original=transcriber.config,
        targets_sha256=digest(SRC/'targets.jsonl'),patse_protocol_sha256=digest(PATSE/'protocol.json'),
        scope='Full-recording transcription; one channel-0 raw decode per session. For each known source ID score its entire output stream with unchanged English Silero/Whisper settings. Playback recognizer used only to search for original text and never as reference. ArrayDPS source IDs inherit eSTOI-optimal assignment. A raw mixture decoded once does not do speaker attribution.')
    (OUT/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    output=[]
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        for name,s in sessions.items():
            folder=Path(s['recordings'][0]['audio_paths'][0]).parent
            rows=[r for r in targets if r['session']==name]
            def recognize(path,numerator,denominator,channel=None):
                wav,rate=sf.read(path,dtype='float32',always_2d=True)
                if rate*numerator/denominator!=16000:raise ValueError('Incorrect source sample clock')
                if channel is None and wav.shape[1]!=1:raise ValueError('Expected mono source stream')
                x=wav[:,0 if channel is None else channel]
                dst=Path(work)/'asr.wav'
                sf.write(dst,resample_poly(x,numerator,denominator),16000,subtype='FLOAT')
                return dict(wave_sha256=digest(path),**transcriber.recognize(dst))
            raw=recognize(folder/'audio_array_benchmark2.wav',1,3,0)
            output.append(dict(session=name,split=s['split'],speaker=None,kind='raw',**raw))
            for r in rows:
                key=r['speaker']
                profiles=[('playback',folder/f'audio_source_{key}.wav',1,3),
                          ('patse',PATSE/name/(key+'.wav'),1,1),
                          ('arraydps',SRC/name/f"trial0_reference_s{r['assigned_output']}.wav",2,1)]
                for profile,path,num,den in profiles:
                    output.append(dict(session=name,speaker=key,split=s['split'],kind=profile,**recognize(path,num,den)))
            print(name,len(rows),flush=True)
    if len(output)!=147:raise ValueError('Expected 15 mixture transcripts and 44 targets for each of three profiles')
    write_jsonl(OUT/'predictions.jsonl',output)


if __name__=='__main__':
    main()
