"""Silero segmentation and full Whisper Large-v3 transcription of target streams."""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions,get_speech_timestamps
from evaluation.io import digest
from evaluation.metrics import word_errors

CONFIG=Path('configs/patse_asr.json')
WHISPER_RELEASE = ('Systran/faster-whisper-large-v3', 'edaa852ec7e145841d8ffdb056a99866b5f0a478')
WHISPER_FILES = {
    'model.bin': '69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1',
    'config.json': 'a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9',
    'preprocessor_config.json': '7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711',
    'tokenizer.json': '6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca',
    'vocabulary.json': 'c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1',
}


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*",text.lower().replace('’',"'"))


class TargetTranscriber:
    def __init__(self,model_dir,device='cuda'):
        self.config=json.loads(CONFIG.read_text())
        self.folder=Path(model_dir)
        if (self.config['repository'], self.config['revision']) != WHISPER_RELEASE:
            raise ValueError('Whisper release differs from registered decoder')
        for name, expected in WHISPER_FILES.items():
            if digest(self.folder/name) != expected:
                raise ValueError(f'Whisper Large-v3 file mismatch in {name}')
        self.weight_sha256=WHISPER_FILES['model.bin']
        self.model=WhisperModel(str(self.folder),local_files_only=True,device=device,
                                compute_type='float16' if device=='cuda' else 'float32',cpu_threads=4)
        self.vad=VadOptions(**self.config['silero'])

    def recognize(self,wav):
        x,sr=sf.read(wav,dtype='float32')
        if x.ndim!=1 or sr!=16000 or not np.isfinite(x).all():
            raise ValueError('Expected finite mono target at 16 kHz')
        tick=time.perf_counter()
        turns=get_speech_timestamps(x,self.vad,sampling_rate=sr)
        vad_seconds=time.perf_counter()-tick
        segments=[]
        tick=time.perf_counter()
        for turn in turns:
            start,end=turn['start'],turn['end']
            decoded,_=self.model.transcribe(x[start:end],vad_filter=False,**self.config['decoder'])
            text=' '.join(s.text.strip() for s in decoded).strip()
            segments.append(dict(start_sample=start,end_sample=end,start=start/sr,end=end/sr,text=text))
        asr_seconds=time.perf_counter()-tick
        return dict(segments=segments,hypothesis=tokens(' '.join(s['text'] for s in segments)),
                    input_sha256=digest(wav),audio_seconds=len(x)/sr,vad_seconds=vad_seconds,asr_seconds=asr_seconds,
                    peak_gpu_bytes=None,rtf_vad_asr=(vad_seconds+asr_seconds)/(len(x)/sr))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--extraction',required=True,help='summary.json from supervised_inference')
    p.add_argument('--model-dir',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    extraction=json.loads(Path(a.extraction).read_text())
    model=TargetTranscriber(a.model_dir)
    rows=[]
    for target in extraction['output']:
        result=model.recognize(target['path'])
        if result['input_sha256']!=target['sha256']:
            raise ValueError('Extraction output bytes changed')
        rows.append(dict(target_id=target['target_id'],**result))
    with Path(a.output).open('x') as f:
        json.dump(dict(extraction_sha256=digest(a.extraction),config_sha256=digest(CONFIG),
                       checkpoint_sha256=model.weight_sha256,targets=rows),f,indent=2)

if __name__=='__main__':
    main()
