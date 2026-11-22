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


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*",text.lower().replace('’',"'"))


class TargetTranscriber:
    def __init__(self,model_dir,device='cuda'):
        self.config=json.loads(CONFIG.read_text())
        self.folder=Path(model_dir)
        # Validate against pinned public LFS identity even for explicitly supplied local models.
        from huggingface_hub import HfApi
        info=HfApi().model_info(self.config['repository'],revision=self.config['revision'],files_metadata=True)
        expected=next(x.lfs.sha256 for x in info.siblings if x.rfilename=='model.bin')
        if digest(self.folder/'model.bin')!=expected:
            raise ValueError('Whisper Large-v3 weight mismatch')
        self.weight_sha256=expected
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
