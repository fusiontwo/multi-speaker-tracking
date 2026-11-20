"""Full-turn paired E1: same frozen ASR on replay source and each recorded microphone."""
import shutil
import time
from common import *


def main():
    if not read(OUT/"audit.json")["passed"]:raise RuntimeError("Audit failed")
    folder=OUT/"e1";folder.mkdir(exist_ok=True)
    source=OUT/"executed_code/e1";source.mkdir(parents=True,exist_ok=True)
    for name in ("common.py","e1_raw_asr.py","audit_prepare.py"):
        p=Path(__file__).parent/name;shutil.copy2(p,source/name)
    model=ASR();dump(folder/"model.json",dict(signature(),load_seconds=model.load_seconds))
    for row in refs():
        x=audio(raw_path(),row["start"],row["end"])
        for action in ["dry"]+[f"mic_{i:02d}" for i in range(1,17)]:
            dest=folder/f"{row['utterance_id']}_{action}.json"
            if dest.exists():continue
            y=reference_audio(row) if action=="dry" else x[:,int(action[-2:])-1]
            rec=model.transcribe(y)
            vad,vs=model.vad(y)
            result=dict(utterance_id=row["utterance_id"],output=row["output_speaker_number"],role=row["role"],
                        clean_reference=row["clean_reference"],action=action,oracle_timing=True,
                        duration=len(y)/SR,asr=rec,vad=vad,vad_seconds=vs,enhancement_seconds=0.,
                        metrics=score(row["text"],rec["text"]))
            dump(dest,result)
            print(row["utterance_id"],action,f"WER={result['metrics']['wer']:.3f}",f"ASR={rec['seconds']:.2f}s",flush=True)
    print("E1_RAW_COMPLETE",flush=True)


if __name__ == "__main__":main()
