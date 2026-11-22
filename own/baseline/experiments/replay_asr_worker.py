"""Run the frozen Silero/Whisper model once and transcribe requested local mono streams."""
import json
import os
import sys
from baselines.patse.transcribe import TargetTranscriber


def main():
    model=TargetTranscriber(os.environ['PATSE_WHISPER_DIR'])
    print(json.dumps(dict(checkpoint=model.weight_sha256)),flush=True)
    for line in sys.stdin:
        item=json.loads(line)
        results={key:model.recognize(path) for key,path in item.items()}
        print(json.dumps(results),flush=True)


if __name__=='__main__':main()
