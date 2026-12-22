"""Private subprocess, launched by authorized parent only."""


def main():
    import base64
    import json
    import math
    import os
    import sys
    from pathlib import Path

    if (
        os.environ.get("OBS4_AUTHORIZED_ASR") != "1"
        or len(sys.argv) != 4
        or sys.argv[3] != "--execute"
        or json.loads(Path(sys.argv[2]).read_text()).get("allow_experiments")
        is not True
    ):
        raise PermissionError("use v15.cli")
    import numpy as np
    from faster_whisper import WhisperModel

    model = WhisperModel(
        sys.argv[1],
        device="cpu",
        compute_type="int8",
        cpu_threads=1,
        local_files_only=True,
    )
    print("ready", flush=True)
    for line in sys.stdin:
        x = np.frombuffer(base64.b64decode(line), dtype="float32")
        segments, _ = model.transcribe(
            x, language="en", beam_size=1, condition_on_previous_text=False
        )
        turns = list(segments)
        print(
            json.dumps(
                [
                    " ".join(s.text for s in turns),
                    min(
                        [
                            1.0,
                            *[
                                math.exp(s.avg_logprob) * (1 - s.no_speech_prob)
                                for s in turns
                            ],
                        ]
                    ),
                ]
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
