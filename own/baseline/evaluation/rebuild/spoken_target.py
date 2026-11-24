"""Compare text correction, an audio query, and activity-conditioned target ASR."""

import argparse
import json
from pathlib import Path
import time
import soundfile as sf
import torch
from baselines.dixtral.run import demo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "cohort", "activity", "drafts", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    q = demo.DixtralDemoProcessor.__new__(demo.DixtralDemoProcessor)
    q.device = torch.device("cuda")
    demo.DIXTRAL_MODEL = str(a.weights.resolve())
    q._load_model()
    q.model.to(q.device)
    for path in sorted(a.drafts.glob("MTG*.json")):
        sid = path.stem
        activity = json.loads((a.activity / path.name).read_text())["segments"]
        active = [
            dict(
                start=max(0, x["start"] - 60),
                end=min(30, x["end"] - 60),
                speaker=x["speaker"],
            )
            for x in activity
            if x["start"] < 90 and x["end"] > 60
        ]
        selected = demo.speakers_by_arrival(active)[0]
        draft = json.loads(path.read_text())["conditions"]["estimated"]["streams"][
            selected
        ]
        audio, sr = sf.read(
            a.cohort / (sid + ".wav"),
            start=60 * 16000,
            frames=30 * 16000,
            dtype="float32",
        )
        assert sr == 16000 and len(audio) == 480000
        results = {}

        def measure(label, fn):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            value = fn()
            torch.cuda.synchronize()
            results[label] = dict(
                text=value,
                seconds=time.perf_counter() - start,
                cuda_bytes=torch.cuda.max_memory_allocated(),
            )

        def correct():
            prompt = (
                "Correct speech recognition errors in the following transcript. Preserve the words spoken. Return only the corrected transcript.\n"
                + draft
            )
            batch = q.processor.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], return_tensors="pt"
            )
            sequence = batch.to(q.device)
            with torch.inference_mode():
                tokens = q.model.generate(
                    input_ids=sequence, max_new_tokens=192, do_sample=False
                )
            return q.processor.tokenizer.decode(
                tokens[0, sequence.shape[1] :], skip_special_tokens=True
            ).strip()

        measure("text_correction", correct)
        # This checkpoint requires an STNO tensor. A constant target mask supplies no temporal activity.
        mask = q._stno_chunks(
            q._stno_from_diar(torch.ones(1, 1500), 0), q._n_chunks(audio)
        ).to(q.device, dtype=torch.bfloat16)
        measure(
            "audio_query",
            lambda: q._chat_generate(
                audio,
                "Transcribe only the first person to speak in this recording. Return only their verbatim words.",
                mask,
            ),
        )
        measure(
            "conditioned", lambda: q.transcribe_speakers(audio, active, [selected])[0]
        )
        (a.out / path.name).write_text(
            json.dumps(
                dict(speaker=selected, draft=draft, arms=results), ensure_ascii=False
            )
        )
        print(sid, flush=True)


if __name__ == "__main__":
    main()
