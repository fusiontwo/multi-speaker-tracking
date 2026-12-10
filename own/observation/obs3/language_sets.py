"""Decode an anonymous active ID set from untagged, time-ordered words inside each evaluation interval."""

import itertools
import json
import re
from concurrent.futures import ThreadPoolExecutor
from language import RESULTS, rows, profile_for, history_for, request
from manifest import PROPOSAL, OWN, FS, cleaned


def main(workers=1):
    targets = rows("targets")
    en = rows("enrollment")
    history = rows("oracle_history")
    dst = RESULTS / "language-qwen35b-sets.jsonl"
    done = {r["uid"] for r in map(json.loads, dst.open())} if dst.exists() else set()
    with dst.open("a", buffering=1) as out, ThreadPoolExecutor(max_workers=workers) as pool:
        for m in rows("meetings"):
            if m["role"] not in ("test", "dev") or not m.get("evaluation_targets"):
                continue
            meeting = m["meeting"]
            root = (
                OWN / "data/notsofar/raw/benchmark-datasets"
                if m["role"] == "test"
                else PROPOSAL / "data/supplement"
            )
            folder = next(root.glob("*/" + "*/MTG/" + meeting))
            aliases = json.loads((folder / "gt_meeting_metadata.json").read_text())["ParticipantAliases"]
            names = re.compile(r"\b(?:" + "|".join(map(re.escape, aliases)) + r")\b", re.I)
            annotations = json.loads((folder / "gt_transcription.json").read_text())
            words = sorted(
                (round(start * FS), round(end * FS), word)
                for t in annotations
                for word, start, end in t.get("word_timing", [])
            )
            prof = profile_for(r for r in en if r["meeting"] == meeting)
            ids = sorted(prof)
            past = [r for r in history if r["meeting"] == meeting]
            choices = ["-"] + [
                " ".join(p) for n in range(1, len(ids) + 1) for p in itertools.combinations(ids, n)
            ]
            grammar = "root ::= " + " | ".join(map(json.dumps, choices))

            def decode(t):
                evidence = names.sub(
                    "[person]", cleaned(" ".join(w for s, e, w in words if t["lo"] <= s < e <= t["hi"]))
                )
                turns = history_for(t, past, "ordered10")
                prompt = (
                    "Identify every speaker active in the final interval. Give their letters in alphabetical order separated by spaces, or - for none.\nProfiles:\n"
                    + "\n".join(s + ": " + " | ".join(prof[s]) for s in ids)
                    + "\nEarlier turns:\n"
                    + "\n".join(r["speaker"] + ": " + r["text"] for r in turns)
                    + "\nAll transcribed words in the interval, without speaker labels:\n"
                    + evidence
                    + "\nActive speakers:"
                )
                result = request(
                    "http://127.0.0.1:18432/v1/chat/completions",
                    dict(
                        model="local",
                        messages=[dict(role="user", content=prompt)],
                        grammar=grammar,
                        temperature=0,
                        seed=421,
                        max_tokens=len(ids) * 3 + 2,
                        chat_template_kwargs={"enable_thinking": False},
                    ),
                )
                answer = result["choices"][0]["message"]["content"].strip()
                if answer not in choices:
                    raise ValueError(answer)
                return dict(
                    uid=t["uid"],
                    meeting=meeting,
                    split=m["role"],
                    model="qwen35b-set",
                    active=answer.split() if answer != "-" else [],
                    text=evidence,
                )

            pending = [t for t in targets if t["uid"] not in done and t["meeting"] == meeting]
            for row in pool.map(decode, pending):
                out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
