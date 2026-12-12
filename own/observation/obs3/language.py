"""Causal text attribution with paired context interventions and candidate-restricted decoding."""

import argparse
import hashlib
import json
import random
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from manifest import HERE, OUT, seed

CONDITIONS = ("current", "shuffled10", "ordered10", "ordered20")
RESULTS = HERE / "results"


def rows(name):
    return [json.loads(line) for line in (OUT / (name + ".jsonl")).open()]


def records():
    return {r["meeting"]: r for r in rows("recordings")}


def history_for(t, history, condition):
    past = [r for r in history if r["hi"] <= t["lo"]]
    past.sort(key=lambda r: (r["lo"], r["hi"], r["uid"]))
    if condition == "current":
        return []
    past = past[-(20 if condition == "ordered20" else 10) :]
    if condition == "shuffled10" and len(past) > 1:
        original = past[:]
        rng = random.Random(seed(t["uid"] + "/shuffle"))
        while past == original:
            rng.shuffle(past)
    return past


def prompt(text, candidates, profile, past):
    prof = "\n".join(f"{s}: " + " | ".join(profile[s]) for s in candidates)
    turns = "\n".join(f"{r['speaker']}: {r['text']}" for r in past)
    return (
        "Choose the speaker of the final utterance from "
        + ", ".join(candidates)
        + ". Reply with only the speaker letter. Speaker examples:\n"
        + prof
        + "\nPrevious turns:\n"
        + turns
        + "\nFinal utterance:\n"
        + text
        + "\nSpeaker letter:"
    )


def profile_for(enrollment):
    profile = defaultdict(list)
    for e in sorted(enrollment, key=lambda t: (t["lo"], t["uid"])):
        profile[e["speaker"]].append(e["text"])
    return dict(sorted(profile.items()))


def request(url, body):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=240) as res:
        return json.load(res)


class Llama:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"

    def __call__(self, p, candidates):
        body = {
            "model": "local",
            "messages": [{"role": "user", "content": p}],
            "temperature": 0,
            "max_tokens": 1,
            "grammar": "root ::= " + " | ".join(json.dumps(s) for s in candidates),
            "seed": 421,
            "chat_template_kwargs": {"enable_thinking": False},
            "logprobs": True,
            "top_logprobs": len(candidates),
        }
        item = request(self.url + "/v1/chat/completions", body)["choices"][0]
        answer = item["message"]["content"].strip()
        if answer not in candidates:
            raise ValueError(item)
        import math

        tokens = item["logprobs"]["content"][0]["top_logprobs"]
        scores = {
            s: sum(math.exp(v["logprob"]) for v in tokens if v["token"].strip() == s) for s in candidates
        }
        return answer, scores


def asr_rows(items, lookup):
    return [dict(r, text=lookup[(r["uid"], r["lo"], r["hi"])]) for r in items]


def run_reference(model, predict, workers):
    """Schedule independent oracle-history requests together on the local inference server."""
    if workers == 1:
        return run(model, predict)
    enrollment = rows("enrollment")
    turns = rows("oracle_history")
    dst = RESULTS / f"language-{model}-ref-oracle.jsonl"
    existing = {(r["uid"], r["condition"]) for r in map(json.loads, dst.open())} if dst.exists() else set()
    targets = rows("targets")

    def evaluate(task):
        t, condition, p = task
        pred, scores = predict(p, t["candidates"])
        return dict(
            uid=t["uid"],
            meeting=t["meeting"],
            role=t["role"],
            target=True,
            model=model,
            transcript="ref",
            history="oracle",
            condition=condition,
            pred=pred,
            scores=scores,
            prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool, dst.open("a", buffering=1) as out:
        for meeting, meta in sorted(records().items()):
            if meta["role"] not in ("dev", "test"):
                continue
            profile = profile_for(r for r in enrollment if r["meeting"] == meeting)
            past = [r for r in turns if r["meeting"] == meeting]
            trials = [r for r in targets if r["meeting"] == meeting]
            for condition in CONDITIONS:
                tasks = [
                    (
                        t,
                        condition,
                        prompt(t["text"], t["candidates"], profile, history_for(t, past, condition)),
                    )
                    for t in trials
                    if (t["uid"], condition) not in existing
                ]
                for result in pool.map(evaluate, tasks):
                    out.write(json.dumps(result) + "\n")


def run(model, predict, mode="oracle", transcript="ref", conditions=CONDITIONS, roles=("dev", "test")):
    meta = records()
    all_turns = rows("oracle_history")
    enrollment = rows("enrollment")
    target = rows("targets")
    if transcript == "asr":
        lookup = {
            (r["uid"], r["lo"], r["hi"]): r["text"] for r in map(json.loads, (RESULTS / "asr.jsonl").open())
        }
    dst = RESULTS / f"language-{model}-{transcript}-{mode}.jsonl"
    existing = {(r["uid"], r["condition"]): r for r in map(json.loads, dst.open())} if dst.exists() else {}
    with dst.open("a", buffering=1) as out:
        for meeting, m in sorted(meta.items()):
            if m["role"] not in roles:
                continue
            en = [r for r in enrollment if r["meeting"] == meeting]
            turns = [r for r in all_turns if r["meeting"] == meeting]
            if transcript == "asr":
                en, turns = asr_rows(en, lookup), asr_rows(turns, lookup)
            profile = profile_for(en)
            candidates = list(profile)
            target_ids = {r["uid"] for r in target if r["meeting"] == meeting}
            enrolled = {r["uid"]: r["speaker"] for r in en}
            for condition in conditions:
                past = []
                for t in turns:
                    target_row = t["uid"] in target_ids
                    if mode == "predicted" or target_row:
                        cached = existing.get((t["uid"], condition))
                        if cached:
                            pred = cached["pred"]
                        elif not target_row and t["uid"] in enrolled:
                            pred = enrolled[t["uid"]]
                        else:
                            hist = history_for(t, past, condition)
                            available = profile
                            if mode == "predicted" and not target_row:
                                available = {
                                    s: [e["text"] for e in en if e["speaker"] == s and e["hi"] <= t["lo"]]
                                    for s in candidates
                                }
                            p = prompt(t["text"], candidates, available, hist)
                            if model == "previous":
                                pred = hist[-1]["speaker"] if hist else candidates[0]
                                scores = {pred: 1}
                            elif model == "turn_prior":
                                c = Counter(
                                    y["speaker"]
                                    for x, y in zip(hist, hist[1:])
                                    if x["speaker"] == hist[-1]["speaker"]
                                )
                                pred = max(candidates, key=lambda s: c[s])
                                scores = {pred: 1}
                            else:
                                pred, scores = predict(p, candidates)
                            row = dict(
                                uid=t["uid"],
                                meeting=meeting,
                                role=m["role"],
                                target=target_row,
                                model=model,
                                transcript=transcript,
                                history=mode,
                                condition=condition,
                                pred=pred,
                                scores=scores,
                                prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),
                            )
                            out.write(json.dumps(row) + "\n")
                            existing[t["uid"], condition] = row
                    past.append(dict(t, speaker=t["speaker"] if mode == "oracle" else pred))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=18432)
    ap.add_argument("--history", choices=["oracle", "predicted"], default="oracle")
    ap.add_argument("--text", choices=["ref", "asr"], default="ref")
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    a = ap.parse_args()
    run(a.model, Llama(a.port), a.history, a.text, a.conditions)
