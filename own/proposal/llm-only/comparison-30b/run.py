"""Run a local GGUF checkpoint on only the frozen Language enrollment/evaluation views."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import socket
import subprocess
import time
import urllib.error
import urllib.request

from tokenizers import Tokenizer

BASE = Path(__file__).resolve().parent
L_DIR = BASE.parent
VIEWS = L_DIR.parent / "manifests/L"
KEY = ["meeting_id", "utterance_id", "start_time", "end_time", "duration"]
SCHEMA = KEY + ["predicted_speaker", "inference_status", "inference_time"]


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024**2):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_view(name, columns):
    with (VIEWS / name).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames) != set(KEY + columns):
            raise ValueError(f"Unexpected input columns in {name}")
        return list(reader)


def make_prompt(row, profile, instruction):
    payload = dict(enrollment=profile, previous_utterances=json.loads(row["history"]),
                   current_utterance=row["text"])
    # The two plain-text messages in the shared Qwen3-2507 non-thinking template.
    return (f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n"
            + json.dumps(payload, ensure_ascii=False) + "<|im_end|>\n<|im_start|>assistant\n")


def post(base_url, path, payload):
    request = urllib.request.Request(base_url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{exc.code}: {exc.read().decode()[:1000]}") from exc


def predict(base_url, cfg, row, profile, prompt, tokens):
    if len(tokens) + cfg["sampling"]["n_predict"] > cfg["context_tokens"]:
        raise ValueError("Context too short for the frozen prompt")
    start = time.perf_counter()
    result = post(base_url, "/completion", dict(prompt=tokens, **cfg["sampling"]))
    elapsed = time.perf_counter() - start
    if result.get("truncated") or not result.get("stop") or result.get("stop_type") not in {"eos", "limit"}:
        raise RuntimeError(f"Unexpected server termination: {result}")
    raw = result["content"]
    prediction = raw.strip()
    status = "ok" if prediction in profile else ("invalid_id" if len(prediction)==1 and prediction.isalpha() else "invalid_format")
    return {**{k:row[k] for k in KEY}, "predicted_speaker":prediction, "inference_status":status,
            "inference_time":elapsed, "response":raw, "generated_token_ids":result["tokens"],
            "prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(), "prompt_length":len(tokens),
            "stop_type":result["stop_type"], "timings":result["timings"]}


def run(args):
    cfgpath = BASE / "config.json"
    cfg = json.loads(cfgpath.read_text())
    model = cfg["models"][args.model]
    weights = BASE / "checkpoint" / model["subdir"] / model["filename"]
    tokenizer_path = L_DIR / "checkpoint/tokenizer.json"
    if digest(weights) != model["sha256"] or digest(tokenizer_path) != cfg["tokenizer_sha256"]:
        raise ValueError("Checkpoint or tokenizer digest differs")
    tok = Tokenizer.from_file(str(tokenizer_path))
    instruction_path = L_DIR / "configs/model.json"
    instruction = json.loads(instruction_path.read_text())["system"]
    profiles = defaultdict(lambda: defaultdict(list))
    for row in read_view("enrollment.csv", ["text","speaker"]):
        profiles[row["meeting_id"]][row["speaker"]].append(row["text"])
    profiles = {mid:dict(sorted(s.items())) for mid,s in profiles.items()}
    assert all(len(v)==3 for profile in profiles.values() for v in profile.values())
    rows = read_view("evaluation.csv", ["text","history"])
    if args.smoke:
        rows = rows[:2]
    out = BASE / "results" / args.model
    if args.smoke:
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    server = BASE / ".runtime" / ("llama-" + cfg["runtime_release"]) / "llama-server"
    settings = {"model":args.model, "checkpoint":model, "mode":"smoke" if args.smoke else "full",
                "inputs":{p:digest(VIEWS/p) for p in ("enrollment.csv","evaluation.csv")},
                "config_sha256":digest(cfgpath), "instruction_config_sha256":digest(instruction_path),
                "runner_sha256":digest(Path(__file__)), "tokenizer_sha256":cfg["tokenizer_sha256"],
                "runtime":subprocess.run([server,"--version"],capture_output=True,text=True,check=True).stderr.strip(),
                "runtime_sha256":digest(server), "python":platform.python_version()}
    frozen = out / "settings.json"
    if frozen.exists() and json.loads(frozen.read_text()) != settings:
        raise ValueError("Existing output uses different inputs, config, model or code")
    frozen.write_text(json.dumps(settings, indent=2)+"\n")
    journal = out / "details.jsonl"
    done = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if len(done)>len(rows) or any(any(r[k]!=p[k] for k in KEY) for r,p in zip(rows,done)):
        raise ValueError("Cannot resume: completed rows differ from the manifest")
    if len(done) < len(rows):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        command = [str(server), "-m",str(weights), "--host","127.0.0.1","--port",str(port),
                   "-ngl","0","-np","1","-c",str(cfg["context_tokens"]),"-t",str(cfg["threads"]),
                   "-tb",str(cfg["threads"]),"-b",str(cfg["batch"]),"-ub",str(cfg["microbatch"]),
                   "--threads-http","2","--no-webui","--no-warmup","--cache-ram","0"]
        with (out/"server.log").open("a") as log, journal.open("a",buffering=1) as stream:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic()+300
                while True:
                    if proc.poll() is not None or time.monotonic()>deadline:
                        raise RuntimeError(f"Server startup failed. See {log.name}")
                    try:
                        with urllib.request.urlopen(url+"/health",timeout=3) as health:
                            if json.load(health)["status"]=="ok":
                                break
                    except (OSError, urllib.error.URLError):
                        time.sleep(0.5)
                first = len(done)
                for i in range(first,len(rows)):
                    row = rows[i]
                    profile = profiles[row["meeting_id"]]
                    prompt = make_prompt(row,profile,instruction)
                    tokens = tok.encode(prompt,add_special_tokens=False).ids
                    if i == first:
                        native = post(url,"/tokenize",dict(content=prompt,add_special=False,parse_special=True))
                        if native["tokens"] != tokens:
                            raise ValueError("Native GGUF and original Qwen tokenization disagree")
                    record = predict(url,cfg,row,profile,prompt,tokens)
                    stream.write(json.dumps(record,ensure_ascii=False)+"\n")
                    done.append(record)
                    if len(done)%25==0 or len(done)==len(rows):
                        print(f"{args.model} {len(done)}/{len(rows)}",flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    dest = out / "predictions.csv"
    tmp = dest.with_suffix(".csv.partial")
    with tmp.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,SCHEMA,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(done)
    tmp.replace(dest)
    receipt = dict(total=len(done), counts=dict(Counter(r["inference_status"] for r in done)),
                   predictions_sha256=digest(dest), details_sha256=digest(journal))
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=["30b","4b-control"])
    cli.add_argument("--smoke",action="store_true")
    run(cli.parse_args())
