"""Run and resume complete DiariZen Table VIII cohorts with source-checked, audio-only inference."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from evaluation.io import digest

MODEL = Path("../../motivation_exp/runs/20261105_adversarial/data/models/diarizen-wavlm-large-s80-md-v2")
EMBED = MODEL.parent/"speaker_embedding.bin"
GUARD = ["bash","scripts/run_rebuild_guarded.sh"]


def read(p):
    return json.loads(p.read_text())


def check_result(path, row, protocol):
    r=read(path)
    config=r["inference_settings"]
    if (r["audio_sha256"]!=row["sha256"] or r["audio"]!=Path(row["path"]).name or
            abs(r["input_seconds"]-row["frames"]/16000)>1e-8 or not path.with_suffix(".rttm").is_file() or
            config["batch_size_source"]!="release" or config["segmentation_batch_size"]!=32 or config["embedding_batch_size"]!=32
            or config["device"]!=protocol["device"] or config["seed"]!=protocol["seed"] or config["first_feature_norm_rows"]!=2):
        raise ValueError(f"Different saved inference condition at {path}")


def replay(args):
    roster=read(args.roster)
    reference = args.roster.parent / "rttm"
    primary_reference = reference
    if roster["dataset"] == "RAMC":
        population = read(args.roster.parent.parent / "population_six.json")
        registered = population["datasets"]["RAMC"]
        primary_reference = args.roster.parent / "rttm_participants"
        if (not registered["counts_equal"] or registered["roster_sha256"] != digest(args.roster)
                or registered["reference"]["participant_sha256"] != digest(primary_reference)
                or registered["reference"]["input_sha256"] != digest(reference)):
            raise ValueError("RAMC's two-participant reference differs from the registered Table I population")
    for name, sha in roster["references"].items():
        if digest(args.roster.parent/name)!=sha:
            raise ValueError(f"Changed author input: {name}")
    work=args.output
    work.mkdir(exist_ok=True,parents=True)
    docs = Path("docs/reproduction/diarizen_table_viii.json")
    if roster["contract_sha256"]!=digest(docs):
        raise ValueError("Changed benchmark registration")
    # Record the checkout and the native modules used by this interpreter.
    install=json.loads(subprocess.check_output([str(args.python),"-c",
        "import json, pathlib,importlib.util,sys; p=pathlib.Path(importlib.util.find_spec('diarizen').origin).parent; "
        "print(json.dumps([sys.version,sys.prefix,str(p/'pipelines/inference.py')]))"],text=True))
    proof=dict(roster_sha256=digest(args.roster), contract_sha256=digest(docs), device=args.device, seed=args.seed,
               order=args.order, python=install[:2], native_pipeline_sha256=digest(install[2]),
               runner_sha256=digest("baselines/diarizen/run.py"), normalization_sha256=digest("baselines/diarizen/feature_norm.py"),
               embedding_sha256=digest(EMBED), model_sha256=digest(MODEL/"pytorch_model.bin"), config_sha256=digest(MODEL/"config.toml"))
    pp=work/"protocol.json"
    if pp.exists() and read(pp)!=proof:
        raise ValueError("Changed inference provenance")
    if not pp.exists():
        pp.write_text(json.dumps(proof,indent=2)+"\n")
    waves=roster["recordings"]
    ids=sorted(waves,reverse=args.order=="reverse")
    preds=work/"predictions"
    preds.mkdir(exist_ok=True)
    unknown={p.stem for p in preds.glob("*.json")}-set(ids)
    if unknown:
        raise ValueError(f"Unknown predictions: {unknown}")
    for i in range(0,len(ids),args.group):
        block=[]
        for sid in ids[i:i+args.group]:
            dest=preds/(sid+".json")
            if dest.exists():
                check_result(dest,waves[sid],proof)
            else:
                block.append(waves[sid]["path"])
        if block:
            command=[*GUARD,*(["--gpu"] if args.device=="cuda" else []),"env","TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1","HF_HUB_OFFLINE=1",
                     "PYTHONHASHSEED="+str(args.seed),str(args.python),"-m","baselines.diarizen.run","--device",args.device,
                     "--seed",str(args.seed),"--feature-norm-rows","2","--write-rttm","--embedding",str(EMBED),str(MODEL),str(preds),*block]
            while True:
                rc=subprocess.run(command).returncode
                if rc!=75:
                    if rc: raise subprocess.CalledProcessError(rc,command)
                    break
                time.sleep(45)
    for sid in ids:
        check_result(preds/(sid+".json"),waves[sid],proof)
    score=work/"score.json"
    subprocess.run([*GUARD,sys.executable,"-m","evaluation.rebuild.benchmark",str(preds),str(score),"--reference",
                    str(args.roster.parent/"rttm"),"--uem",str(args.roster.parent/"all.uem"),"--roster",str(args.roster)],check=True)
    result=read(score)
    if not result["complete"] or len(result["sessions"])!=len(ids):
        raise ValueError("Missing final meeting scores")
    release=work/"release_scorer"
    command = [*GUARD,str(args.python),"-m","scripts.score_diarizen_release_rttm",str(args.roster),str(preds)]
    subprocess.run([*command,str(reference),str(args.roster.parent/"all.uem"),str(release)],check=True)
    all_labels = read(release/"score.json")
    if primary_reference != reference:
        release = work/"release_scorer_participants"
        subprocess.run([*command,str(primary_reference),str(args.roster.parent/"all.uem"),str(release)],check=True)
    exact=read(release/"score.json")
    final=dict(DER_percent=exact["scores"]["release_implicit_uem"]["DER_percent"],published_DER_percent=roster["published_DER_percent"],
               author_recipe_score_sha256=digest(release/"score.json"),primary_reference_sha256=digest(primary_reference),
               original_corpus_DER_percent=all_labels["scores"]["release_implicit_uem"]["DER_percent"],
               original_explicit_uem_DER_percent=result["dscore_DER_percent"],
               score_sha256=digest(score),protocol_sha256=digest(pp),recordings=len(ids),
               prediction_sha256={sid:digest(preds/(sid+".json")) for sid in ids})
    (work/"complete.json").write_text(json.dumps(final,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roster",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--python",required=True,type=Path)
    p.add_argument("--device",required=True,choices=("cpu","cuda"))
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--order",required=True,choices=("lexical","reverse"))
    p.add_argument("--group",type=int,default=4,choices=range(1,33))
    replay(p.parse_args())
