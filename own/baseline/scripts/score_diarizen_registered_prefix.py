"""Re-score a fixed initial portion of a registered Table VIII roster, including source waveform hashes."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from common.file_hash import sha256_file
from scripts.replay_diarizen_table_viii import check_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster",type=Path)
    parser.add_argument("predictions",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--count",type=int,required=True)
    args=parser.parse_args()
    corpus=json.loads(args.roster.read_text())
    ids=sorted(corpus["sessions"])[:args.count]
    if not 0<args.count<=len(corpus["sessions"]) or len(set(ids))!=args.count:
        raise ValueError("Invalid canonical recording prefix")
    root=args.roster.parent
    recipe=args.predictions.parent/"protocol.json"
    protocol=json.loads(recipe.read_text())
    if protocol["roster_sha256"]!=sha256_file(args.roster):
        raise ValueError("Stored run used a different cohort")
    args.output.mkdir(exist_ok=False,parents=True)
    roster=args.output/"roster.json"
    roster.write_text(json.dumps(dict(sessions=ids,registered=len(corpus["sessions"]),
        complete_table_cell=len(ids)==len(corpus["sessions"]),parent_sha256=sha256_file(args.roster),
        generation_protocol_sha256=sha256_file(recipe)),indent=2)+"\n")
    for name,column in (("rttm",1),("all.uem",0)):
        source=root/name
        if sha256_file(source)!=corpus["references"][name]:
            raise ValueError("Reference or scoring map changed")
        selected=[line for line in source.read_text().splitlines() if line.split()[column] in ids]
        if {line.split()[column] for line in selected}!=set(ids):
            raise ValueError("Missing recording in the cropped scoring materials")
        (args.output/name).write_text("\n".join(selected)+"\n")
    with TemporaryDirectory() as tmp:
        for sid in ids:
            path=args.predictions/(sid+".json")
            record=corpus["recordings"][sid]
            check_result(path,record,protocol)
            if sha256_file(record["path"])!=record["sha256"]:
                raise ValueError(f"Changed original audio for {sid}")
            for src in (path,path.with_suffix(".rttm")):
                (Path(tmp)/src.name).symlink_to(src.resolve())
        subprocess.run([".runtime/repro16-diarizen/bin/python","-m","scripts.score_diarizen_release_rttm",
                        str(roster),tmp,str(args.output/"rttm"),str(args.output/"all.uem"),str(args.output)],check=True)


if __name__=="__main__":
    main()
