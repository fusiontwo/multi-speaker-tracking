"""Fetch official sources at recorded Git object IDs and apply the recorded release fix."""
import argparse,json,os,subprocess
from pathlib import Path

def run(cwd,*args,**kw):
    return subprocess.run(["git","-C",str(cwd),*args],check=True,**kw)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("store",type=Path)
    args=parser.parse_args()
    here=Path(__file__).resolve().parents[1]
    for row in json.loads((here/"locks/sources.json").read_text()):
        path=args.store.resolve()/"upstream"/row["id"]
        if not path.exists():
            path.mkdir(parents=True)
            run(path,"init","-q")
            run(path,"remote","add","origin",row["repo"])
            run(path,"fetch","--depth","1","origin",row["revision"])
            run(path,"checkout","--detach","FETCH_HEAD")
        current=run(path,"rev-parse","HEAD",capture_output=True,text=True).stdout.strip()
        if current!=row["revision"]: raise ValueError(f"{path}: expected {row['revision']}, found {current}")
        if row["submodules"]: run(path,"submodule","update","--init","--recursive")
        if row["id"]=="phasecoder":
            patch=here/"patches/phasecoder-ocdbt.patch"
            applied=subprocess.run(["git","-C",str(path),"apply","--reverse","--check",str(patch)],capture_output=True)
            if applied.returncode: run(path,"apply",str(patch))
