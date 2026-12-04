"""Rebuild this figure from the frozen scored experiment tables."""
from pathlib import Path
import os,subprocess
root=Path(__file__).resolve().parents[4]
env=os.environ|{"OPENBLAS_NUM_THREADS":"1","PYTHONPATH":str(root)+":"+str(root/"common/evaluation")+":"+str(root/"evaluation")}
subprocess.run([str(root/"evaluation/.venv/bin/python"),str(root/"common/visualization/figures.py"),"--figure","S2"],cwd=root,env=env,check=True)
