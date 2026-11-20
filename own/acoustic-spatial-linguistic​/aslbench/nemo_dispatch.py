"""Use the isolated NeMo interpreter, preserving the queue's source snapshot."""
import os
import sys
from .common import ROOT
if __name__=='__main__':
    interpreter=str(ROOT/'.venv-nemo/bin/python')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['WANDB_MODE']='disabled'
    os.execv(interpreter,[interpreter,'-u','-m','aslbench.sortformer_experiment',*sys.argv[1:]])
