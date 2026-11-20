"""Use the isolated pyannote environment while retaining the queue snapshot."""
import os
import sys
from .common import ROOT

os.environ['PYANNOTE_METRICS_ENABLED'] = '0'
os.execv(str(ROOT / '.venv-community/bin/python'),
         [str(ROOT / '.venv-community/bin/python'), '-u', '-m',
          'aslbench.community_experiment', *sys.argv[1:]])
