import runpy
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import speakers
speakers.BOUND = here/'verified'
script = here.parent/'track-coverage/assess.py'
sys.argv = [str(script),'b']
runpy.run_path(str(script),run_name='__main__')
