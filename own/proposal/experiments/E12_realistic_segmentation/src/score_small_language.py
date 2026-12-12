"""Apply identical scoring to the separate 4B control journal."""
import runpy,sys
from pathlib import Path
sys.argv=[sys.argv[0],'--model','4b-control']
runpy.run_path(str(Path(__file__).with_name('score_language.py')),run_name='__main__')
