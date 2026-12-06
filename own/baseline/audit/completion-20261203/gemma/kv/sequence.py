"""Run G2, corrected pilot and locked held panel in fresh processes under one memory lease."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from memory_guard import guard
if not (HERE/'g2.json').exists():guard(HERE/'whole.py',[])
if not (HERE/'g3-training.json').exists():guard(HERE/'train.py',[])
guard(HERE.parent/'g3_eval.py',[])
