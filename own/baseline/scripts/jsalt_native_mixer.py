"""Run the original JSALT command with the Python 3.11 spelling of collections.Iterable."""
import collections
from collections.abc import Iterable
from pathlib import Path
import runpy
import sys


if __name__=='__main__':
    collections.Iterable=Iterable
    target=Path('vendor/jsalt_simulation/tools/mixaudio_mtg_return_saparate_wavs.py').resolve()
    sys.argv[0]=str(target)
    runpy.run_path(str(target),run_name='__main__')
