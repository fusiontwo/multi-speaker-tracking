"""Export speaker-specific ASR segments with the released DCF-DS RTTM clock and PCM writer."""
import ast
import importlib.util
from pathlib import Path

import numpy as np

DECODER=Path('vendor/dcf_ds/local_gb/decode_dcfds_taslp_os.py')
WRITER=Path('vendor/dcf_ds/local_gb/css_conformer/utils/audio_utils.py')


def export(rttm, waves, directory, session):
    spec=importlib.util.spec_from_file_location('dcfds_audio_export',WRITER)
    audio=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audio)
    fn=next(node for node in ast.parse(DECODER.read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='get_rttm')
    paths=[]
    def write(path,samps,sr):
        # The author writer peak-normalizes. Its denominator must be defined.
        if len(samps)==0 or not np.isfinite(samps).all() or np.abs(samps).max()==0:
            raise ValueError(f'Invalid crop passed to the released writer: {path}')
        audio.write_wav(path,samps,sr)
        paths.append(Path(path))
    bindings={'np':np,'write_wav':write}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(DECODER),'exec'),bindings)
    bindings['get_rttm'](str(rttm),waves,str(directory),session)
    if len(set(paths))!=len(paths):raise ValueError('Upstream RTTM filenames collide')
    return paths
